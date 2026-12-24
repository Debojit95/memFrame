"""Compile row/column selection operations to standalone SELECT queries."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple, Union

from memframe.core.analytix.selection.base import DataSelectionOps
from memframe.core.indexing import (
    MF_IDX,
    assert_user_column,
    visible_columns,
)
from memframe.exceptions import ConfigurationError, OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.expressions import sanitize_identifier
from memframe.sqlbuilder.query import Relation, select_columns, select_expressions
from memframe.sqlbuilder.render import quote_identifier, render_literal


def _sql_quote(dialect: str):
    def quote(name: str) -> str:
        return quote_identifier(name, dialect)

    return quote


def _lookup_map(relation: Relation) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for column in relation.columns:
        safe = sanitize_identifier(column, allow_qualified=False)
        lookup[safe.lower()] = str(column)
    return lookup


def _resolve_column(relation: Relation, name: Any) -> str:
    if not isinstance(name, str) or not name:
        raise OperationError("Column name must be a non-empty string")
    try:
        safe = sanitize_identifier(name, allow_qualified=False)
    except ConfigurationError as exc:
        raise OperationError(str(exc)) from exc
    try:
        assert_user_column(safe)
    except ValueError as exc:
        raise OperationError(str(exc)) from exc
    actual = _lookup_map(relation).get(safe.lower())
    if actual is None:
        raise OperationError(f"Column '{name}' not found in relation")
    return actual


def _resolve_columns(
    relation: Relation,
    columns: Any = "*",
) -> List[str]:
    if columns is None or columns == "*":
        output = list(visible_columns(relation.columns))
        if not output:
            raise OperationError("No visible columns available")
        return output
    if isinstance(columns, str):
        names = [columns]
    else:
        names = [str(column) for column in columns]
    output: List[str] = []
    seen = set()
    for name in names:
        actual = _resolve_column(relation, name)
        if actual not in seen:
            output.append(actual)
            seen.add(actual)
    if not output:
        raise OperationError("No columns selected")
    return output


def _row_order(relation: Relation) -> Optional[List[str]]:
    if MF_IDX not in relation.columns:
        return None
    return [
        f'{quote_identifier("_src", relation.dialect)}.'
        f'{quote_identifier(MF_IDX, relation.dialect)} ASC'
    ]


def _validate_limit(n: Any, *, name: str = "n") -> int:
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise OperationError(f"{name} must be a non-negative integer")
    return n


def _projection(
    relation: Relation,
    columns: Any,
    *,
    where: Optional[str] = None,
    order_by: Optional[Any] = None,
    limit: Optional[int] = None,
    offset: Optional[int] = None,
    distinct: bool = False,
) -> Relation:
    output = _resolve_columns(relation, columns)
    return select_columns(
        relation,
        output,
        where=where,
        order_by=order_by,
        limit=limit,
        offset=offset,
        distinct=distinct,
    )


@dispatch.register_operation("head")
def compile_head(
    state: dispatch.CompileState,
    n: int = 10,
    columns: Optional[List[str]] = None,
) -> Relation:
    count = _validate_limit(n)
    return _projection(
        state.relation,
        columns if columns is not None else "*",
        order_by=_row_order(state.relation),
        limit=count,
    )


@dispatch.register_operation("tail")
def compile_tail(
    state: dispatch.CompileState,
    n: int = 10,
    columns: Optional[List[str]] = None,
) -> Relation:
    count = _validate_limit(n)
    relation = state.relation
    output = _resolve_columns(relation, columns if columns is not None else "*")
    q = _sql_quote(relation.dialect)
    order = f"ORDER BY {q(MF_IDX)} ASC" if MF_IDX in relation.columns else ""
    needed = list(output)
    if MF_IDX in relation.columns and MF_IDX not in needed:
        needed.append(MF_IDX)
    inner_select = ", ".join(q(column) for column in needed)
    inner_sql = (
        f'SELECT {inner_select}, ROW_NUMBER() OVER ({order}) AS "_mf_rn", '
        f'COUNT(*) OVER () AS "_mf_total" '
        f'FROM ({relation.sql}) AS "_base"'
    )
    tail = quote_identifier("_tail", relation.dialect)
    outer_select = ", ".join(f"{tail}.{q(column)}" for column in output)
    sql = (
        f'SELECT {outer_select} FROM ({inner_sql}) AS {tail} '
        f'WHERE {tail}."_mf_rn" > ({tail}."_mf_total" - {count}) '
        f'ORDER BY {tail}."_mf_rn" ASC'
    )
    return Relation(sql=sql, columns=tuple(output), dialect=relation.dialect)


@dispatch.register_operation("sample")
def compile_sample(
    state: dispatch.CompileState,
    n: int = 10,
    columns: Optional[List[str]] = None,
    random_state: Optional[int] = None,
) -> Relation:
    count = _validate_limit(n)
    relation = state.relation
    output = _resolve_columns(relation, columns if columns is not None else "*")
    dialect = relation.dialect
    if random_state is None:
        order_expr = "rand()" if dialect == "clickhouse" else "RANDOM()"
    else:
        if isinstance(random_state, bool) or not isinstance(random_state, int):
            raise OperationError("random_state must be an integer")
        if MF_IDX not in relation.columns:
            order_expr = "rand()" if dialect == "clickhouse" else "RANDOM()"
        elif dialect == "clickhouse":
            idx = quote_identifier(MF_IDX, dialect)
            alias = quote_identifier("_src", dialect)
            order_expr = (
                f"cityHash64(concat(toString({alias}.{idx}), "
                f"':{random_state}'))"
            )
        else:
            idx = quote_identifier(MF_IDX, dialect)
            alias = quote_identifier("_src", dialect)
            order_expr = (
                f"md5(CAST({alias}.{idx} AS VARCHAR) "
                f"|| ':{random_state}')"
            )
    return select_columns(
        relation,
        output,
        order_by=[order_expr],
        limit=count,
    )


@dispatch.register_operation("select_dtypes")
async def compile_select_dtypes(
    state: dispatch.CompileState,
    include: Optional[Union[str, List[str]]] = None,
    exclude: Optional[Union[str, List[str]]] = None,
    chunk_size: Optional[int] = None,
) -> Relation:
    if chunk_size is not None:
        raise OperationError(
            "chunk_size streaming is not supported in sql_builder mode"
        )
    if include is None and exclude is None:
        raise OperationError("At least one of 'include' or 'exclude' must be specified")
    relation = state.relation
    metadata = await state.context.source_metadata()
    include_set = (
        {str(item).lower() for item in ([include] if isinstance(include, str) else include)}
        if include is not None
        else None
    )
    exclude_set = (
        {str(item).lower() for item in ([exclude] if isinstance(exclude, str) else exclude)}
        if exclude is not None
        else None
    )
    selected = [
        column for column in visible_columns(relation.columns)
        if metadata.column_type(column) is not None
        and str(column) in metadata.column_types
    ]
    if include_set is not None:
        selected = [
            column for column in selected
            if DataSelectionOps._classify_column_type(
                str(metadata.column_types[column])
            ) in include_set
        ]
    if exclude_set is not None:
        selected = [
            column for column in selected
            if DataSelectionOps._classify_column_type(
                str(metadata.column_types[column])
            ) not in exclude_set
        ]
    if not selected:
        raise OperationError("No columns match the given dtypes.")
    selected = sorted(selected)
    return select_columns(
        relation,
        selected,
        order_by=_row_order(relation),
    )


@dispatch.register_operation("get")
def compile_get(
    state: dispatch.CompileState,
    keys: Union[str, List[str]],
    default: Any = None,
) -> Relation:
    relation = state.relation
    if isinstance(keys, str):
        keys = [keys]
    if not keys:
        raise OperationError("keys must contain at least one column name")
    lookup = _lookup_map(relation)
    q = _sql_quote(relation.dialect)
    alias = q("_src")
    expressions: List[str] = []
    output: List[str] = []
    seen = set()
    for key in keys:
        if not isinstance(key, str) or not key:
            raise OperationError("Column keys must be non-empty strings")
        safe = sanitize_identifier(key, allow_qualified=False)
        try:
            assert_user_column(safe)
        except ValueError as exc:
            raise OperationError(str(exc)) from exc
        if safe in seen:
            continue
        seen.add(safe)
        actual = lookup.get(safe.lower())
        if actual is not None:
            expressions.append(f"{alias}.{q(actual)} AS {q(safe)}")
        else:
            expressions.append(
                f"{render_literal(default, relation.dialect)} AS {q(safe)}"
            )
        output.append(safe)
    return select_expressions(
        relation,
        expressions,
        columns=output,
        order_by=_row_order(relation),
    )


@dispatch.register_operation("at")
def compile_at(
    state: dispatch.CompileState,
    row_label: Any,
    column_label: str,
    index_column: Optional[str] = None,
) -> Relation:
    relation = state.relation
    column = _resolve_column(relation, column_label)
    if index_column is None:
        index = (
            _resolve_column(relation, "id")
            if "id" in relation.columns
            else _resolve_column(relation, relation.visible_columns[0])
        )
    else:
        index = _resolve_column(relation, index_column)
    alias = quote_identifier("_src", relation.dialect)
    where = (
        f"{alias}.{quote_identifier(index, relation.dialect)} = "
        f"{render_literal(row_label, relation.dialect)}"
    )
    return select_columns(
        relation,
        [column],
        where=where,
        limit=1,
    )


@dispatch.register_operation("iat")
def compile_iat(
    state: dispatch.CompileState,
    row_position: int,
    column_label: str,
    order_by: Union[str, List[str]],
) -> Relation:
    if isinstance(row_position, bool) or not isinstance(row_position, int) or row_position < 0:
        raise OperationError("row_position must be a non-negative integer")
    relation = state.relation
    column = _resolve_column(relation, column_label)
    order_columns = (
        [order_by] if isinstance(order_by, str) else list(order_by)
    )
    if not order_columns:
        raise OperationError("order_by must provide at least one column")
    q = _sql_quote(relation.dialect)
    alias = quote_identifier("_iat_src", relation.dialect)
    order_terms = ", ".join(
        f"{alias}.{q(_resolve_column(relation, item))}" for item in order_columns
    )
    inner = (
        f'SELECT {alias}.{q(column)} AS "_mf_value", '
        f'ROW_NUMBER() OVER (ORDER BY {order_terms}) AS "_mf_rn" '
        f'FROM ({relation.sql}) AS {alias}'
    )
    iat = quote_identifier("_iat", relation.dialect)
    sql = (
        f"SELECT {q('_mf_value')} AS {q(column)} FROM ({inner}) AS {iat} "
        f'WHERE {iat}."_mf_rn" = {row_position + 1}'
    )
    return Relation(sql=sql, columns=(column,), dialect=relation.dialect)


# ── asof ────────────────────────────────────────────────────────────────


def _parse_asof_timestamp(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return datetime.fromisoformat(text)


def _normalize_asof_value(value: Any, column_type: str) -> Any:
    kind = DataSelectionOps._classify_column_type(column_type or "")
    if kind in ("date", "timestamp"):
        parsed = _parse_asof_timestamp(value)
        return parsed.date() if kind == "date" else parsed
    if kind == "numeric" and isinstance(value, str):
        parsed_float = float(value)
        return int(parsed_float) if parsed_float.is_integer() else parsed_float
    return value


def _null_cast(column: str, dialect: str, types: Optional[Dict[str, str]]) -> str:
    q = quote_identifier(column, dialect)
    type_name = (types or {}).get(column)
    if dialect == "clickhouse":
        if type_name and not type_name.startswith("Nullable("):
            return f'CAST(NULL AS Nullable({type_name})) AS {q}'
        if type_name:
            return f"CAST(NULL AS {type_name}) AS {q}"
        return f"NULL AS {q}"
    if type_name:
        return f"CAST(NULL AS {type_name}) AS {q}"
    return f"NULL AS {q}"


@dispatch.register_operation("asof")
async def compile_asof(
    state: dispatch.CompileState,
    where: Union[str, List[str], datetime, date],
    on: str,
    subset: Optional[Union[str, List[str]]] = None,
    chunk_size: Optional[int] = None,
) -> Relation:
    if chunk_size is not None:
        raise OperationError(
            "chunk_size streaming is not supported in sql_builder mode"
        )
    relation = state.relation
    metadata = await state.context.source_metadata()
    on_column = _resolve_column(relation, on)
    on_type = metadata.column_type(on_column) or ""
    all_columns = list(visible_columns(relation.columns))
    if subset is None:
        subset_columns = all_columns
    elif isinstance(subset, str):
        subset_columns = [_resolve_column(relation, subset)]
    else:
        subset_columns = [_resolve_column(relation, c) for c in subset]
    if not subset_columns:
        raise OperationError("subset cannot be empty")

    if isinstance(where, (str, datetime, date)):
        where_values = [where]
    else:
        where_values = list(where)
    if not where_values:
        raise OperationError("where cannot be empty")

    q = _sql_quote(relation.dialect)
    alias = quote_identifier("_src", relation.dialect)
    on_q = f'{alias}.{q(on_column)}'
    subset_condition = " AND ".join(
        f'{alias}.{q(column)} IS NOT NULL' for column in subset_columns
    )
    output_select = ", ".join(q(column) for column in all_columns)

    branch_sqls: List[str] = []
    for ordinal, raw_value in enumerate(where_values):
        value = _normalize_asof_value(raw_value, on_type)
        literal = render_literal(value, relation.dialect)
        where_clause = f"{on_q} <= {literal} AND {subset_condition}"
        branch = (
            f"SELECT {output_select}, {ordinal} AS \"_mf_ord\" "
            f'FROM ({relation.sql}) AS {alias} '
            f"WHERE {where_clause} "
            f"ORDER BY {on_q} DESC LIMIT 1"
        )
        null_select = ", ".join(
            _null_cast(column, relation.dialect, dict(metadata.column_types))
            for column in all_columns
        )
        missing = (
            f"SELECT {null_select}, {ordinal} AS \"_mf_ord\" "
            f"WHERE NOT EXISTS ("
            f"SELECT 1 FROM ({relation.sql}) AS {alias} WHERE {where_clause}"
            f")"
        )
        branch_sqls.extend([f"({branch})", f"({missing})"])

    union_sql = " UNION ALL ".join(branch_sqls)
    asof = quote_identifier("_asof", relation.dialect)
    outer_select = ", ".join(f"{asof}.{q(column)}" for column in all_columns)
    sql = (
        f"SELECT {outer_select} FROM ({union_sql}) AS {asof} "
        f'ORDER BY {asof}."_mf_ord" ASC'
    )
    return Relation(sql=sql, columns=tuple(all_columns), dialect=relation.dialect)


# ── iloc ────────────────────────────────────────────────────────────────


def _parse_slice_text(indexer: Any) -> Any:
    if not isinstance(indexer, str) or ":" not in indexer:
        return indexer
    parts = indexer.split(":")
    if len(parts) > 3:
        raise OperationError(f"Invalid slice expression: '{indexer}'")
    parsed: List[Optional[int]] = []
    for part in parts:
        part = part.strip()
        parsed.append(None if part == "" else int(part))
    while len(parsed) < 3:
        parsed.append(None)
    return slice(parsed[0], parsed[1], parsed[2])


def _resolve_col_indexer(relation: Relation, indexer: Any) -> List[str]:
    all_columns = list(visible_columns(relation.columns))
    size = len(all_columns)
    if indexer is None:
        return all_columns
    if isinstance(indexer, str):
        if ":" in indexer:
            return _resolve_column_positions(relation, _parse_slice_text(indexer), size)
        return [_resolve_column(relation, indexer)]
    if isinstance(indexer, int):
        positions = [indexer]
    elif isinstance(indexer, slice):
        return _resolve_column_positions(relation, indexer, size)
    elif isinstance(indexer, (list, tuple)):
        if indexer and all(isinstance(item, str) for item in indexer):
            return [_resolve_column(relation, item) for item in indexer]
        if indexer and all(isinstance(item, bool) for item in indexer):
            if len(indexer) != size:
                raise OperationError(
                    f"Boolean column indexer length ({len(indexer)}) must match "
                    f"column count ({size})"
                )
            positions = [i for i, keep in enumerate(indexer) if keep]
        else:
            positions = []
            for item in indexer:
                if isinstance(item, bool) or not isinstance(item, int):
                    raise OperationError("Column positions must be integers")
                positions.append(item + size if item < 0 else item)
    else:
        raise OperationError(f"Unsupported column indexer type: {type(indexer)}")
    result = []
    for pos in positions:
        if pos < 0 or pos >= size:
            raise OperationError(f"column index {pos} out of bounds")
        result.append(all_columns[pos])
    return result


def _resolve_column_positions(relation: Relation, indexer: slice, size: int) -> List[str]:
    all_columns = list(visible_columns(relation.columns))
    return [all_columns[i] for i in range(*indexer.indices(size))]


def _row_position_source(relation: Relation) -> str:
    q = _sql_quote(relation.dialect)
    if MF_IDX in relation.columns:
        window = (
            f'ROW_NUMBER() OVER (ORDER BY {q("_mf_base")}.{q(MF_IDX)} ASC)'
        )
    else:
        window = "ROW_NUMBER() OVER ()"
    return (
        f'SELECT "_mf_base".*, {window} - 1 AS "_mf_pos", '
        f'COUNT(*) OVER () AS "_mf_total" '
        f'FROM ({relation.sql}) AS "_mf_base"'
    )


def _slice_condition(relation: Relation, indexer: slice) -> Tuple[str, str]:
    q = _sql_quote(relation.dialect)
    pos = q("_mf_pos")
    total = q("_mf_total")
    step = 1 if indexer.step is None else int(indexer.step)
    if step == 0:
        raise OperationError("slice step cannot be zero")
    start = indexer.start
    stop = indexer.stop
    conditions: List[str] = []
    if step > 0:
        if start is None:
            start_expr = "0"
        elif start >= 0:
            start_expr = str(start)
        else:
            start_expr = f"GREATEST({total} + ({start}), 0)"
        conditions.append(f"{pos} >= {start_expr}")
        if stop is not None:
            if stop >= 0:
                stop_expr = str(stop)
            else:
                stop_expr = f"GREATEST({total} + ({stop}), 0)"
            conditions.append(f"{pos} < {stop_expr}")
        if step > 1:
            conditions.append(f"MOD({pos} - ({start_expr}), {step}) = 0")
        order = f"{pos} ASC"
    else:
        if start is None:
            start_expr = f"({total} - 1)"
        elif start >= 0:
            start_expr = f"LEAST({start}, {total} - 1)"
        else:
            start_expr = f"GREATEST({total} + ({start}), -1)"
        conditions.append(f"{pos} <= {start_expr}")
        if stop is not None:
            if stop >= 0:
                stop_expr = str(stop)
            else:
                stop_expr = f"{total} + ({stop})"
            conditions.append(f"{pos} > {stop_expr}")
        if step < -1:
            conditions.append(
                f"MOD(({start_expr}) - {pos}, {abs(step)}) = 0"
            )
        order = f"{pos} DESC"
    return " AND ".join(conditions), order


@dispatch.register_operation("iloc")
def compile_iloc(
    state: dispatch.CompileState,
    row_indexer: Any = None,
    col_indexer: Any = None,
    columns: Optional[Union[str, List[str], Tuple[str, ...]]] = None,
    index_column: Optional[str] = None,
) -> Relation:
    relation = state.relation
    q = _sql_quote(relation.dialect)
    src_alias = q("_src")

    if isinstance(row_indexer, tuple):
        if col_indexer is not None:
            raise OperationError(
                "Pass either tuple row_indexer=(rows, cols) or col_indexer separately"
            )
        if len(row_indexer) != 2:
            raise OperationError(
                "Tuple row_indexer must have exactly two items: (row_indexer, col_indexer)"
            )
        row_indexer, col_indexer = row_indexer
    if isinstance(columns, (str, list, tuple)) and columns in ("*", ["*"], ("*",)):
        columns = None
    if columns is not None and col_indexer is not None:
        raise OperationError("Use either `col_indexer` or `columns`, not both")
    if columns is not None:
        if isinstance(columns, str):
            selected_cols = [_resolve_column(relation, columns)]
        elif isinstance(columns, (list, tuple)):
            if not columns or not all(isinstance(c, str) for c in columns):
                raise OperationError("columns must contain non-empty column names")
            selected_cols = [_resolve_column(relation, c) for c in columns]
        else:
            raise OperationError("columns must be a list of column names or '*'")
    else:
        row_indexer = _parse_slice_text(row_indexer)
        col_indexer = _parse_slice_text(col_indexer)
        selected_cols = _resolve_col_indexer(relation, col_indexer)

    if not selected_cols:
        raise OperationError("No columns selected")
    output_select = ", ".join(q(column) for column in selected_cols)
    output_columns = tuple(selected_cols)

    # Raw WHERE condition or label list.
    if isinstance(row_indexer, str):
        condition = row_indexer.strip().rstrip(";")
        if not condition or ";" in condition:
            raise OperationError(
                "row_indexer string cannot contain ';' or be empty"
            )
        sql = (
            f"SELECT {output_select} FROM ({relation.sql}) AS {src_alias} "
            f"WHERE {condition}"
        )
        if MF_IDX in relation.columns:
            sql += f" ORDER BY {src_alias}.{q(MF_IDX)} ASC"
        return Relation(sql=sql, columns=output_columns, dialect=relation.dialect)
    if (
        isinstance(row_indexer, (list, tuple))
        and index_column is not None
        and row_indexer
        and all(isinstance(item, str) for item in row_indexer)
    ):
        index = _resolve_column(relation, index_column)
        literals = ", ".join(
            render_literal(item, relation.dialect) for item in row_indexer
        )
        sql = (
            f"SELECT {output_select} FROM ({relation.sql}) AS {src_alias} "
            f"WHERE {src_alias}.{q(index)} IN ({literals})"
        )
        if MF_IDX in relation.columns:
            sql += f" ORDER BY {src_alias}.{q(MF_IDX)} ASC"
        return Relation(sql=sql, columns=output_columns, dialect=relation.dialect)

    pos_src = _row_position_source(relation)
    pos = q("_mf_pos")
    pos_alias = q("_mf_pos_src")
    cols_sql = ", ".join(f"{pos_alias}.{q(col)}" for col in selected_cols)

    if row_indexer is None:
        sql = (
            f"SELECT {cols_sql} FROM ({pos_src}) AS {pos_alias} "
            f'ORDER BY {pos_alias}.{pos} ASC'
        )
        return Relation(sql=sql, columns=output_columns, dialect=relation.dialect)

    if isinstance(row_indexer, slice):
        condition, order = _slice_condition(relation, row_indexer)
        sql = (
            f"SELECT {cols_sql} FROM ({pos_src}) AS {pos_alias} "
            f'WHERE {condition} ORDER BY {pos_alias}.{order}'
        )
        return Relation(sql=sql, columns=output_columns, dialect=relation.dialect)

    if isinstance(row_indexer, int) and not isinstance(row_indexer, bool):
        if row_indexer < 0:
            condition = f"{pos} = {q('_mf_total')} + ({row_indexer})"
        else:
            condition = f"{pos} = {row_indexer}"
        sql = (
            f"SELECT {cols_sql} FROM ({pos_src}) AS {pos_alias} "
            f'WHERE {condition} ORDER BY {pos_alias}.{pos} ASC'
        )
        return Relation(sql=sql, columns=output_columns, dialect=relation.dialect)

    if isinstance(row_indexer, (list, tuple)):
        if row_indexer and all(isinstance(item, bool) for item in row_indexer):
            true_positions = [i for i, keep in enumerate(row_indexer) if keep]
            total_check = f'{q("_mf_total")} = {len(row_indexer)}'
            if not true_positions:
                sql = (
                    f"SELECT {cols_sql} FROM ({pos_src}) AS {pos_alias} "
                    f"WHERE {total_check} AND 1 = 0"
                )
            elif len(true_positions) == 1:
                sql = (
                    f"SELECT {cols_sql} FROM ({pos_src}) AS {pos_alias} "
                    f"WHERE {total_check} AND {pos} = {true_positions[0]} "
                    f'ORDER BY {pos_alias}.{pos} ASC'
                )
            else:
                positions_sql = ", ".join(str(p) for p in true_positions)
                sql = (
                    f"SELECT {cols_sql} FROM ({pos_src}) AS {pos_alias} "
                    f"WHERE {total_check} AND {pos} IN ({positions_sql}) "
                    f'ORDER BY {pos_alias}.{pos} ASC'
                )
            return Relation(sql=sql, columns=output_columns, dialect=relation.dialect)

        positions: List[int] = []
        for item in row_indexer:
            if isinstance(item, bool) or not isinstance(item, int):
                raise OperationError("row positions must be integers")
            positions.append(item)
        if not positions:
            sql = (
                f"SELECT {cols_sql} FROM ({pos_src}) AS {pos_alias} "
                f"WHERE 1 = 0"
            )
            return Relation(sql=sql, columns=output_columns, dialect=relation.dialect)
        branches: List[str] = []
        for ordinal, position in enumerate(positions):
            condition = (
                f"{pos} = {q('_mf_total')} + ({position})"
                if position < 0
                else f"{pos} = {position}"
            )
            branches.append(
                f"SELECT {cols_sql}, {ordinal} AS \"_mf_ord\" "
                f"FROM ({pos_src}) AS {pos_alias} WHERE {condition}"
            )
        union_sql = " UNION ALL ".join(branches)
        iloc_alias = q("_iloc")
        outer_select = ", ".join(
            f"{iloc_alias}.{q(col)}" for col in selected_cols
        )
        sql = (
            f"SELECT {outer_select} FROM ({union_sql}) AS {iloc_alias} "
            f'ORDER BY {iloc_alias}."_mf_ord" ASC'
        )
        return Relation(sql=sql, columns=output_columns, dialect=relation.dialect)

    raise OperationError(f"Unsupported row indexer type: {type(row_indexer)}")
