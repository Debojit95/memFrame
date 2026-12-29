"""Compile merge, join, and concat operations to standalone SELECT queries."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.expressions import sanitize_identifier
from memframe.sqlbuilder.query import Relation
from memframe.sqlbuilder.render import quote_identifier


def _q(dialect: str, name: str) -> str:
    return quote_identifier(name, dialect)


def _normalize_names(value: Any, name: str) -> List[str]:
    if isinstance(value, str):
        return [value]
    try:
        items = list(value)
    except TypeError as exc:
        raise OperationError(f"{name} must be a column name or list") from exc
    if not items:
        raise OperationError(f"{name} must not be empty")
    return [str(item) for item in items]


def _resolve_key(columns: Sequence[str], value: Any, side: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise OperationError(f"Join column names must be non-empty strings ({side})")
    safe = sanitize_identifier(value, allow_qualified=False)
    lowered = safe.lower()
    for column in columns:
        if str(column).lower() == lowered:
            return str(column)
    raise OperationError(f"Column '{value}' not found in {side} relation")


def _unique_alias(alias: str, used: set[str]) -> str:
    base = sanitize_identifier(alias, allow_qualified=False)
    candidate = base
    suffix = 1
    while candidate.lower() in used:
        candidate = sanitize_identifier(
            f"{base}_{suffix}", allow_qualified=False
        )
        suffix += 1
    used.add(candidate.lower())
    return candidate


def _is_chain(value: Any) -> bool:
    try:
        from memframe.chaining.chain import Chain
    except Exception:  # pragma: no cover - defensive import
        return False
    return isinstance(value, Chain)


async def _other_metadata(state: dispatch.CompileState, other: Any) -> Any:
    if _is_chain(other):
        raise OperationError(
            "Nested chain arguments are not supported in sql_builder mode yet"
        )
    getter = getattr(other, "_get_active_context", None)
    if not callable(getter):
        raise OperationError(
            "merge/join/concat right operand must be a dataset context in "
            "sql_builder mode"
        )
    table, schema = await getter()
    return await state.context.table_metadata(str(table), str(schema))


def _auto_cast(
    dialect: str,
    left_col: str,
    right_col: str,
    left_type: Any,
    right_type: Any,
) -> Tuple[str, str]:
    l_type = str(left_type or "").upper()
    r_type = str(right_type or "").upper()
    if dialect == "clickhouse":
        l_ts = "TIMESTAMP" in l_type or "DATETIME" in l_type
        r_ts = "TIMESTAMP" in r_type or "DATETIME" in r_type
        l_date = "DATE" in l_type and not l_ts
        r_date = "DATE" in r_type and not r_ts
        if l_ts and r_date:
            left_col = f"CAST({left_col} AS Date)"
        elif l_date and r_ts:
            right_col = f"CAST({right_col} AS Date)"
    else:
        if "TIMESTAMP" in l_type and "DATE" in r_type:
            left_col = f"CAST({left_col} AS DATE)"
        elif "DATE" in l_type and "TIMESTAMP" in r_type:
            right_col = f"CAST({right_col} AS DATE)"
    return left_col, right_col


def _join_condition(
    dialect: str,
    left_alias: str,
    right_alias: str,
    left_keys: Sequence[str],
    right_keys: Sequence[str],
    left_types: dict[str, Any],
    right_types: dict[str, Any],
) -> str:
    conditions = []
    for left_key, right_key in zip(left_keys, right_keys):
        l_col = f"{left_alias}.{_q(dialect, left_key)}"
        r_col = f"{right_alias}.{_q(dialect, right_key)}"
        l_col, r_col = _auto_cast(
            dialect,
            l_col,
            r_col,
            left_types.get(left_key.lower()),
            right_types.get(right_key.lower()),
        )
        conditions.append(f"{l_col} = {r_col}")
    return " AND ".join(conditions)


async def _compile_join(
    state: dispatch.CompileState,
    right_ops: Any,
    *,
    kind: str,
    how: str,
    on: Any,
    left_on: Any,
    right_on: Any,
    left_suffix: str,
    right_suffix: str,
    chunk_size: Any,
) -> Relation:
    if chunk_size is not None:
        raise OperationError(
            "chunk_size streaming is not supported in sql_builder mode"
        )
    relation = state.relation
    dialect = relation.dialect
    left_names = [str(col) for col in relation.visible_columns]
    if not left_names:
        if kind == "merge":
            raise OperationError("No columns found in left table")
        raise OperationError("No columns found in left table")

    right_meta = await _other_metadata(state, right_ops)
    right_names = [str(col) for col in right_meta.visible_columns]
    if not right_names:
        raise OperationError("No columns found in right table")

    if kind == "merge":
        if on:
            left_on = right_on = on
        if not left_on or not right_on:
            raise OperationError(
                "Must provide 'on' or both 'left_on' and 'right_on'"
            )
        left_values = _normalize_names(left_on, "left_on")
        right_values = _normalize_names(right_on, "right_on")
        if len(left_values) != len(right_values):
            raise OperationError("left_on and right_on must match length")
    else:
        if on is None:
            right_set = set(right_names)
            common = [col for col in left_names if col in right_set]
            if not common:
                raise OperationError("No common columns for join")
            left_values = right_values = common
        else:
            left_values = right_values = _normalize_names(on, "on")

    supported = {
        "inner": "INNER JOIN",
        "left": "LEFT JOIN",
        "right": "RIGHT JOIN",
        "outer": "FULL OUTER JOIN",
        "cross": "CROSS JOIN",
        "left_anti": "LEFT JOIN",
        "right_anti": "RIGHT JOIN",
    }
    if how not in supported:
        raise OperationError(f"Unsupported join type: {how}")

    left_keys = [_resolve_key(left_names, key, "left") for key in left_values]
    right_keys = [_resolve_key(right_names, key, "right") for key in right_values]
    if how in ("left_anti", "right_anti") and not left_keys:
        raise OperationError("Anti join requires at least one join key")

    overlap = set(left_names) & set(right_names)
    used: set[str] = set()
    select_parts: List[str] = []
    output_columns: List[str] = []
    left_alias = _q(dialect, "l")
    right_alias = _q(dialect, "r")

    for col in left_names:
        alias = (
            _unique_alias(col + (left_suffix or ""), used)
            if col in overlap
            else _unique_alias(col, used)
        )
        select_parts.append(
            f"{left_alias}.{_q(dialect, col)} AS {_q(dialect, alias)}"
        )
        output_columns.append(alias)
    for col in right_names:
        alias = (
            _unique_alias(col + (right_suffix or ""), used)
            if col in overlap
            else _unique_alias(col, used)
        )
        select_parts.append(
            f"{right_alias}.{_q(dialect, col)} AS {_q(dialect, alias)}"
        )
        output_columns.append(alias)

    join_sql = supported[how]
    where_sql = ""
    if how == "left_anti":
        where_sql = (
            f" WHERE {right_alias}.{_q(dialect, right_keys[0])} IS NULL"
        )
        condition_sql = ""
    elif how == "right_anti":
        where_sql = (
            f" WHERE {left_alias}.{_q(dialect, left_keys[0])} IS NULL"
        )
        condition_sql = ""
    elif how == "cross":
        condition_sql = ""
    else:
        left_meta = await state.context.source_metadata()
        left_types = {
            str(key).lower(): value
            for key, value in left_meta.column_types.items()
        }
        right_types = {
            str(key).lower(): value
            for key, value in right_meta.column_types.items()
        }
        condition_sql = _join_condition(
            dialect,
            left_alias,
            right_alias,
            left_keys,
            right_keys,
            left_types,
            right_types,
        )

    on_sql = f" ON {condition_sql}" if condition_sql else ""
    sql = (
        f"SELECT {', '.join(select_parts)} "
        f"FROM ({relation.sql}) AS {left_alias} "
        f"{join_sql} {right_meta.qualified_name} AS {right_alias}"
        f"{on_sql}{where_sql}"
    )
    return Relation(sql=sql, columns=output_columns, dialect=dialect)


@dispatch.register_operation("merge")
async def compile_merge(
    state,
    right_ops: Any,
    how: str = "inner",
    on: Any = None,
    left_on: Any = None,
    right_on: Any = None,
    suffixes: Tuple[str, str] = ("_x", "_y"),
    chunk_size: Optional[int] = None,
) -> Relation:
    if not isinstance(suffixes, (tuple, list)) or len(suffixes) != 2:
        raise OperationError("suffixes must be a pair of strings")
    return await _compile_join(
        state,
        right_ops,
        kind="merge",
        how=how,
        on=on,
        left_on=left_on,
        right_on=right_on,
        left_suffix=str(suffixes[0]),
        right_suffix=str(suffixes[1]),
        chunk_size=chunk_size,
    )


@dispatch.register_operation("join")
async def compile_join(
    state,
    right_ops: Any,
    how: str = "left",
    on: Any = None,
    lsuffix: str = "",
    rsuffix: str = "",
    chunk_size: Optional[int] = None,
) -> Relation:
    return await _compile_join(
        state,
        right_ops,
        kind="join",
        how=how,
        on=on,
        left_on=None,
        right_on=None,
        left_suffix=str(lsuffix or ""),
        right_suffix=str(rsuffix) if rsuffix else "_right",
        chunk_size=chunk_size,
    )


@dispatch.register_operation("concat")
async def compile_concat(
    state,
    other_ops_list: Any,
    axis: int = 0,
    join: str = "outer",
    ignore_index: bool = False,
    chunk_size: Optional[int] = None,
) -> Relation:
    if chunk_size is not None:
        raise OperationError(
            "chunk_size streaming is not supported in sql_builder mode"
        )
    if isinstance(other_ops_list, (str, bytes)) or not hasattr(
        other_ops_list, "__iter__"
    ):
        raise OperationError(
            "concat requires a list of dataset contexts in sql_builder mode"
        )
    others = list(other_ops_list)
    if not others:
        raise OperationError("Need at least 2 tables to concat")
    if axis not in (0, 1):
        raise OperationError("axis must be 0 or 1")
    if join not in ("outer", "inner"):
        raise OperationError("join must be 'outer' or 'inner'")

    relation = state.relation
    dialect = relation.dialect
    left_cols = [str(col) for col in relation.visible_columns]
    sources: List[Tuple[str, str, List[str]]] = []
    # kind: "left" uses relation.sql subquery; "table" uses qualified table.
    sources.append(("left", relation.sql, left_cols))
    for other in others:
        metadata = await _other_metadata(state, other)
        cols = [str(col) for col in metadata.visible_columns]
        sources.append(("table", metadata.qualified_name, cols))

    if axis == 0:
        column_sets = [set(cols) for _, _, cols in sources]
        if join == "outer":
            all_cols = sorted(set().union(*column_sets))
        else:
            all_cols = sorted(set.intersection(*column_sets))
        if not all_cols:
            raise OperationError("No columns available after join resolution")
        select_statements: List[str] = []
        for index, (kind, source_sql, cols) in enumerate(sources):
            if kind == "left":
                from_sql = f"({source_sql}) AS {_q(dialect, '_src')}"
            else:
                from_sql = source_sql
            parts = []
            col_set = set(cols)
            for col in all_cols:
                if col in col_set:
                    parts.append(_q(dialect, col))
                else:
                    parts.append(f"NULL AS {_q(dialect, col)}")
            select_statements.append(
                f"SELECT {', '.join(parts)} FROM {from_sql}"
            )
        union_sql = "\nUNION ALL\n".join(select_statements)
        output_cols = list(all_cols)
        if ignore_index:
            index_col = _q(dialect, "__index__")
            union_sql = (
                f"SELECT ROW_NUMBER() OVER () AS {index_col}, * "
                f"FROM ({union_sql}) AS {_q(dialect, '_union')}"
            )
            output_cols = ["__index__", *output_cols]
        return Relation(sql=union_sql, columns=output_cols, dialect=dialect)

    used: set[str] = set()
    output_columns: List[str] = []
    output_parts: List[str] = []
    subqueries: List[str] = []
    row_key = _q(dialect, "__memframe_concat_rn")
    for index, (kind, source_sql, cols) in enumerate(sources):
        alias = _q(dialect, f"t{index}")
        if kind == "left":
            from_sql = f"({source_sql}) AS {_q(dialect, '_src')}"
        else:
            from_sql = source_sql
        select_cols = ", ".join(_q(dialect, col) for col in cols)
        subqueries.append(
            f"(SELECT ROW_NUMBER() OVER () AS {row_key}, {select_cols} "
            f"FROM {from_sql}) AS {alias}"
        )
        for col in cols:
            out_alias = _unique_alias(col, used)
            output_parts.append(
                f"{alias}.{_q(dialect, col)} AS {_q(dialect, out_alias)}"
            )
            output_columns.append(out_alias)

    join_type = "FULL OUTER JOIN" if join == "outer" else "INNER JOIN"
    from_sql = subqueries[0]
    for index in range(1, len(subqueries)):
        alias = _q(dialect, f"t{index}")
        from_sql = (
            f"{from_sql} {join_type} {subqueries[index]} "
            f"ON {_q(dialect, 't0')}.{row_key} = {alias}.{row_key}"
        )
    sql = f"SELECT {', '.join(output_parts)} FROM {from_sql}"
    return Relation(sql=sql, columns=output_columns, dialect=dialect)
