"""Compile reshape operations to standalone SELECT queries."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

from memframe.core.indexing import assert_user_column
from memframe.exceptions import ConfigurationError, OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.cleaning.base import col_ref, project_many, q, resolve_column
from memframe.sqlbuilder.expressions import sanitize_identifier
from memframe.sqlbuilder.query import Relation
from memframe.sqlbuilder.render import render_literal


def _normalize_columns(value: Any, name: str) -> List[str]:
    if isinstance(value, str):
        return [value]
    try:
        items = list(value)
    except TypeError as exc:
        raise OperationError(f"{name} must be a column or list of columns") from exc
    if not items:
        raise OperationError(f"{name} must name at least one column")
    return [str(item) for item in items]


def _safe_new_name(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise OperationError(f"{name} must be a non-empty string")
    try:
        safe = sanitize_identifier(value, allow_qualified=False)
        assert_user_column(safe)
    except (ConfigurationError, ValueError) as exc:
        raise OperationError(str(exc)) from exc
    return safe


def _cast_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise OperationError(f"{name} must be a boolean")
    return value


def _explode_sql(
    relation: Relation,
    targets: List[str],
    base_cols: List[str],
) -> str:
    dialect = relation.dialect
    if dialect == "duckdb":
        base_alias = q(dialect, "base")
        base_select = ", ".join(
            f"{base_alias}.{q(dialect, col)}" for col in base_cols
        )
        unnest_parts = []
        for col in targets:
            col_q = q(dialect, col)
            ref = f"{base_alias}.{col_q}"
            list_expr = (
                f"CASE WHEN {ref} IS NULL THEN [] "
                f"WHEN starts_with(trim({ref}), '[') THEN "
                f"str_split(replace(replace(replace(replace({ref}, "
                f"'[', ''), ']', ''), '''', ''), '\"', ''), ',') "
                f"ELSE list_value({ref}) END"
            )
            unnest_parts.append(f"UNNEST({list_expr}) AS {col_q}")
        parts = [part for part in (base_select, ", ".join(unnest_parts)) if part]
        return (
            f"SELECT {', '.join(parts)} FROM ({relation.sql}) AS {base_alias}"
        )

    if dialect == "postgres":
        base_alias = q(dialect, "base")
        base_select = ", ".join(
            f"{base_alias}.{q(dialect, col)}" for col in base_cols
        )
        lateral_parts = []
        exploded_cols = []
        for col in targets:
            col_q = q(dialect, col)
            ref = f"{base_alias}.{col_q}"
            lateral_parts.append(
                f"unnest(CASE WHEN {ref} IS NULL THEN ARRAY[]::text[] "
                f"WHEN {ref}::text LIKE '[%' THEN "
                f"string_to_array(replace(replace(replace(replace("
                f"{ref}::text, '[', ''), ']', ''), '''', ''), '\"', ''), ',') "
                f"ELSE ARRAY[{ref}::text] END) AS {col_q}"
            )
            exploded_cols.append(f"{q(dialect, 'exploded')}.{col_q}")
        exploded_select = ", ".join(exploded_cols)
        select_parts = [
            part for part in (base_select, exploded_select) if part
        ]
        lateral_sql = ",\n".join(lateral_parts)
        return (
            f"SELECT {', '.join(select_parts)} "
            f"FROM ({relation.sql}) AS {base_alias}, "
            f"LATERAL (SELECT {lateral_sql}) AS {q(dialect, 'exploded')}"
        )

    base_alias = q(dialect, "base")
    sub_alias = q(dialect, "sub")
    idx_alias = q(dialect, "arr_idx")
    sub_parts = [
        f"{base_alias}.{q(dialect, col)}" for col in base_cols
    ]
    array_aliases: List[str] = []
    for col in targets:
        col_q = q(dialect, col)
        ref = f"{base_alias}.{col_q}"
        clean_expr = (
            f"replaceAll(replaceAll(replaceAll(replaceAll("
            f"CAST({ref} AS String), '[', ''), ']', ''), '\\'', ''), "
            f"'\"', '')"
        )
        array_alias = q(dialect, f"{col}_arr")
        array_expr = (
            f"CASE WHEN {ref} IS NULL THEN emptyArrayString() "
            f"WHEN startsWith(trim(CAST({ref} AS String)), '[') THEN "
            f"arrayMap(x -> trim(x), splitByString(',', {clean_expr})) "
            f"ELSE [CAST({ref} AS String)] END"
        )
        sub_parts.append(f"{array_expr} AS {array_alias}")
        array_aliases.append((col, array_alias))
    if len(targets) == 1:
        idx_expr = f"range(1, length({array_aliases[0][1]}) + 1)"
    else:
        lengths = ", ".join(
            f"length({alias})" for _, alias in array_aliases
        )
        idx_expr = f"range(1, greatest({lengths}) + 1)"
    sub_parts.append(f"arrayJoin({idx_expr}) AS {idx_alias}")
    inner = (
        f"SELECT {', '.join(sub_parts)} "
        f"FROM ({relation.sql}) AS {base_alias}"
    )
    outer_parts = [
        f"{sub_alias}.{q(dialect, col)}" for col in base_cols
    ]
    for col, array_alias in array_aliases:
        outer_parts.append(
            f"{sub_alias}.{array_alias}[{sub_alias}.{idx_alias}] "
            f"AS {q(dialect, col)}"
        )
    return (
        f"SELECT {', '.join(outer_parts)} FROM ({inner}) AS {sub_alias}"
    )


@dispatch.register_operation("explode")
async def compile_explode(
    state,
    column: Any,
    chunk_size: Optional[int] = None,
) -> Relation:
    if chunk_size is not None:
        raise OperationError(
            "chunk_size streaming is not supported in sql_builder mode"
        )
    relation = state.relation
    requested = _normalize_columns(column, "column")
    targets: List[str] = []
    for name in requested:
        resolved = resolve_column(relation, name)
        if resolved not in targets:
            targets.append(resolved)
    target_set = set(targets)
    base_cols = [
        str(col) for col in relation.columns if str(col) not in target_set
    ]
    sql = _explode_sql(relation, targets, base_cols)
    return Relation(
        sql=sql,
        columns=[*base_cols, *targets],
        dialect=relation.dialect,
    )


@dispatch.register_operation("melt")
async def compile_melt(
    state,
    id_vars: Any,
    value_vars: Any,
    var_name: str = "variable",
    value_name: str = "value",
    chunk_size: Optional[int] = None,
) -> Relation:
    if chunk_size is not None:
        raise OperationError(
            "chunk_size streaming is not supported in sql_builder mode"
        )
    relation = state.relation
    dialect = relation.dialect
    if id_vars is None:
        id_values: List[str] = []
    elif isinstance(id_vars, str):
        id_values = [id_vars]
    else:
        id_values = [str(col) for col in id_vars]
    id_cols = [resolve_column(relation, name) for name in id_values]

    if value_vars is None:
        visible = [str(col) for col in relation.visible_columns]
        value_cols = [col for col in visible if col not in set(id_cols)]
    else:
        if isinstance(value_vars, str):
            raw_values = [value_vars]
        else:
            raw_values = [str(col) for col in value_vars]
        value_cols = [resolve_column(relation, name) for name in raw_values]
    if not value_cols:
        raise OperationError("value_vars cannot be empty")

    safe_var_name = _safe_new_name(var_name, "var_name")
    safe_value_name = _safe_new_name(value_name, "value_name")
    existing = {str(col).lower() for col in relation.columns}
    if safe_value_name.lower() in existing:
        raise OperationError(
            f"value_name '{value_name}' already exists in table"
        )

    src_alias = q(dialect, "_src")
    unions = []
    for col in value_cols:
        parts = [
            f"{src_alias}.{q(dialect, col_id)}" for col_id in id_cols
        ]
        parts.append(
            f"{render_literal(col, dialect)} AS {q(dialect, safe_var_name)}"
        )
        parts.append(
            f"{src_alias}.{q(dialect, col)} AS {q(dialect, safe_value_name)}"
        )
        unions.append(
            f"SELECT {', '.join(parts)} FROM ({relation.sql}) AS {src_alias}"
        )
    return Relation(
        sql="\nUNION ALL\n".join(unions),
        columns=[*id_cols, safe_var_name, safe_value_name],
        dialect=dialect,
    )


def _unsupported_shape(name: str) -> None:
    raise OperationError(
        f"{name} is not supported in sql_builder mode because its output "
        f"shape depends on data values"
    )


@dispatch.register_operation("pivot")
async def compile_pivot(
    state,
    index: Any,
    columns: Any,
    values: Any,
    chunk_size: Optional[int] = None,
) -> Relation:
    _unsupported_shape("pivot")


@dispatch.register_operation("pivot_table")
async def compile_pivot_table(
    state,
    index: Any = None,
    columns: Any = None,
    values: Any = None,
    aggfunc: str = "mean",
    fill_value: Any = None,
    chunk_size: Optional[int] = None,
) -> Relation:
    _unsupported_shape("pivot_table")


@dispatch.register_operation("crosstab")
async def compile_crosstab(
    state,
    index: Any,
    columns: Any,
    values: Any = None,
    aggfunc: Any = None,
    margins: bool = False,
    normalize: Any = False,
    chunk_size: Optional[int] = None,
) -> Relation:
    _unsupported_shape("crosstab")


@dispatch.register_operation("transpose")
async def compile_transpose(
    state,
    chunk_size: Optional[int] = None,
) -> Relation:
    _unsupported_shape("transpose")


def _float_expression(expression: str, dialect: str) -> str:
    if dialect == "clickhouse":
        return f"toFloat64({expression})"
    if dialect == "postgres":
        return f"CAST({expression} AS DOUBLE PRECISION)"
    return f"CAST({expression} AS DOUBLE)"


def _rank_expression(
    relation: Relation,
    column: str,
    method: str,
    na_option: str,
    ascending: bool,
    pct: bool,
    partition_cols: Sequence[str] = (),
) -> str:
    dialect = relation.dialect
    raw = col_ref(relation, column)
    if method not in ("average", "min", "max", "dense", "first"):
        raise OperationError(f"Unsupported method: {method}")
    if na_option not in ("keep", "top", "bottom"):
        raise OperationError(
            "na_option must be 'keep', 'top', or 'bottom'"
        )
    order = "ASC" if ascending else "DESC"
    if na_option == "top":
        nulls = " NULLS FIRST"
    elif na_option == "bottom":
        nulls = " NULLS LAST"
    else:
        nulls = ""
    order_clause = f"{raw} {order}{nulls}"

    partition_sql = ""
    if partition_cols:
        partition_sql = "PARTITION BY " + ", ".join(
            col_ref(relation, col) for col in partition_cols
        ) + " "
    over = f"OVER ({partition_sql}ORDER BY {order_clause})"
    if method == "min":
        base_rank = f"RANK() {over}"
    elif method == "dense":
        base_rank = f"DENSE_RANK() {over}"
    elif method == "first":
        base_rank = f"ROW_NUMBER() {over}"
    else:
        count_partition = (
            ", ".join(col_ref(relation, col) for col in partition_cols)
        )
        if count_partition:
            count_partition += f", {raw}"
        else:
            count_partition = raw
        tie_count = f"COUNT(*) OVER (PARTITION BY {count_partition})"
        if method == "max":
            base_rank = f"RANK() {over} + {tie_count} - 1"
        else:
            base_rank = f"(RANK() {over} + RANK() {over} + {tie_count} - 1) / 2.0"

    if pct:
        denominator = (
            f"COUNT(*) OVER (PARTITION BY {', '.join(col_ref(relation, col) for col in partition_cols)})"
            if partition_cols
            else "COUNT(*) OVER ()"
        )
        base_rank = (
            f"{_float_expression(f'({base_rank})', dialect)} / "
            f"NULLIF({denominator}, 0)"
        )

    if na_option == "keep":
        return f"CASE WHEN {raw} IS NULL THEN NULL ELSE {base_rank} END"
    return base_rank


@dispatch.register_operation("rank")
async def compile_rank(
    state,
    columns: Any,
    method: str = "average",
    na_option: str = "keep",
    ascending: bool = True,
    pct: bool = False,
    chunk_size: Optional[int] = None,
) -> Relation:
    if chunk_size is not None:
        raise OperationError(
            "chunk_size streaming is not supported in sql_builder mode"
        )
    relation = state.relation
    requested = _normalize_columns(columns, "columns")
    resolved = [resolve_column(relation, name) for name in requested]
    ascending = _cast_bool("ascending", ascending)
    pct = _cast_bool("pct", pct)
    targets = []
    for column in resolved:
        expression = _rank_expression(
            relation,
            column,
            method,
            na_option,
            ascending,
            pct,
        )
        target = sanitize_identifier(
            f"{column}_rank", allow_qualified=False
        )
        targets.append((target, expression))
    return project_many(relation, targets)


@dispatch.register_operation("groupby_rank")
async def compile_groupby_rank(
    state,
    groupby: Any,
    columns: Any,
    method: str = "average",
    ascending: bool = True,
    na_option: str = "keep",
    pct: bool = False,
    chunk_size: Optional[int] = None,
) -> Relation:
    if chunk_size is not None:
        raise OperationError(
            "chunk_size streaming is not supported in sql_builder mode"
        )
    relation = state.relation
    group_names = _normalize_columns(groupby, "groupby")
    group_cols = [resolve_column(relation, name) for name in group_names]
    requested = _normalize_columns(columns, "columns")
    resolved = [resolve_column(relation, name) for name in requested]
    ascending = _cast_bool("ascending", ascending)
    pct = _cast_bool("pct", pct)
    targets = []
    for column in resolved:
        expression = _rank_expression(
            relation,
            column,
            method,
            na_option,
            ascending,
            pct,
            tuple(group_cols),
        )
        target = sanitize_identifier(
            f"{column}_rank", allow_qualified=False
        )
        targets.append((target, expression))
    return project_many(relation, targets)
