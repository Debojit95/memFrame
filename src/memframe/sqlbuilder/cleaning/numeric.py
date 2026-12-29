"""Compile numeric cleaning and fill operations."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, List, Optional

from memframe.core.indexing import MF_IDX
from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.cleaning.base import (
    cleaned_name,
    col_ref,
    q,
    resolve_column,
)
from memframe.sqlbuilder.query import Relation, with_generated_column
from memframe.sqlbuilder.render import finalize_sql, render_literal


def _family(metadata, column: str) -> str:
    sql_type = str(metadata.column_types.get(column, "")).lower()
    if any(token in sql_type for token in ("timestamp", "datetime", "date", "time")):
        return "datetime"
    if any(token in sql_type for token in (
        "int", "float", "double", "decimal", "numeric", "real",
    )):
        return "numeric"
    return "categorical"


def _parse_dt(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError as exc:
        raise OperationError(f"invalid datetime value: {value!r}") from exc


def _numeric_literal(value: Any, dialect: str, name: str) -> str:
    if isinstance(value, bool) or value is None:
        raise OperationError(f"{name} must be numeric")
    return render_literal(value, dialect)


@dispatch.register_operation("fillna")
async def compile_fillna(
    state,
    column: str,
    value: Optional[Any] = None,
    method: str = "mean",
    mapping: Optional[Any] = None,
    dtype: Optional[str] = None,
) -> Relation:
    relation = state.relation
    metadata = await state.context.source_metadata()
    resolved = resolve_column(relation, column)
    family = (dtype or _family(metadata, resolved)).lower()
    if family not in {"numeric", "categorical", "datetime"}:
        family = _family(metadata, resolved)
    dialect = relation.dialect
    expr = col_ref(relation, resolved)
    method_key = str(method).lower()
    suffix_map = {
        "mean": "mean_filled", "avg": "mean_filled", "average": "mean_filled",
        "median": "median_filled", "mode": "mode_filled",
        "std": "std_filled", "var": "var_filled", "variance": "var_filled",
        "min": "min_filled", "max": "max_filled",
        "ffill": "ffill_filled", "bfill": "bfill_filled",
        "now": "now_filled",
    }
    if method_key == "map":
        if not mapping:
            raise OperationError("Mapping must be provided for MAP mode")
        suffix = "mapped"
        arms = []
        for old, new in mapping.items():
            arms.append(
                f"WHEN {expr} = {render_literal(old, dialect)} "
                f"THEN {render_literal(new, dialect)}"
            )
        expression = f"COALESCE(CASE {' '.join(arms)} ELSE {expr} END, {expr})"
    elif method_key == "constant":
        if value is None:
            raise OperationError("Value must be provided for CONSTANT mode")
        if family == "numeric":
            suffix = f"constant_filled_{value}"
        else:
            suffix = "constant_filled"
        literal = (
            render_literal(_parse_dt(value), dialect)
            if family == "datetime"
            else render_literal(value, dialect)
        )
        expression = f"COALESCE({expr}, {literal})"
    elif method_key in suffix_map:
        suffix = suffix_map[method_key]
        if method_key == "now":
            replacement = "CURRENT_TIMESTAMP"
        elif method_key in ("ffill", "bfill"):
            order = col_ref(relation, MF_IDX) if MF_IDX in relation.columns else "(SELECT NULL)"
            ignore = " IGNORE NULLS" if dialect == "duckdb" else ""
            if method_key == "ffill":
                replacement = (
                    f"LAST_VALUE({expr}{ignore}) OVER (ORDER BY {order} "
                    f"ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)"
                )
            else:
                replacement = (
                    f"FIRST_VALUE({expr}{ignore}) OVER (ORDER BY {order} "
                    f"ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)"
                )
        elif method_key in ("mean", "avg", "average"):
            if family == "categorical":
                raise OperationError("mean fill is not valid for categorical columns")
            replacement = f"AVG({expr}) OVER ()"
        elif method_key == "median":
            if dialect == "postgres":
                replacement = (
                    f"PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY {expr}) OVER ()"
                )
            elif dialect == "clickhouse":
                replacement = f"median({expr}) OVER ()"
            else:
                replacement = f"MEDIAN({expr}) OVER ()"
        elif method_key == "mode":
            replacement = (
                f"topK(1)({expr})[1] OVER ()"
                if dialect == "clickhouse"
                else f"MODE({expr}) OVER ()"
                if dialect == "duckdb"
                else f"MODE() WITHIN GROUP (ORDER BY {expr}) OVER ()"
            )
        elif method_key in ("std", "var", "variance"):
            if family == "categorical":
                raise OperationError(f"{method_key} fill is not valid for categorical columns")
            if method_key == "std":
                fn = "stddevPop" if dialect == "clickhouse" else "STDDEV_POP"
            else:
                fn = "varPop" if dialect == "clickhouse" else "VAR_POP"
            replacement = f"{fn}({expr}) OVER ()"
        else:  # min/max
            replacement = f"{method_key.upper()}({expr}) OVER ()"
        expression = f"COALESCE({expr}, {replacement})"
    else:
        raise OperationError(f"Unsupported fillna method: {method}")
    target = cleaned_name(resolved, suffix)
    return with_generated_column(relation, expression, target)


@dispatch.register_operation("interpolate")
async def compile_interpolate(
    state,
    column: str,
    method: str = "linear",
    limit: Optional[int] = None,
    limit_direction: str = "forward",
    limit_area: Optional[str] = None,
    order_by: Any = None,
    dtype: Optional[str] = None,
) -> Relation:
    if str(method).lower() != "linear":
        raise OperationError("Only linear interpolation is supported")
    if limit is not None or limit_area is not None or str(limit_direction).lower() != "forward":
        raise OperationError(
            "interpolate limit/limit_area/limit_direction are not supported in sql_builder mode yet"
        )
    relation = state.relation
    metadata = await state.context.source_metadata()
    resolved = resolve_column(relation, column)
    if (dtype or _family(metadata, resolved)).lower() != "numeric":
        raise OperationError("interpolate requires a numeric column")
    dialect = relation.dialect
    order_cols: List[str] = []
    if order_by is not None:
        requested = [order_by] if isinstance(order_by, str) else list(order_by)
        order_cols = [resolve_column(relation, name) for name in requested]
    elif MF_IDX in relation.columns:
        order_cols = [MF_IDX]
    if order_cols:
        order_sql = ", ".join(col_ref(relation, name) for name in order_cols)
    else:
        order_sql = "(SELECT NULL)"
    src_alias = q(dialect, "_src")
    base_alias = q(dialect, "_interp_base")
    out_alias = q(dialect, "_interp")
    base_cols = ", ".join(
        f"{src_alias}.{q(dialect, c)}" for c in relation.columns
    )
    rn_expr = f"ROW_NUMBER() OVER (ORDER BY {order_sql})"
    base_sql = (
        f"SELECT {base_cols}, {rn_expr} AS \"_mf_rn\" "
        f"FROM ({relation.sql}) AS {src_alias}"
    )
    ignore = " IGNORE NULLS" if dialect == "duckdb" else ""
    value_base = col_ref(relation, resolved, "_interp_base")
    rn_base = f"{base_alias}.\"_mf_rn\""
    prev_val = (
        f"LAST_VALUE({value_base}{ignore}) OVER (ORDER BY {rn_base} "
        f"ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)"
    )
    next_val = (
        f"FIRST_VALUE({value_base}{ignore}) OVER (ORDER BY {rn_base} "
        f"ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)"
    )
    prev_rn = (
        f"LAST_VALUE(CASE WHEN {value_base} IS NOT NULL THEN {rn_base} END{ignore}) "
        f"OVER (ORDER BY {rn_base} ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)"
    )
    next_rn = (
        f"FIRST_VALUE(CASE WHEN {value_base} IS NOT NULL THEN {rn_base} END{ignore}) "
        f"OVER (ORDER BY {rn_base} ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)"
    )
    outer_cols = ", ".join(
        f"{out_alias}.{q(dialect, c)}" for c in relation.columns
    )
    target = cleaned_name(resolved, "interpolated")
    inner_cols = ", ".join(
        f"{base_alias}.{q(dialect, c)}" for c in relation.columns
    )
    value_out = col_ref(relation, resolved, "_interp")
    rn_out = f"{out_alias}.\"_mf_rn\""
    interpolated = (
        f"COALESCE({value_out}, {out_alias}.\"_prev_v\" + "
        f"({out_alias}.\"_next_v\" - {out_alias}.\"_prev_v\") * "
        f"({rn_out} - {out_alias}.\"_prev_r\") / "
        f"NULLIF({out_alias}.\"_next_r\" - {out_alias}.\"_prev_r\", 0))"
    )
    sql = (
        f"SELECT {outer_cols}, {interpolated} AS {q(dialect, target)} FROM ("
        f"SELECT {inner_cols}, {rn_base}, {prev_val} AS \"_prev_v\", "
        f"{next_val} AS \"_next_v\", {prev_rn} AS \"_prev_r\", "
        f"{next_rn} AS \"_next_r\" FROM ({base_sql}) AS {base_alias}"
        f") AS {out_alias}"
    )
    return Relation(
        finalize_sql(sql),
        columns=tuple(relation.columns) + (target,),
        dialect=dialect,
    )


@dispatch.register_operation("clip")
async def compile_clip(
    state,
    column: str,
    lower: Optional[Any] = None,
    upper: Optional[Any] = None,
) -> Relation:
    relation = state.relation
    metadata = await state.context.source_metadata()
    resolved = resolve_column(relation, column)
    if lower is None and upper is None:
        raise OperationError("clip requires a lower or upper bound")
    family = _family(metadata, resolved)
    dialect = relation.dialect
    expr = col_ref(relation, resolved)
    lower_sql = (
        render_literal(_parse_dt(lower), dialect) if lower is not None
        and family == "datetime" else render_literal(lower, dialect) if lower is not None
        else None
    )
    upper_sql = (
        render_literal(_parse_dt(upper), dialect) if upper is not None
        and family == "datetime" else render_literal(upper, dialect) if upper is not None
        else None
    )
    conditions = [f"{expr} IS NOT NULL"]
    if lower_sql is not None:
        conditions.append(f"{expr} >= {lower_sql}")
    if upper_sql is not None:
        conditions.append(f"{expr} <= {upper_sql}")
    expression = f"CASE WHEN {' AND '.join(conditions)} THEN {expr} ELSE NULL END"
    target = cleaned_name(resolved, f"range_{lower}_{upper}")
    return with_generated_column(relation, expression, target)


@dispatch.register_operation("drop_outliers")
async def compile_drop_outliers(state, column: str, z_thresh: float = 3.0) -> Relation:
    if isinstance(z_thresh, bool) or not isinstance(z_thresh, (int, float)):
        raise OperationError("z_thresh must be numeric")
    relation = state.relation
    resolved = resolve_column(relation, column)
    dialect = relation.dialect
    expr = col_ref(relation, resolved)
    std_fn = "stddevPop" if dialect == "clickhouse" else "STDDEV_POP"
    expression = (
        f"CASE WHEN {expr} IS NULL THEN NULL "
        f"WHEN ABS(({expr} - AVG({expr}) OVER ()) / "
        f"NULLIF({std_fn}({expr}) OVER (), 0)) > {z_thresh} THEN NULL "
        f"ELSE {expr} END"
    )
    target = cleaned_name(resolved, f"zscore_filtered_{z_thresh}")
    return with_generated_column(relation, expression, target)


@dispatch.register_operation("to_numeric")
async def compile_to_numeric(state, column: str) -> Relation:
    relation = state.relation
    metadata = await state.context.source_metadata()
    resolved = resolve_column(relation, column)
    dialect = relation.dialect
    expr = col_ref(relation, resolved)
    family = _family(metadata, resolved)
    if family == "numeric":
        expression = expr
    elif dialect == "clickhouse":
        expression = (
            f"toFloat64OrNull(nullIf(replaceRegexpAll(toString({expr}), "
            "'[^0-9.+-]', ''), ''))"
        )
    elif dialect == "postgres":
        expression = (
            f"CAST(NULLIF(REGEXP_REPLACE(CAST({expr} AS TEXT), "
            "'[^0-9.+-]', '', 'g'), '') AS DOUBLE PRECISION)"
        )
    else:
        expression = (
            f"TRY_CAST(NULLIF(REGEXP_REPLACE(CAST({expr} AS VARCHAR), "
            "'[^0-9.+-]', '', 'g'), '') AS DOUBLE)"
        )
    return with_generated_column(relation, expression, resolved)
