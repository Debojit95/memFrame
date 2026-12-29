"""Compile rolling, expanding, and EWM window operations to SQL projections."""

from __future__ import annotations

import math
from datetime import timedelta
from typing import Any, List, Optional, Tuple

from memframe.core.indexing import MF_IDX, assert_user_column
from memframe.exceptions import ConfigurationError, OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.expressions import sanitize_identifier
from memframe.sqlbuilder.query import Relation, select_expressions
from memframe.sqlbuilder.render import quote_identifier

_RANK_FUNCS = {"first", "last", "first_value", "last_value"}
_ROLLING_FUNCS = {
    "sum", "mean", "avg", "min", "max", "count", "std", "var",
    "quantile", "median", "sem", "rank", "skew", "kurt", "kurtosis",
    "nunique", "first", "last", "first_value", "last_value",
}
_CLOSED = ("right", "left", "both", "neither")


def _q(dialect: str, name: str) -> str:
    return quote_identifier(name, dialect)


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
    lowered = safe.lower()
    for column in relation.columns:
        if sanitize_identifier(column, allow_qualified=False).lower() == lowered:
            return str(column)
    raise OperationError(f"Column '{name}' not found in relation")


def _order_columns(relation: Relation, order_by: Any) -> List[str]:
    if order_by is None:
        return [MF_IDX] if MF_IDX in relation.columns else []
    requested = [order_by] if isinstance(order_by, str) else list(order_by)
    if not requested:
        raise OperationError("order_by must contain at least one column")
    return [_resolve_column(relation, column) for column in requested]


def _order_sql(relation: Relation, order_cols: List[str], alias: str) -> str:
    if not order_cols:
        return "(SELECT NULL)"
    return ", ".join(
        f"{_q(relation.dialect, alias)}.{_q(relation.dialect, col)}"
        for col in order_cols
    )


def _normalize_funcs(func: Any) -> List[str]:
    raw = [func] if isinstance(func, str) else list(func)
    if not raw:
        raise OperationError("At least one window function is required")
    result: List[str] = []
    seen = set()
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise OperationError("Window function names must be non-empty strings")
        key = item.strip().lower()
        if key == "nunqiue":
            key = "nunique"
        if key == "avg":
            key = "mean"
        if key == "kurtosis":
            key = "kurt"
        if key not in _ROLLING_FUNCS:
            raise OperationError(f"Unsupported window function: {item!r}")
        if key not in seen:
            result.append(key)
            seen.add(key)
    return result


def _parse_int_window(window: Any) -> int:
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        if isinstance(window, (str, timedelta)):
            raise OperationError(
                "time-based windows are not supported in sql_builder mode yet"
            )
        raise OperationError("window must be a positive integer")
    return window


def _frame(window: int, center: bool = False, closed: Optional[str] = None) -> str:
    key = "right" if closed is None else closed
    if key not in _CLOSED:
        raise OperationError(
            f"closed must be one of {_CLOSED} or None"
        )
    lo, hi = {
        "right": (-(window - 1), 0),
        "left": (-window, -1),
        "both": (-window, 0),
        "neither": (-(window - 1), -1),
    }[key]
    if lo > hi:
        raise OperationError("closed='neither' requires window >= 2")
    if center:
        shift = (window - 1) // 2
        lo += shift
        hi += shift

    def bound(offset: int) -> str:
        if offset == 0:
            return "CURRENT ROW"
        return f"{-offset} PRECEDING" if offset < 0 else f"{offset} FOLLOWING"

    return f"ROWS BETWEEN {bound(lo)} AND {bound(hi)}"


def _agg_expression(
    func: str,
    col_sql: str,
    count_sql: str,
    order_sql: str,
    frame_sql: str,
    dialect: str,
    q: float,
    min_periods: int,
    partition_sql: Optional[str] = None,
) -> str:
    prefix = f"{partition_sql} " if partition_sql else ""
    over = f"OVER ({prefix}ORDER BY {order_sql} {frame_sql})"
    if func == "count":
        value = f"COUNT({col_sql}) {over}"
    elif func == "sum":
        value = f"SUM({col_sql}) {over}"
    elif func == "mean":
        value = f"AVG({col_sql}) {over}"
    elif func == "min":
        value = f"MIN({col_sql}) {over}"
    elif func == "max":
        value = f"MAX({col_sql}) {over}"
    elif func == "std":
        fn = "stddevSamp" if dialect == "clickhouse" else "STDDEV_SAMP"
        value = f"{fn}({col_sql}) {over}"
    elif func == "var":
        fn = "varSamp" if dialect == "clickhouse" else "VAR_SAMP"
        value = f"{fn}({col_sql}) {over}"
    elif func == "sem":
        std_fn = "stddevSamp" if dialect == "clickhouse" else "STDDEV_SAMP"
        value = (
            f"{std_fn}({col_sql}) {over} / "
            f"NULLIF(SQRT(COUNT({col_sql}) {over}), 0)"
        )
    elif func == "median":
        if dialect == "postgres":
            value = f"PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY {col_sql}) {over}"
        elif dialect == "clickhouse":
            value = f"quantile(0.5)({col_sql}) {over}"
        else:
            value = f"MEDIAN({col_sql}) {over}"
    elif func == "quantile":
        if dialect == "postgres":
            value = (
                f"PERCENTILE_CONT({q}) WITHIN GROUP "
                f"(ORDER BY {col_sql}) {over}"
            )
        elif dialect == "clickhouse":
            value = f"quantile({q})({col_sql}) {over}"
        else:
            value = f"QUANTILE_CONT({col_sql}, {q}) {over}"
    elif func == "nunique":
        value = f"COUNT(DISTINCT {col_sql}) {over}"
    elif func == "first":
        value = f"FIRST_VALUE({col_sql}) {over}"
    elif func == "last":
        value = f"LAST_VALUE({col_sql}) {over}"
    elif func == "rank":
        value = f"RANK() OVER (ORDER BY {order_sql})"
    elif func == "skew":
        if dialect == "duckdb":
            value = f"SKEWNESS({col_sql}) {over}"
        else:
            raise OperationError("rolling skew requires DuckDB")
    elif func == "kurt":
        if dialect == "duckdb":
            value = f"KURTOSIS({col_sql}) {over}"
        else:
            raise OperationError("rolling kurt requires DuckDB")
    else:
        raise OperationError(f"Unsupported window function: {func}")
    if min_periods >= 1:
        return (
            f"CASE WHEN {count_sql} >= {min_periods} "
            f"THEN {value} ELSE NULL END"
        )
    if func == "sum":
        return f"COALESCE({value}, 0)"
    return value


def _project_many(
    relation: Relation,
    targets: List[Tuple[str, str]],
) -> Relation:
    dialect = relation.dialect
    alias = _q(dialect, "_src")
    items = [f"{alias}.{_q(dialect, col)}" for col in relation.columns]
    output = [str(col) for col in relation.columns]
    for name, expression in targets:
        assert_user_column(name)
        items.append(f"{expression} AS {_q(dialect, name)}")
        output.append(name)
    return select_expressions(relation, items, columns=output)


def _rolling_relation(
    state: dispatch.CompileState,
    column: str,
    window: int,
    funcs: List[str],
    order_by: Any,
    q: float = 0.5,
    min_periods: Optional[int] = None,
    center: bool = False,
    closed: Optional[str] = None,
) -> Relation:
    relation = state.relation
    resolved = _resolve_column(relation, column)
    order_cols = _order_columns(relation, order_by)
    frame_sql = _frame(window, center, closed)
    if min_periods is None:
        min_periods = window
    if isinstance(min_periods, bool) or not isinstance(min_periods, int) or min_periods < 0:
        raise OperationError("min_periods must be a non-negative integer")
    if min_periods > window:
        raise OperationError("min_periods must be <= window")
    dialect = relation.dialect
    col_sql = f"{_q(dialect, '_src')}.{_q(dialect, resolved)}"
    order_sql = _order_sql(relation, order_cols, "_src")
    count_sql = f"COUNT({col_sql}) OVER (ORDER BY {order_sql} {frame_sql})"
    targets = []
    for func in funcs:
        expr = _agg_expression(
            func, col_sql, count_sql, order_sql, frame_sql,
            dialect, q, min_periods,
        )
        targets.append((f"{resolved}_rolling_{func}_w{window}", expr))
    return _project_many(relation, targets)


def _expanding_relation(
    state: dispatch.CompileState,
    column: str,
    funcs: List[str],
    order_by: Any,
    q: float = 0.5,
    min_periods: int = 1,
) -> Relation:
    relation = state.relation
    resolved = _resolve_column(relation, column)
    order_cols = _order_columns(relation, order_by)
    if isinstance(min_periods, bool) or not isinstance(min_periods, int) or min_periods < 0:
        raise OperationError("min_periods must be a non-negative integer")
    frame_sql = "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW"
    dialect = relation.dialect
    col_sql = f"{_q(dialect, '_src')}.{_q(dialect, resolved)}"
    order_sql = _order_sql(relation, order_cols, "_src")
    count_sql = f"COUNT({col_sql}) OVER (ORDER BY {order_sql} {frame_sql})"
    targets = []
    for func in funcs:
        expr = _agg_expression(
            func, col_sql, count_sql, order_sql, frame_sql,
            dialect, q, min_periods,
        )
        targets.append((f"{resolved}_expanding_{func}", expr))
    return _project_many(relation, targets)


def _ewm_alpha(
    com: Optional[float], span: Optional[float],
    halflife: Optional[float], alpha: Optional[float],
) -> float:
    if alpha is not None:
        value = float(alpha)
    elif com is not None:
        value = 1.0 / (1.0 + float(com))
    elif span is not None:
        value = 2.0 / (float(span) + 1.0)
    elif halflife is not None:
        value = 1.0 - math.pow(2.0, -1.0 / float(halflife))
    else:
        raise OperationError("Provide one of com, span, halflife, or alpha")
    if not (0.0 < value <= 1.0):
        raise OperationError("EWM alpha must be in (0, 1]")
    return value


def _ewm_relation(
    state: dispatch.CompileState,
    column: str,
    funcs: List[str],
    order_by: Any,
    com=None,
    span=None,
    halflife=None,
    alpha=None,
    adjust: bool = True,
    ignore_na: bool = False,
    min_periods: int = 0,
) -> Relation:
    relation = state.relation
    resolved = _resolve_column(relation, column)
    order_cols = _order_columns(relation, order_by)
    if isinstance(min_periods, bool) or not isinstance(min_periods, int) or min_periods < 0:
        raise OperationError("min_periods must be a non-negative integer")
    for func in funcs:
        if func not in {"mean", "sum", "std", "var"}:
            raise OperationError(
                f"Unsupported ewm function '{func}'; choose mean, sum, std, var"
            )
    alpha_value = _ewm_alpha(com, span, halflife, alpha)
    decay = 1.0 - alpha_value
    dialect = relation.dialect
    source_alias = _q(dialect, "_src")
    ewm_alias = _q(dialect, "_ewm_src")
    order_sql_src = _order_sql(relation, order_cols, "_src")
    # Inner subquery exposes row number for exponential weighting.
    inner_columns = [f"{source_alias}.{_q(dialect, c)}" for c in relation.columns]
    inner_columns.append(
        f'ROW_NUMBER() OVER (ORDER BY {order_sql_src}) AS "_mf_rn"'
    )
    inner_sql = (
        f"SELECT {', '.join(inner_columns)} FROM ({relation.sql}) AS {source_alias}"
    )
    value_col = f"{ewm_alias}.{_q(dialect, resolved)}"
    rn = f'{ewm_alias}."_mf_rn"'
    decay_sql = "{:.12g}".format(decay)
    weight_sql = f"POWER({decay_sql}, -{rn})"
    valid_weight = (
        f"CASE WHEN {value_col} IS NOT NULL THEN {weight_sql} ELSE 0 END"
    )
    denominator = (
        f"SUM({valid_weight}) OVER (ORDER BY {rn} "
        f"ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) * "
        f"POWER({decay_sql}, {rn})"
    )
    numerator = (
        f"SUM({value_col} * {weight_sql}) OVER (ORDER BY {rn} "
        f"ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) * "
        f"POWER({decay_sql}, {rn})"
    )
    count_valid = (
        f"COUNT({value_col}) OVER (ORDER BY {rn} "
        f"ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)"
    )
    mean_expr = f"({numerator}) / NULLIF({denominator}, 0)"
    select_items = [f"{ewm_alias}.{_q(dialect, c)}" for c in relation.columns]
    output = [str(c) for c in relation.columns]
    for func in funcs:
        if func == "mean":
            expr = mean_expr
        elif func == "sum":
            expr = numerator
        else:
            squared = (
                f"SUM(CASE WHEN {value_col} IS NOT NULL THEN "
                f"POWER({value_col} - ({mean_expr}), 2) * {weight_sql} ELSE 0 END) "
                f"OVER (ORDER BY {rn} ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)"
            )
            var_expr = f"({squared}) / NULLIF({denominator}, 0)"
            expr = f"SQRT(GREATEST({var_expr}, 0))" if func == "std" else var_expr
        if min_periods >= 1:
            expr = (
                f"CASE WHEN {count_valid} >= {min_periods} THEN {expr} ELSE NULL END"
            )
        target = f"{resolved}_ewm_{func}"
        assert_user_column(target)
        select_items.append(f"{expr} AS {_q(dialect, target)}")
        output.append(target)
    sql = f"SELECT {', '.join(select_items)} FROM ({inner_sql}) AS {ewm_alias}"
    return Relation(sql=sql, columns=tuple(output), dialect=dialect)


@dispatch.register_operation("rolling")
async def compile_rolling(
    state,
    column: str,
    window: Any,
    func: Any = None,
    order_by: Any = None,
    q: float = 0.5,
    min_periods: Optional[int] = None,
    center: bool = False,
    closed: Optional[str] = None,
    win_type: Optional[str] = None,
    func_kwargs: Optional[dict] = None,
) -> Relation:
    if func is None:
        raise OperationError("rolling requires a function in sql_builder mode")
    if win_type:
        raise OperationError("win_type is not supported in sql_builder mode")
    count = _parse_int_window(window)
    funcs = _normalize_funcs(func)
    return _rolling_relation(
        state, column, count, funcs, order_by, q=q,
        min_periods=min_periods, center=center, closed=closed,
    )


@dispatch.register_operation("expanding")
async def compile_expanding(
    state,
    column: str,
    func: Any = None,
    order_by: Any = None,
    q: float = 0.5,
    min_periods: int = 1,
    func_kwargs: Optional[dict] = None,
) -> Relation:
    if func is None:
        raise OperationError("expanding requires a function in sql_builder mode")
    return _expanding_relation(
        state, column, _normalize_funcs(func), order_by,
        q=q, min_periods=min_periods,
    )


@dispatch.register_operation("ewm")
async def compile_ewm(
    state,
    column: str,
    com: Optional[float] = None,
    span: Optional[float] = None,
    halflife: Optional[float] = None,
    alpha: Optional[float] = None,
    adjust: bool = True,
    ignore_na: bool = False,
    min_periods: int = 0,
    func: Any = "mean",
    order_by: Any = None,
) -> Relation:
    return _ewm_relation(
        state, column, _normalize_funcs(func), order_by,
        com=com, span=span, halflife=halflife, alpha=alpha,
        adjust=adjust, ignore_na=ignore_na, min_periods=min_periods,
    )
