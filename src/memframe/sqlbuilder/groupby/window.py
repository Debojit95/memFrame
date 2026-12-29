"""Compile grouped rolling/expanding/EWM window projections."""

from __future__ import annotations

from typing import Any, Dict, List

from memframe.core.indexing import MF_IDX, assert_user_column
from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.groupby.base import (
    col_ref,
    project_many,
    q,
    resolve_column,
    resolve_group_cols,
)
from memframe.sqlbuilder.query import Relation
from memframe.sqlbuilder.window import (
    _agg_expression,
    _ewm_alpha,
    _frame,
)

_ALLOWED = {
    "mean", "sum", "min", "max", "count", "std", "var", "median",
    "mode", "sem", "nunique", "first", "last", "quantile", "rank",
    "skew", "kurt", "kurtosis", "avg",
}


def _parse_window_spec(window: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
    kind = str(window.get("kind"))
    args = list(window.get("args", ()))
    kwargs = dict(window.get("kwargs", {}))
    params: Dict[str, Any] = {}
    if kind == "rolling":
        names = ["window", "order_by", "min_periods", "center", "closed", "win_type"]
    elif kind == "expanding":
        names = ["min_periods", "order_by"]
    elif kind == "ewm":
        names = [
            "order_by", "com", "span", "halflife", "alpha",
            "adjust", "ignore_na", "min_periods",
        ]
    else:
        raise OperationError(f"Unsupported grouped window kind: {kind}")
    for index, value in enumerate(args):
        if index < len(names):
            params[names[index]] = value
    params.update(kwargs)
    return kind, params


def _normalize_window_funcs(funcs: Any, kind: str) -> List[str]:
    if isinstance(funcs, str):
        raw = [funcs]
    elif isinstance(funcs, (list, tuple)):
        raw = list(funcs)
    else:
        raw = [funcs]
    if not raw:
        raise OperationError("At least one window function is required")
    result = []
    seen = set()
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise OperationError("Window function names must be non-empty strings")
        key = item.strip().lower()
        if key == "avg":
            key = "mean"
        if key == "kurtosis":
            key = "kurt"
        if key not in _ALLOWED:
            raise OperationError(f"Unsupported grouped window function: {item!r}")
        if key not in seen:
            result.append(key)
            seen.add(key)
    if kind == "ewm":
        bad = [key for key in result if key not in {"mean", "sum", "std", "var"}]
        if bad:
            raise OperationError(
                f"Unsupported ewm function: {bad[0]!r}; choose mean, sum, std, var"
            )
    return result


def _order_sql(relation: Relation, order_by: Any) -> str:
    if order_by is None:
        names = [MF_IDX] if MF_IDX in relation.columns else []
        if not names:
            return "(SELECT NULL)"
    else:
        requested = [order_by] if isinstance(order_by, str) else list(order_by)
        if not requested:
            raise OperationError("order_by must contain at least one column")
        names = [resolve_column(relation, name) for name in requested]
    return ", ".join(col_ref(relation, name) for name in names)


def _compile_rolling_or_expanding(
    state: dispatch.CompileState,
    kind: str,
    params: Dict[str, Any],
    column: str,
    funcs: List[str],
    operation_kwargs: Dict[str, Any],
) -> Relation:
    relation = state.relation
    groups = resolve_group_cols(relation, state.group_cols)
    resolved = resolve_column(relation, column)
    dialect = relation.dialect
    partition = "PARTITION BY " + ", ".join(
        col_ref(relation, group) for group in groups
    )
    order_sql = _order_sql(relation, params.get("order_by"))
    if kind == "rolling":
        window = params.get("window")
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            if isinstance(window, (str,)) or hasattr(window, "total_seconds"):
                raise OperationError(
                    "time-based grouped windows are not supported in sql_builder mode yet"
                )
            raise OperationError("window must be a positive integer")
        min_periods = params.get("min_periods")
        if min_periods is None:
            min_periods = window
        if (
            isinstance(min_periods, bool)
            or not isinstance(min_periods, int)
            or min_periods < 0
        ):
            raise OperationError("min_periods must be a non-negative integer")
        if min_periods > window:
            raise OperationError("min_periods must be <= window")
        frame_sql = _frame(
            window,
            bool(params.get("center", False)),
            params.get("closed"),
        )
    else:
        min_periods = params.get("min_periods", 1)
        if (
            isinstance(min_periods, bool)
            or not isinstance(min_periods, int)
            or min_periods < 0
        ):
            raise OperationError("min_periods must be a non-negative integer")
        frame_sql = "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW"
    col_sql = col_ref(relation, resolved)
    count_sql = f"COUNT({col_sql}) OVER ({partition} ORDER BY {order_sql} {frame_sql})"
    targets = []
    for func in funcs:
        if func in ("skew", "kurt") and dialect != "duckdb":
            raise OperationError(f"grouped {func} requires DuckDB")
        if func == "quantile":
            q_value = operation_kwargs.get("q", 0.5)
            expr = _agg_expression(
                func,
                col_sql,
                count_sql,
                order_sql,
                frame_sql,
                dialect,
                float(q_value),
                min_periods,
                partition_sql=partition,
            )
            suffix = f"q{q_value}"
        elif func == "rank":
            expr = f"RANK() OVER ({partition} ORDER BY {order_sql})"
            suffix = "rank"
        else:
            expr = _agg_expression(
                func,
                col_sql,
                count_sql,
                order_sql,
                frame_sql,
                dialect,
                0.5,
                min_periods,
                partition_sql=partition,
            )
            suffix = func
        if kind == "rolling":
            name = (
                f"{resolved}_rolling_{suffix}_w{window}"
                f"_by_{'_'.join(groups)}"
            )
        else:
            name = (
                f"{resolved}_expanding_{suffix}_by_{'_'.join(groups)}"
            )
        targets.append((name, expr))
    return project_many(relation, targets)


def _compile_grouped_ewm(
    state: dispatch.CompileState,
    params: Dict[str, Any],
    column: str,
    funcs: List[str],
) -> Relation:
    relation = state.relation
    groups = resolve_group_cols(relation, state.group_cols)
    resolved = resolve_column(relation, column)
    dialect = relation.dialect
    alpha = _ewm_alpha(
        params.get("com"),
        params.get("span"),
        params.get("halflife"),
        params.get("alpha"),
    )
    decay = 1.0 - alpha
    min_periods = params.get("min_periods", 0)
    if isinstance(min_periods, bool) or not isinstance(min_periods, int) or min_periods < 0:
        raise OperationError("min_periods must be a non-negative integer")
    partition_inner = ", ".join(
        col_ref(relation, group, "_src") for group in groups
    )
    alias = q(dialect, "_src")
    group_alias = q(dialect, "_ewm_src")
    inner_columns = [
        f"{alias}.{q(dialect, col)}" for col in relation.columns
    ]
    inner_order = ", ".join(
        col_ref(relation, name, "_src")
        for name in (
            ([params.get("order_by")] if isinstance(params.get("order_by"), str)
             else (list(params.get("order_by")) if params.get("order_by") else
                   ([MF_IDX] if MF_IDX in relation.columns else [])))
        )
    )
    if not inner_order:
        inner_order = "(SELECT NULL)"
    rn_expr = (
        f'ROW_NUMBER() OVER (PARTITION BY {partition_inner} '
        f'ORDER BY {inner_order})'
    )
    inner_sql = (
        f"SELECT {', '.join(inner_columns)}, "
        f'{rn_expr} AS "_mf_rn" FROM ({relation.sql}) AS {alias}'
    )
    part_cols = ", ".join(
        f"{group_alias}.{q(dialect, group)}" for group in groups
    )
    value = f"{group_alias}.{q(dialect, resolved)}"
    rn = f'{group_alias}."_mf_rn"'
    decay_sql = "{:.12g}".format(decay)
    over = (
        f"OVER (PARTITION BY {part_cols} ORDER BY {rn} "
        f"ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)"
    )
    weight = f"POWER({decay_sql}, -{rn})"
    denominator = (
        f"SUM(CASE WHEN {value} IS NOT NULL THEN {weight} ELSE 0 END) "
        f"{over} * POWER({decay_sql}, {rn})"
    )
    numerator = (
        f"SUM({value} * {weight}) {over} * POWER({decay_sql}, {rn})"
    )
    mean_expr = f"({numerator}) / NULLIF({denominator}, 0)"
    count_valid = f"COUNT({value}) {over}"
    select_items = [
        f"{group_alias}.{q(dialect, col)}" for col in relation.columns
    ]
    output = [str(col) for col in relation.columns]
    for func in funcs:
        if func == "mean":
            expr = mean_expr
        elif func == "sum":
            expr = numerator
        elif func == "var":
            squared = (
                f"SUM(CASE WHEN {value} IS NOT NULL THEN "
                f"POWER({value} - ({mean_expr}), 2) * {weight} ELSE 0 END) "
                f"{over} / NULLIF({denominator}, 0)"
            )
            expr = f"GREATEST({squared}, 0)"
        else:
            squared = (
                f"SUM(CASE WHEN {value} IS NOT NULL THEN "
                f"POWER({value} - ({mean_expr}), 2) * {weight} ELSE 0 END) "
                f"{over} / NULLIF({denominator}, 0)"
            )
            expr = f"SQRT(GREATEST({squared}, 0))"
        if min_periods >= 1:
            expr = (
                f"CASE WHEN {count_valid} >= {min_periods} "
                f"THEN {expr} ELSE NULL END"
            )
        target = f"{resolved}_ewm_{func}_by_{'_'.join(groups)}"
        assert_user_column(target)
        select_items.append(f"{expr} AS {q(dialect, target)}")
        output.append(target)
    sql = (
        f"SELECT {', '.join(select_items)} FROM ({inner_sql}) AS {group_alias}"
    )
    return Relation(sql=sql, columns=tuple(output), dialect=dialect)


async def compile_grouped_window_agg(
    state: dispatch.CompileState,
    operation: str,
    column: Any,
    **kwargs: Any,
) -> Relation:
    """Compile one grouped window terminal call."""
    if not isinstance(column, str):
        raise OperationError(f"{operation} expects a column name")
    if state.window is None:
        raise OperationError("grouped window state is missing")
    kind, params = _parse_window_spec(state.window)
    if operation == "agg":
        funcs_arg = kwargs.pop("funcs", None)
        if funcs_arg is None:
            funcs_arg = kwargs.pop("new_table", None)
        if funcs_arg is None:
            raise OperationError("agg requires a list of window functions")
        funcs = _normalize_window_funcs(funcs_arg, kind)
    else:
        funcs = _normalize_window_funcs(operation, kind)
    if kind == "ewm":
        return _compile_grouped_ewm(state, params, column, funcs)
    return _compile_rolling_or_expanding(
        state, kind, params, column, funcs, kwargs
    )


def _register_missing_window_op(op: str):
    async def compiler(state, column: str, *args: Any, **kwargs: Any) -> Relation:
        if op == "quantile" and args:
            kwargs.setdefault("q", args[0])
        if op == "rank" and args:
            kwargs.setdefault("method", args[0])
        if not state.window:
            raise OperationError(f"{op} requires a grouped window builder")
        return await compile_grouped_window_agg(state, op, column, **kwargs)

    compiler.__name__ = f"compile_groupby_window_{op}"
    return compiler


for _op in ("quantile", "rank", "skew", "kurt", "first", "last"):
    dispatch.register_operation(_op, namespace="groupby")(
        _register_missing_window_op(_op)
    )
