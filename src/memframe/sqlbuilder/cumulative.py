"""Compile cumulative window operations as read-only projections."""

from __future__ import annotations

from typing import Any, List

from memframe.core.indexing import MF_IDX, assert_user_column
from memframe.exceptions import ConfigurationError, OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.expressions import sanitize_identifier
from memframe.sqlbuilder.query import Relation, with_generated_column
from memframe.sqlbuilder.render import quote_identifier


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


def _order_columns(relation: Relation, order_col: Any) -> List[str]:
    if order_col is None:
        if MF_IDX not in relation.columns:
            raise OperationError(
                "Cumulative operations require an ordering column or internal index"
            )
        return [MF_IDX]
    requested = [order_col] if isinstance(order_col, str) else list(order_col)
    if not requested:
        raise OperationError("order_col must provide at least one column")
    return [_resolve_column(relation, column) for column in requested]


def _window_expression(
    operator: str,
    column_sql: str,
    order_sql: str,
    dialect: str,
) -> str:
    window = (
        f"OVER (ORDER BY {order_sql} "
        f"ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)"
    )
    if operator == "prod":
        return f"EXP(SUM(LN(NULLIF({column_sql}, 0))) {window})"
    if operator == "std":
        fn = "stddevPop" if dialect == "clickhouse" else "STDDEV_POP"
        return f"{fn}({column_sql}) {window}"
    if operator == "var":
        fn = "varPop" if dialect == "clickhouse" else "VAR_POP"
        return f"{fn}({column_sql}) {window}"
    functions = {
        "sum": "SUM",
        "max": "MAX",
        "min": "MIN",
        "mean": "AVG",
        "count": "COUNT",
    }
    return f"{functions[operator]}({column_sql}) {window}"


def _compile_cumulative(
    state: dispatch.CompileState,
    column: Any,
    order_col: Any,
    operator: str,
) -> Relation:
    relation = state.relation
    resolved = _resolve_column(relation, column)
    order_cols = _order_columns(relation, order_col)
    dialect = relation.dialect
    column_sql = f'{quote_identifier("_src", dialect)}.{quote_identifier(resolved, dialect)}'
    order_sql = ", ".join(
        f'{quote_identifier("_src", dialect)}.{quote_identifier(name, dialect)}'
        for name in order_cols
    )
    expression = _window_expression(operator, column_sql, order_sql, dialect)
    target = sanitize_identifier(
        f"cum_{resolved}_{operator}", allow_qualified=False
    )
    return with_generated_column(relation, expression, target)


@dispatch.register_operation("cumsum")
def compile_cumsum(state, column, order_col=None) -> Relation:
    return _compile_cumulative(state, column, order_col, "sum")


@dispatch.register_operation("cumprod")
def compile_cumprod(state, column, order_col=None) -> Relation:
    return _compile_cumulative(state, column, order_col, "prod")


@dispatch.register_operation("cummax")
def compile_cummax(state, column, order_col=None) -> Relation:
    return _compile_cumulative(state, column, order_col, "max")


@dispatch.register_operation("cummin")
def compile_cummin(state, column, order_col=None) -> Relation:
    return _compile_cumulative(state, column, order_col, "min")


@dispatch.register_operation("cummean")
def compile_cummean(state, column, order_col=None) -> Relation:
    return _compile_cumulative(state, column, order_col, "mean")


@dispatch.register_operation("cumcount")
def compile_cumcount(state, column, order_col=None) -> Relation:
    return _compile_cumulative(state, column, order_col, "count")


@dispatch.register_operation("cumstd")
def compile_cumstd(state, column, order_col=None) -> Relation:
    return _compile_cumulative(state, column, order_col, "std")


@dispatch.register_operation("cumvar")
def compile_cumvar(state, column, order_col=None) -> Relation:
    return _compile_cumulative(state, column, order_col, "var")
