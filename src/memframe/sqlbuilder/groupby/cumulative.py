"""Compile grouped cumulative window projections."""

from __future__ import annotations

from typing import Any, List

from memframe.core.indexing import MF_IDX
from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.groupby.base import (
    col_ref,
    project_many,
    resolve_column,
    resolve_group_cols,
)


def _order_sql(relation, order_col: Any) -> tuple[str, List[str]]:
    if order_col is None:
        names = [MF_IDX] if MF_IDX in relation.columns else []
        if not names:
            return "(SELECT NULL)", []
        return ", ".join(col_ref(relation, name) for name in names), []
    requested = [order_col] if isinstance(order_col, str) else list(order_col)
    if not requested:
        raise OperationError("order_col must provide at least one column")
    names = [resolve_column(relation, name) for name in requested]
    return ", ".join(col_ref(relation, name) for name in names), names


def _window_expr(operator: str, col_sql: str, partition: str, order_sql: str, dialect: str) -> str:
    over = (
        f"OVER (PARTITION BY {partition} ORDER BY {order_sql} "
        f"ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)"
    )
    if operator == "prod":
        return f"EXP(SUM(LN(NULLIF({col_sql}, 0))) {over})"
    if operator == "std":
        fn = "stddevPop" if dialect == "clickhouse" else "STDDEV_POP"
        return f"{fn}({col_sql}) {over}"
    if operator == "var":
        fn = "varPop" if dialect == "clickhouse" else "VAR_POP"
        return f"{fn}({col_sql}) {over}"
    functions = {
        "sum": "SUM", "max": "MAX", "min": "MIN",
        "mean": "AVG", "count": "COUNT",
    }
    return f"{functions[operator]}({col_sql}) {over}"


def _compile_group_cumulative(
    state: dispatch.CompileState,
    column: str,
    order_col: Any,
    operator: str,
    map_feature: bool = False,
) -> Any:
    relation = state.relation
    groups = resolve_group_cols(relation, state.group_cols)
    resolved = resolve_column(relation, column)
    dialect = relation.dialect
    partition = ", ".join(col_ref(relation, group) for group in groups)
    order_sql, order_names = _order_sql(relation, order_col)
    expression = _window_expr(
        operator, col_ref(relation, resolved), partition, order_sql, dialect
    )
    target = f"cum_{resolved}_{operator}_by_{'_'.join(groups)}"
    if order_names:
        target += f"_order_by_{'_'.join(order_names)}"
    return project_many(relation, [(target, expression)])


def _register_cumulative(op: str):
    async def compiler(
        state,
        column: str,
        order_col: Any = None,
        map_feature: bool = False,
    ) -> Any:
        return _compile_group_cumulative(
            state, column, order_col, op, map_feature=map_feature
        )

    compiler.__name__ = f"compile_groupby_cum_{op}"
    return compiler


for _op in (
    "sum", "prod", "max", "min", "mean", "count", "std", "var",
):
    dispatch.register_operation(
        f"cum{_op}", namespace="groupby"
    )(_register_cumulative(_op))
