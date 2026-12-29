"""Compile grouped fill-na operations as row-aligned projections."""

from __future__ import annotations

from typing import Any, Optional

from memframe.core.indexing import MF_IDX
from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.groupby.base import (
    col_ref,
    project_many,
    resolve_column,
    resolve_group_cols,
)
from memframe.sqlbuilder.render import render_literal


@dispatch.register_operation("fillna", namespace="groupby")
async def compile_groupby_fillna(
    state,
    column: str,
    value: Optional[Any] = None,
    method: str = "mean",
    dtype: Optional[str] = None,
) -> Any:
    relation = state.relation
    groups = resolve_group_cols(relation, state.group_cols)
    resolved = resolve_column(relation, column)
    dialect = relation.dialect
    expr = col_ref(relation, resolved)
    partition = ", ".join(col_ref(relation, group) for group in groups)
    method_key = str(method).strip().lower()
    suffix_map = {
        "mean": "mean_filled", "avg": "mean_filled", "average": "mean_filled",
        "median": "median_filled", "mode": "mode_filled",
        "std": "std_filled", "var": "var_filled", "variance": "var_filled",
        "min": "min_filled", "max": "max_filled",
        "ffill": "ffill_filled", "bfill": "bfill_filled",
        "now": "now_filled",
    }
    if method_key == "constant":
        if value is None:
            raise OperationError("Value must be provided for constant fill")
        suffix = f"constant_filled_{value}"
        replacement = render_literal(value, dialect)
    elif method_key in suffix_map:
        suffix = suffix_map[method_key]
        if method_key in ("mean", "avg", "average"):
            fn = "avg" if dialect == "clickhouse" else "AVG"
            replacement = f"{fn}({expr}) OVER (PARTITION BY {partition})"
        elif method_key == "median":
            if dialect == "postgres":
                fn = (
                    f"PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY {expr})"
                )
                replacement = f"{fn} OVER (PARTITION BY {partition})"
            elif dialect == "clickhouse":
                replacement = (
                    f"median({expr}) OVER (PARTITION BY {partition})"
                )
            else:
                replacement = f"MEDIAN({expr}) OVER (PARTITION BY {partition})"
        elif method_key == "mode":
            if dialect == "clickhouse":
                replacement = f"topK(1)({expr})[1] OVER (PARTITION BY {partition})"
            elif dialect == "postgres":
                replacement = f"MODE() WITHIN GROUP (ORDER BY {expr}) OVER (PARTITION BY {partition})"
            else:
                replacement = f"MODE({expr}) OVER (PARTITION BY {partition})"
        elif method_key in ("std", "var", "variance"):
            if method_key == "std":
                fn = "stddevPop" if dialect == "clickhouse" else "STDDEV_POP"
            else:
                fn = "varPop" if dialect == "clickhouse" else "VAR_POP"
            replacement = f"{fn}({expr}) OVER (PARTITION BY {partition})"
        elif method_key in ("min", "max"):
            replacement = (
                f"{method_key.upper()}({expr}) OVER (PARTITION BY {partition})"
            )
        elif method_key == "now":
            replacement = "CURRENT_TIMESTAMP"
        else:
            order = MF_IDX if MF_IDX in relation.columns else None
            if order is None:
                raise OperationError("fillna ffill/bfill requires an ordering index")
            order_sql = col_ref(relation, order)
            if method_key == "ffill":
                ignore = " IGNORE NULLS" if dialect == "duckdb" else ""
                replacement = (
                    f"LAST_VALUE({expr}{ignore}) OVER (PARTITION BY {partition} "
                    f"ORDER BY {order_sql} ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)"
                )
            else:
                ignore = " IGNORE NULLS" if dialect == "duckdb" else ""
                replacement = (
                    f"FIRST_VALUE({expr}{ignore}) OVER (PARTITION BY {partition} "
                    f"ORDER BY {order_sql} ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)"
                )
    else:
        raise OperationError(f"Unsupported mode: {method}")
    expression = f"COALESCE({expr}, {replacement})"
    target = f"cleaned_{resolved}_{suffix}"
    return project_many(relation, [(target, expression)])
