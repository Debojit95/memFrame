"""Compile binning transforms to standalone SQL projections."""

from __future__ import annotations

from typing import Any

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.cleaning.base import col_ref, q, resolve_column
from memframe.sqlbuilder.expressions import sanitize_identifier
from memframe.sqlbuilder.query import Relation, with_generated_column


def _target(column: str) -> str:
    return sanitize_identifier(
        f"transformed_{column}_binned", allow_qualified=False
    )


def _cast(expr: str, dialect: str) -> str:
    if dialect == "clickhouse":
        return f"toFloat64({expr})"
    if dialect == "postgres":
        return f"CAST({expr} AS DOUBLE PRECISION)"
    return f"CAST({expr} AS DOUBLE)"


def _quantile(dialect: str, expr: str, fraction: float) -> str:
    p = str(float(fraction))
    if dialect == "postgres":
        return f"PERCENTILE_CONT({p}) WITHIN GROUP (ORDER BY {expr})"
    if dialect == "clickhouse":
        return f"quantile({p})({expr})"
    return f"QUANTILE_CONT({expr}, {p})"


def _bin_label(dialect: str, number_expr: str) -> str:
    if dialect == "clickhouse":
        return f"concat('bin_', toString(toInt64({number_expr})))"
    return f"concat('bin_', CAST(CAST({number_expr} AS BIGINT) AS VARCHAR))"


def _validate(bins: Any, strategy: Any) -> tuple[int, str]:
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 2:
        raise OperationError("bins must be an integer >= 2")
    resolved_strategy = str(strategy).lower()
    if resolved_strategy not in ("uniform", "quantile"):
        raise OperationError(f"Unknown binning strategy: {strategy}")
    return bins, resolved_strategy


def _compile_bin(
    state: dispatch.CompileState,
    column: str,
    bins: int,
    strategy: str,
) -> Relation:
    bins, resolved_strategy = _validate(bins, strategy)
    relation = state.relation
    resolved = resolve_column(relation, column)
    dialect = relation.dialect
    raw = col_ref(relation, resolved)

    if resolved_strategy == "uniform":
        value = _cast(raw, dialect)
        min_value = f"MIN({value}) OVER ()"
        max_value = f"MAX({value}) OVER ()"
        width = f"(({max_value} - {min_value}) / {bins})"
        number = (
            f"LEAST({bins}, FLOOR(({value} - {min_value}) / "
            f"NULLIF({width}, 0)) + 1)"
        )
        expression = (
            f"CASE WHEN {raw} IS NULL THEN 'missing' "
            f"ELSE {_bin_label(dialect, number)} END"
        )
    else:
        stats_alias = q(dialect, "_stats")
        stats_ref = f"{stats_alias}.{q(dialect, resolved)}"
        stats_source = f"({relation.sql}) AS {stats_alias}"
        boundaries = [
            f"(SELECT {_quantile(dialect, stats_ref, i / bins)} "
            f"FROM {stats_source})"
            for i in range(bins + 1)
        ]
        arms = []
        for i in range(bins):
            lower = boundaries[i]
            upper = boundaries[i + 1]
            operator = "<=" if i == bins - 1 else "<"
            arms.append(
                f"WHEN {raw} >= {lower} AND {raw} {operator} {upper} "
                f"THEN 'bin_{i + 1}'"
            )
        expression = (
            f"CASE WHEN {raw} IS NULL THEN 'missing' "
            + " ".join(arms)
            + " ELSE 'missing' END"
        )

    return with_generated_column(relation, expression, _target(resolved))


@dispatch.register_operation("bin")
async def compile_bin(
    state,
    column: str,
    bins: int = 5,
    strategy: str = "uniform",
) -> Relation:
    return _compile_bin(state, column, bins, strategy)


@dispatch.register_operation("cut")
async def compile_cut(
    state,
    column: str,
    bins: int = 5,
    strategy: str = "uniform",
) -> Relation:
    return _compile_bin(state, column, bins, strategy)


@dispatch.register_operation("qcut")
async def compile_qcut(
    state,
    column: str,
    bins: int = 5,
) -> Relation:
    return _compile_bin(state, column, bins, "quantile")
