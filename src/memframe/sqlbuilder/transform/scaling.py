"""Compile numeric scaling and power transformations to SQL projections."""

from __future__ import annotations

from typing import Any, Tuple

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.cleaning.base import (
    col_ref,
    project_many,
    q,
    resolve_column,
)
from memframe.sqlbuilder.expressions import sanitize_identifier
from memframe.sqlbuilder.query import Relation
from memframe.sqlbuilder.render import render_literal


def _target(column: str, suffix: str) -> str:
    # Match transform naming: transformed_<column>_<suffix>.
    return sanitize_identifier(
        f"transformed_{column}_{suffix}", allow_qualified=False
    )


def _cast(expr: str, dialect: str) -> str:
    if dialect == "clickhouse":
        return f"toFloat64({expr})"
    if dialect == "postgres":
        return f"CAST({expr} AS DOUBLE PRECISION)"
    return f"CAST({expr} AS DOUBLE)"


def _quantile(dialect: str, expr: str, quantile: float) -> str:
    if dialect == "postgres":
        return f"PERCENTILE_CONT({quantile}) WITHIN GROUP (ORDER BY {expr})"
    if dialect == "clickhouse":
        return f"quantile({quantile})({expr})"
    return f"QUANTILE_CONT({expr}, {quantile})"


def _stats_relation_sql(relation: Relation, alias: str) -> str:
    return f"({relation.sql}) AS {q(relation.dialect, alias)}"


def _compile_scaling(
    state: dispatch.CompileState,
    column: str,
    kind: str,
    **kwargs: Any,
) -> Relation:
    relation = state.relation
    resolved = resolve_column(relation, column)
    dialect = relation.dialect
    raw = col_ref(relation, resolved)
    value = _cast(raw, dialect)
    if kind == "scale":
        std_fn = "stddevPop" if dialect == "clickhouse" else "STDDEV_POP"
        expression = (
            f"CASE WHEN {raw} IS NULL THEN NULL ELSE "
            f"({value} - AVG({value}) OVER ()) / "
            f"NULLIF({std_fn}({value}) OVER (), 0) END"
        )
        suffix = "standardized"
    elif kind == "minmax":
        expression = (
            f"CASE WHEN {raw} IS NULL THEN NULL ELSE "
            f"({value} - MIN({value}) OVER ()) / "
            f"NULLIF(MAX({value}) OVER () - MIN({value}) OVER (), 0) END"
        )
        suffix = "minmax"
    elif kind == "robust":
        low_pct, high_pct = kwargs.get("quantile_range", (25, 75))
        low = float(low_pct) / 100.0
        high = float(high_pct) / 100.0
        sub_median = _stats_relation_sql(relation, "_stats_med")
        sub_low = _stats_relation_sql(relation, "_stats_low")
        sub_high = _stats_relation_sql(relation, "_stats_high")
        med = _quantile(
            dialect, f"{q(dialect, '_stats_med')}.{q(dialect, resolved)}", 0.5
        )
        qlow = _quantile(
            dialect, f"{q(dialect, '_stats_low')}.{q(dialect, resolved)}", low
        )
        qhigh = _quantile(
            dialect, f"{q(dialect, '_stats_high')}.{q(dialect, resolved)}", high
        )
        expression = (
            f"CASE WHEN {raw} IS NULL THEN NULL ELSE "
            f"({value} - (SELECT {med} FROM {sub_median})) / "
            f"NULLIF((SELECT {qhigh} FROM {sub_high}) - "
            f"(SELECT {qlow} FROM {sub_low}), 0) END"
        )
        suffix = "robust"
    elif kind == "maxabs":
        expression = (
            f"CASE WHEN {raw} IS NULL THEN NULL ELSE "
            f"{value} / NULLIF(MAX(ABS({value})) OVER (), 0) END"
        )
        suffix = "maxabs"
    elif kind == "normalize":
        expression = (
            f"CASE WHEN {raw} IS NULL THEN NULL WHEN {raw} = 0 THEN 0 "
            f"ELSE {value} / NULLIF(ABS({value}), 0) END"
        )
        suffix = "normalized"
    elif kind == "log":
        base = str(kwargs.get("base", "e"))
        epsilon = kwargs.get("epsilon", 0) or 0
        if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
            raise OperationError("epsilon must be numeric")
        eps_sql = render_literal(epsilon, dialect)
        shifted = f"({value} + {eps_sql})"
        if base.lower() in ("10", "ten"):
            fn = "log10" if dialect == "clickhouse" else "LOG10"
        elif base.lower() in ("e", "ln", "natural"):
            fn = "log" if dialect == "clickhouse" else "LN"
        else:
            try:
                float(base)
            except ValueError as exc:
                raise OperationError(f"Unsupported log base: {base!r}") from exc
            fn = None
        if fn is None:
            log_expr = f"LN({shifted}) / LN({base})"
        else:
            log_expr = f"{fn}({shifted})"
        expression = (
            f"CASE WHEN {raw} IS NULL THEN NULL "
            f"WHEN {value} + {eps_sql} <= 0 THEN NULL ELSE {log_expr} END"
        )
        suffix = "log"
    elif kind == "quantile":
        expression = (
            f"CASE WHEN {raw} IS NULL THEN NULL ELSE "
            f"(RANK() OVER (ORDER BY {raw}) - 1) / "
            f"NULLIF(COUNT(*) OVER () - 1, 0) END"
        )
        suffix = "quantile"
    elif kind == "power":
        method = str(kwargs.get("method", "yeo-johnson")).lower()
        if method == "box-cox":
            inner = (
                f"CASE WHEN {value} <= 0 THEN NULL ELSE "
                f"(POWER({value}, 0.5) - 1) / 0.5 END"
            )
        elif method in ("yeo-johnson", "yeo_johnson"):
            inner = f"SIGN({value}) * POWER(ABS({value}), 0.5)"
        else:
            raise OperationError(f"Unsupported power method: {method!r}")
        expression = (
            f"CASE WHEN {raw} IS NULL THEN NULL ELSE {inner} END"
        )
        suffix = "power"
    else:
        raise OperationError(f"Unsupported transform: {kind}")
    return project_many(relation, [(_target(resolved, suffix), expression)])


@dispatch.register_operation("scale")
async def compile_scale(state, column: str) -> Relation:
    return _compile_scaling(state, column, "scale")


@dispatch.register_operation("minmax")
async def compile_minmax(state, column: str) -> Relation:
    return _compile_scaling(state, column, "minmax")


@dispatch.register_operation("robust_scale", "robust")
async def compile_robust(
    state, column: str, quantile_range: Tuple[float, float] = (25, 75)
) -> Relation:
    return _compile_scaling(
        state, column, "robust", quantile_range=quantile_range
    )


@dispatch.register_operation("maxabs_scale", "maxabs")
async def compile_maxabs(state, column: str) -> Relation:
    return _compile_scaling(state, column, "maxabs")


@dispatch.register_operation("normalize")
async def compile_normalize(state, column: str, norm: str = "l2") -> Relation:
    return _compile_scaling(state, column, "normalize", norm=norm)


@dispatch.register_operation("log_transform")
async def compile_log(
    state,
    column: str,
    base: str = "e",
    epsilon: float = 0,
) -> Relation:
    return _compile_scaling(
        state, column, "log", base=base, epsilon=epsilon
    )


@dispatch.register_operation("quantile_transform")
async def compile_quantile(
    state, column: str, output: str = "uniform"
) -> Relation:
    if str(output).lower() != "uniform":
        raise OperationError("Only output='uniform' is supported")
    return _compile_scaling(state, column, "quantile", output=output)


@dispatch.register_operation("power_transform", "power")
async def compile_power(
    state, column: str, method: str = "yeo-johnson"
) -> Relation:
    return _compile_scaling(state, column, "power", method=method)
