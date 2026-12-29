"""Compile categorical and datetime encoding transforms to SQL projections."""

from __future__ import annotations

import re
from typing import Any, List

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.cleaning.base import (
    col_ref,
    project_many,
    q,
    resolve_column,
)
from memframe.sqlbuilder.expressions import sanitize_identifier
from memframe.sqlbuilder.query import Relation, with_generated_column
from memframe.sqlbuilder.render import render_literal


def _target(column: str, suffix: str) -> str:
    return sanitize_identifier(
        f"transformed_{column}_{suffix}", allow_qualified=False
    )


def _float_cast(expr: str, dialect: str) -> str:
    if dialect == "clickhouse":
        return f"toFloat64({expr})"
    if dialect == "postgres":
        return f"CAST({expr} AS DOUBLE PRECISION)"
    return f"CAST({expr} AS DOUBLE)"


@dispatch.register_operation("ordinal_encode", "ordinal")
async def compile_ordinal_encode(state, column: str) -> Relation:
    relation = state.relation
    resolved = resolve_column(relation, column)
    raw = col_ref(relation, resolved)
    rank = f"DENSE_RANK() OVER (ORDER BY {raw} ASC NULLS LAST) - 1"
    expression = f"CASE WHEN {raw} IS NULL THEN NULL ELSE {rank} END"
    return with_generated_column(
        relation, expression, _target(resolved, "ordinal")
    )


@dispatch.register_operation("label_encode")
async def compile_label_encode(state, column: str) -> Relation:
    relation = state.relation
    resolved = resolve_column(relation, column)
    dialect = relation.dialect
    colq = q(dialect, resolved)
    src_alias = q(dialect, "_src")
    stats_alias = q(dialect, "_ranked")
    inner_alias = q(dialect, "_enc_src")
    key_col = q(dialect, "_mf_key")
    rank_col = q(dialect, "_mf_rank")
    stats_sql = (
        f"(SELECT {colq} AS {key_col}, "
        f"ROW_NUMBER() OVER (ORDER BY COUNT(*) DESC, {colq} ASC) - 1 "
        f"AS {rank_col} "
        f"FROM ({relation.sql}) AS {inner_alias} "
        f"WHERE {colq} IS NOT NULL GROUP BY {colq}) AS {stats_alias}"
    )
    items = [f"{src_alias}.{q(dialect, col)}" for col in relation.columns]
    output: List[str] = [str(col) for col in relation.columns]
    target = _target(resolved, "label")
    expression = (
        f"CASE WHEN {stats_alias}.{key_col} IS NULL THEN NULL "
        f"ELSE {stats_alias}.{rank_col} END"
    )
    items.append(f"{expression} AS {q(dialect, target)}")
    output.append(target)
    sql = (
        f"SELECT {', '.join(items)} "
        f"FROM ({relation.sql}) AS {src_alias} "
        f"LEFT JOIN {stats_sql} "
        f"ON {src_alias}.{colq} = {stats_alias}.{key_col}"
    )
    return Relation(sql=sql, columns=output, dialect=dialect)


@dispatch.register_operation("frequency_encode")
async def compile_frequency_encode(state, column: str) -> Relation:
    relation = state.relation
    resolved = resolve_column(relation, column)
    dialect = relation.dialect
    raw = col_ref(relation, resolved)
    count_cat = f"COUNT(*) OVER (PARTITION BY {raw})"
    total = f"COUNT({raw}) OVER ()"
    expression = (
        f"CASE WHEN {raw} IS NULL THEN NULL ELSE "
        f"{_float_cast(count_cat, dialect)} / NULLIF({total}, 0) END"
    )
    return with_generated_column(
        relation, expression, _target(resolved, "freq")
    )


@dispatch.register_operation("target_encode")
async def compile_target_encode(
    state, column: str, target_column: str
) -> Relation:
    relation = state.relation
    resolved = resolve_column(relation, column)
    target_resolved = resolve_column(relation, target_column)
    raw = col_ref(relation, resolved)
    target_raw = col_ref(relation, target_resolved)
    cat_mean = f"AVG({target_raw}) OVER (PARTITION BY {raw})"
    cat_count = f"COUNT({target_raw}) OVER (PARTITION BY {raw})"
    global_mean = f"AVG({target_raw}) OVER ()"
    expression = (
        f"CASE WHEN {raw} IS NULL THEN NULL ELSE "
        f"({cat_mean} * {cat_count} + {global_mean} * 10) / "
        f"({cat_count} + 10) END"
    )
    return with_generated_column(
        relation, expression, _target(resolved, "target")
    )


@dispatch.register_operation("binarize")
async def compile_binarize(
    state,
    column: str,
    value: Any = None,
    condition: str | None = None,
) -> Relation:
    relation = state.relation
    resolved = resolve_column(relation, column)
    dialect = relation.dialect
    raw = col_ref(relation, resolved)
    if value is not None:
        safe_value = re.sub(r"[^a-zA-Z0-9_]", "_", str(value))
        suffix = f"is_{safe_value}"
        expression = (
            f"CASE WHEN {raw} = {render_literal(value, dialect)} "
            f"THEN 1 ELSE 0 END"
        )
    elif condition is not None:
        if not isinstance(condition, str) or not condition.strip():
            raise OperationError(
                "condition must be a non-empty SQL expression string"
            )
        safe_condition = re.sub(r"[^a-zA-Z0-9_]", "_", str(condition))
        suffix = safe_condition
        expression = (
            f"CASE WHEN {raw} {condition.strip()} THEN 1 ELSE 0 END"
        )
    else:
        suffix = "binary"
        expression = (
            f"CASE WHEN {raw} IS NOT NULL THEN 1 ELSE 0 END"
        )
    return with_generated_column(
        relation, expression, _target(resolved, suffix)
    )


_PERIODS = {"month": 12, "dow": 7, "hour": 24}


@dispatch.register_operation("cyclical_encode")
async def compile_cyclical_encode(
    state,
    column: str,
    features: List[str],
) -> Relation:
    relation = state.relation
    resolved = resolve_column(relation, column)
    dialect = relation.dialect
    raw = col_ref(relation, resolved)
    if isinstance(features, str):
        requested = [features]
    else:
        requested = list(features or [])
    if not requested:
        raise OperationError(
            "datetime_cyclical_encode requires 'features' parameter"
        )
    normalized: List[str] = []
    for feat in requested:
        if not isinstance(feat, str):
            raise OperationError("features must be strings")
        key = feat.lower()
        if key in _PERIODS and key not in normalized:
            normalized.append(key)
    if not normalized:
        raise OperationError(
            "cyclical_encode requires at least one of month, dow, hour"
        )

    if dialect == "clickhouse":
        casted = f"CAST({raw} AS Nullable(DateTime64(6)))"
        extract = {
            "month": f"toMonth({casted})",
            "dow": f"toDayOfWeek({casted})",
            "hour": f"toHour({casted})",
        }
        sin_fn, cos_fn, pi = "sin", "cos", "pi()"
    else:
        extract = {
            "month": f"EXTRACT(MONTH FROM {raw})",
            "dow": f"EXTRACT(DOW FROM {raw})",
            "hour": f"EXTRACT(HOUR FROM {raw})",
        }
        sin_fn, cos_fn, pi = "SIN", "COS", "PI()"

    targets = []
    for feat in normalized:
        period = _PERIODS[feat]
        piece = f"{extract[feat]}"
        sin_expr = (
            f"CASE WHEN {raw} IS NULL THEN NULL ELSE "
            f"{sin_fn}(2 * {pi} * ({piece}) / {period}) END"
        )
        cos_expr = (
            f"CASE WHEN {raw} IS NULL THEN NULL ELSE "
            f"{cos_fn}(2 * {pi} * ({piece}) / {period}) END"
        )
        targets.append((_target(resolved, f"{feat}_sin"), sin_expr))
        targets.append((_target(resolved, f"{feat}_cos"), cos_expr))
    return project_many(relation, targets)


@dispatch.register_operation("onehot", "get_dummies")
async def compile_onehot(
    state,
    column: str,
    max_categories: int = 10,
) -> Relation:
    raise OperationError(
        "onehot is not supported in sql_builder mode because its output "
        "columns depend on data values"
    )
