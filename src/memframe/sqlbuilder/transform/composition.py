"""Compile polynomial, interaction, and mapped-expression features to SQL."""

from __future__ import annotations

import re
from typing import Any, List, Optional, Tuple

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.cleaning.base import (
    col_ref,
    project_many,
    resolve_column,
)
from memframe.sqlbuilder.expressions import sanitize_identifier
from memframe.sqlbuilder.query import Relation, with_generated_column

_NUMERIC_TYPES = (
    "integer", "bigint", "smallint", "decimal", "numeric", "real",
    "double", "double precision", "float", "float8", "float4",
    "int", "int4", "int8", "uint",
)
_STRING_TYPES = ("text", "varchar", "char", "character varying", "string")
_DATETIME_TYPES = (
    "date", "timestamp", "timestamp without time zone",
    "timestamp with time zone", "datetime",
)
_BOOL_TYPES = ("boolean", "bool")


def _target(column: str, suffix: str) -> str:
    return sanitize_identifier(
        f"transformed_{column}_{suffix}", allow_qualified=False
    )


@dispatch.register_operation("poly")
async def compile_poly(
    state,
    column: str,
    degree: int = 2,
) -> Relation:
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 2:
        raise OperationError("degree must be an integer >= 2")
    relation = state.relation
    resolved = resolve_column(relation, column)
    dialect = relation.dialect
    raw = col_ref(relation, resolved)
    power_fn = "pow" if dialect == "clickhouse" else "POWER"
    targets = []
    for exponent in range(2, degree + 1):
        expression = (
            f"CASE WHEN {raw} IS NULL THEN NULL "
            f"ELSE {power_fn}({raw}, {exponent}) END"
        )
        targets.append((_target(resolved, f"pow{exponent}"), expression))
    return project_many(relation, targets)


@dispatch.register_operation("interact")
async def compile_interact(
    state,
    column1: str,
    column2: str,
) -> Relation:
    relation = state.relation
    first = resolve_column(relation, column1)
    second = resolve_column(relation, column2)
    raw1 = col_ref(relation, first)
    raw2 = col_ref(relation, second)
    expression = (
        f"CASE WHEN {raw1} IS NULL OR {raw2} IS NULL THEN NULL "
        f"ELSE {raw1} * {raw2} END"
    )
    target = sanitize_identifier(
        f"transformed_{first}_{second}_interaction", allow_qualified=False
    )
    return with_generated_column(relation, expression, target)


def _map_expression(
    relation: Relation,
    column: str,
    dtype: str,
    func: str,
    na_action: Optional[str],
    datetime_action: str,
) -> Optional[str]:
    dialect = relation.dialect
    raw = col_ref(relation, column)
    lowered = dtype.lower()
    if any(token in lowered for token in _NUMERIC_TYPES):
        replacement = raw
    elif any(token in lowered for token in _STRING_TYPES):
        if not any(
            fn in func.upper()
            for fn in ("UPPER", "LOWER", "LENGTH", "TRIM")
        ):
            return None
        replacement = raw
    elif any(token in lowered for token in _BOOL_TYPES):
        if not any(op in func for op in ("*", "+", "-", "/", "%")):
            return None
        replacement = f"CAST({raw} AS INTEGER)"
    elif any(token in lowered for token in _DATETIME_TYPES):
        if datetime_action in ("skip", "keep"):
            return None
        if datetime_action == "error":
            raise OperationError(
                f"Datetime column '{column}' not allowed with current expression"
            )
        if datetime_action == "cast_string":
            replacement = (
                f"toString({raw})"
                if dialect == "clickhouse"
                else f"CAST({raw} AS TEXT)"
            )
        else:  # extract_epoch
            replacement = (
                f"toUnixTimestamp({raw})"
                if dialect == "clickhouse"
                else f"EXTRACT(EPOCH FROM {raw})"
            )
    else:
        return None
    expression = re.sub(r"\bx\b", replacement, func)
    if na_action == "ignore":
        expression = f"CASE WHEN {raw} IS NULL THEN NULL ELSE {expression} END"
    return expression


@dispatch.register_operation("map")
async def compile_map(
    state,
    func: str,
    na_action: Optional[str] = None,
    columns: Optional[Any] = None,
    datetime_action: str = "skip",
) -> Relation:
    if not isinstance(func, str):
        raise OperationError(
            "func must be a SQL expression string using 'x' as placeholder"
        )
    if datetime_action not in (
        "skip", "cast_string", "extract_epoch", "keep", "error"
    ):
        raise OperationError("Invalid datetime_action")
    relation = state.relation
    metadata = await state.context.source_metadata()
    if columns is None or columns == "*" or columns == ["*"]:
        requested = [str(column) for column in relation.visible_columns]
    else:
        raw_columns = [columns] if isinstance(columns, str) else list(columns)
        requested = []
        for raw in raw_columns:
            try:
                safe = sanitize_identifier(raw, allow_qualified=False)
            except Exception:
                continue
            if safe in relation.columns:
                requested.append(safe)
            elif safe in metadata.column_types:
                requested.append(safe)

    targets: List[Tuple[str, str]] = []
    for column in requested:
        dtype = metadata.column_types.get(column)
        if dtype is None:
            continue
        expression = _map_expression(
            relation, column, str(dtype), func, na_action, datetime_action
        )
        if expression is None:
            continue
        mapped = sanitize_identifier(f"mapped_{column}", allow_qualified=False)
        targets.append((mapped, expression))

    if not targets:
        raise OperationError(
            "No columns compatible with the given expression"
        )
    return project_many(relation, targets)
