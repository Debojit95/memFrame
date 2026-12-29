"""Compile datetime cleaning operations."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Optional

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.cleaning.base import (
    cleaned_name,
    col_ref,
    resolve_column,
)
from memframe.sqlbuilder.query import Relation, with_generated_column
from memframe.sqlbuilder.render import render_literal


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


@dispatch.register_operation("fix_dates")
async def compile_fix_dates(state, column: str) -> Relation:
    relation = state.relation
    resolved = resolve_column(relation, column)
    dialect = relation.dialect
    expr = col_ref(relation, resolved)
    text_expr = (
        f"toString({expr})"
        if dialect == "clickhouse"
        else f"CAST({expr} AS VARCHAR)" if dialect == "duckdb"
        else f"CAST({expr} AS TEXT)"
    )
    expression = (
        f"CASE WHEN {text_expr} = '0000-00-00' THEN NULL ELSE {expr} END"
    )
    return with_generated_column(
        relation, expression, cleaned_name(resolved, "fixed")
    )


@dispatch.register_operation("clip_dates")
async def compile_clip_dates(
    state,
    column: str,
    min_dt: Optional[str] = None,
    max_dt: Optional[str] = None,
) -> Relation:
    relation = state.relation
    resolved = resolve_column(relation, column)
    dialect = relation.dialect
    expr = col_ref(relation, resolved)
    if min_dt is None and max_dt is None:
        min_dt, max_dt = "1900-01-01", "2100-01-01"
    conditions = [f"{expr} IS NOT NULL"]
    if min_dt is not None:
        conditions.append(f"{expr} >= {render_literal(_parse_dt(min_dt), dialect)}")
    if max_dt is not None:
        conditions.append(f"{expr} <= {render_literal(_parse_dt(max_dt), dialect)}")
    expression = f"CASE WHEN {' AND '.join(conditions)} THEN {expr} ELSE NULL END"
    return with_generated_column(
        relation, expression, cleaned_name(resolved, "range_filtered")
    )
