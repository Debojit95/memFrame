"""Shared helpers for cleaning compilers."""

from __future__ import annotations

from typing import Any, List, Sequence, Tuple

from memframe.core.indexing import MF_IDX, assert_user_column
from memframe.exceptions import ConfigurationError, OperationError
from memframe.sqlbuilder.expressions import sanitize_identifier
from memframe.sqlbuilder.query import Relation, select_expressions
from memframe.sqlbuilder.render import quote_identifier


def q(dialect: str, name: str) -> str:
    return quote_identifier(name, dialect)


def resolve_column(relation: Relation, name: Any) -> str:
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


def col_ref(relation: Relation, column: str, alias: str = "_src") -> str:
    return f"{q(relation.dialect, alias)}.{q(relation.dialect, column)}"


def cleaned_name(column: str, suffix: str) -> str:
    base = f"cleaned_{column}_{suffix}" if suffix else f"cleaned_{column}"
    return sanitize_identifier(base, allow_qualified=False)


def row_order(relation: Relation) -> List[str]:
    if MF_IDX not in relation.columns:
        return []
    return [f"{col_ref(relation, MF_IDX)} ASC"]


def project_many(
    relation: Relation,
    targets: Sequence[Tuple[str, str]],
) -> Relation:
    dialect = relation.dialect
    alias = q(dialect, "_src")
    items = [f"{alias}.{q(dialect, col)}" for col in relation.columns]
    output = [str(col) for col in relation.columns]
    for name, expression in targets:
        assert_user_column(name)
        items.append(f"{expression} AS {q(dialect, name)}")
        output.append(name)
    return select_expressions(relation, items, columns=output)
