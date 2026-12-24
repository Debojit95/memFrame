"""Compile sorting operations to standalone ORDER BY queries."""

from __future__ import annotations

from typing import Any, List, Union

from memframe.core.indexing import MF_IDX, assert_user_column, visible_columns
from memframe.exceptions import ConfigurationError, OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.expressions import sanitize_identifier
from memframe.sqlbuilder.query import Relation, select_columns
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


def _resolve_output_columns(
    relation: Relation,
    columns: Any,
    by: List[str],
) -> List[str]:
    visible = [str(column) for column in visible_columns(relation.columns)]
    if columns is None or columns == "*":
        output = list(visible)
    else:
        requested = [columns] if isinstance(columns, str) else list(columns)
        requested_resolved = [_resolve_column(relation, c) for c in requested]
        output = order_unique(requested_resolved + by)
    output = order_unique(output + by)
    output = [column for column in output if column != MF_IDX]
    if not output:
        raise OperationError("No columns selected")
    return output


def order_unique(items):
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            result.append(item)
            seen.add(item)
    return result


def _order_term(
    quoted_col: str,
    direction: str,
    na_position: str,
    dialect: str,
) -> str:
    if dialect == "clickhouse":
        non_default = (
            (na_position == "first" and direction == "ASC")
            or (na_position == "last" and direction == "DESC")
        )
        if non_default:
            null_sort = (
                f"({quoted_col} IS NULL) DESC"
                if na_position == "first"
                else f"({quoted_col} IS NULL) ASC"
            )
            return f"{null_sort}, {quoted_col} {direction}"
        return f"{quoted_col} {direction}"
    nulls = "NULLS FIRST" if na_position == "first" else "NULLS LAST"
    return f"{quoted_col} {direction} {nulls}"


@dispatch.register_operation("sort_values")
def compile_sort_values(
    state: dispatch.CompileState,
    by: Union[str, List[str]],
    ascending: Union[bool, List[bool]] = True,
    na_position: str = "last",
    columns: Any = "*",
    chunk_size: Any = None,
    return_ctx: bool = False,
) -> Relation:
    if chunk_size is not None:
        raise OperationError(
            "chunk_size streaming is not supported in sql_builder mode"
        )
    if return_ctx:
        raise OperationError(
            "return_ctx is not supported in sql_builder mode; use chain().to_sql()"
        )
    relation = state.relation
    by_columns = [by] if isinstance(by, str) else list(by or [])
    if not by_columns:
        raise OperationError("by must provide at least one column")
    if not all(isinstance(column, str) for column in by_columns):
        raise OperationError("by must contain column names")
    if isinstance(ascending, bool):
        directions = [ascending] * len(by_columns)
    else:
        if not isinstance(ascending, (list, tuple)):
            raise OperationError("ascending must be a bool or list of bools")
        directions = list(ascending)
        if len(directions) != len(by_columns):
            raise OperationError(
                "Length of 'ascending' must match 'by'"
            )
        if not all(isinstance(item, bool) for item in directions):
            raise OperationError("ascending entries must be booleans")
    if na_position not in ("first", "last"):
        raise OperationError("na_position must be 'first' or 'last'")

    resolved_by = [_resolve_column(relation, column) for column in by_columns]
    output = _resolve_output_columns(relation, columns, resolved_by)

    dialect = relation.dialect

    def q(name: str) -> str:
        return quote_identifier(name, dialect)

    alias = quote_identifier("_src", dialect)
    order_terms = []
    for column, asc in zip(resolved_by, directions):
        direction = "ASC" if asc else "DESC"
        order_terms.append(
            _order_term(f"{alias}.{q(column)}", direction, na_position, dialect)
        )
    if MF_IDX in relation.columns and MF_IDX not in resolved_by:
        order_terms.append(f'{alias}.{q(MF_IDX)} ASC')
    return select_columns(
        relation,
        output,
        order_by=order_terms,
    )
