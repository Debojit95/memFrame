"""Compile row-filtering operations to standalone SELECT queries."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

from memframe.core.analytix.filter.filter_I import Predicate, SQLContext
from memframe.core.indexing import MF_IDX, assert_user_column, visible_columns
from memframe.exceptions import ConfigurationError, OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.expressions import sanitize_identifier
from memframe.sqlbuilder.query import Relation, select_columns
from memframe.sqlbuilder.render import normalize_dialect, quote_identifier, render_literal
from memframe.utils.str_filter_parser import parse_filter_string


class _FilterSQLContext(SQLContext):
    """Predicate compiler that inlines typed literals for the active dialect."""

    def __init__(self, dialect: str, columns: Iterable[str]):
        super().__init__()
        self.dialect = normalize_dialect(dialect)
        self._columns: Dict[str, str] = {}
        for column in columns:
            safe = sanitize_identifier(column, allow_qualified=False)
            self._columns[safe.lower()] = str(column)

    def param(self, value: Any) -> str:
        self.params.append(value)
        return render_literal(value, self.dialect)

    def col(self, name: str) -> str:
        safe = sanitize_identifier(name, allow_qualified=False)
        resolved = self._columns.get(safe.lower())
        if resolved is None:
            raise OperationError(f"Column '{name}' not found in relation")
        return quote_identifier(resolved, self.dialect)

    @property
    def is_duckdb(self) -> bool:
        return self.dialect == "duckdb"

    @property
    def is_postgres(self) -> bool:
        return self.dialect == "postgres"

    @property
    def is_clickhouse(self) -> bool:
        return self.dialect == "clickhouse"


def _resolve_relation_columns(
    relation: Relation, requested: Any
) -> List[str]:
    if requested == "*":
        output = list(visible_columns(relation.columns))
        if not output:
            raise OperationError("No visible columns available to filter")
        return output
    if isinstance(requested, str):
        names = [requested]
    else:
        names = [str(name) for name in requested]
    lookup: Dict[str, str] = {}
    for column in relation.columns:
        safe = sanitize_identifier(column, allow_qualified=False)
        lookup[safe.lower()] = str(column)

    output: List[str] = []
    seen = set()
    for name in names:
        try:
            safe = sanitize_identifier(name, allow_qualified=False)
        except ConfigurationError as exc:
            raise OperationError(str(exc)) from exc
        try:
            assert_user_column(safe)
        except ValueError as exc:
            raise OperationError(str(exc)) from exc
        actual = lookup.get(safe.lower())
        if actual is None:
            raise OperationError(f"Column '{name}' not found in relation")
        if actual not in seen:
            output.append(actual)
            seen.add(actual)
    if not output:
        raise OperationError("No columns selected")
    return output


@dispatch.register_operation("filter")
def compile_filter(
    state: dispatch.CompileState,
    predicate: Any,
    columns: Any = "*",
    chunk_size: Optional[int] = None,
    create_flag: bool = False,
) -> Relation:
    """Compile ``ctx.filter(...)`` into a standalone ordered SELECT."""
    if create_flag:
        raise OperationError(
            "create_flag is not supported in sql_builder mode because it "
            "mutates the source table"
        )
    if chunk_size is not None:
        raise OperationError(
            "chunk_size streaming is not supported in sql_builder mode"
        )
    if isinstance(predicate, str):
        parsed = parse_filter_string(predicate)
    elif isinstance(predicate, Predicate):
        parsed = predicate
    else:
        raise OperationError(
            "predicate must be an expression string or Predicate object"
        )

    relation = state.relation
    ctx = _FilterSQLContext(relation.dialect, relation.columns)
    where_clause = parsed.compile(ctx)
    if not isinstance(where_clause, str) or not where_clause.strip():
        raise OperationError("Filter predicate compiled to an empty condition")

    output_cols = _resolve_relation_columns(relation, columns)
    order_by = None
    if MF_IDX in relation.columns:
        order_by = [
            f'{quote_identifier("_src", relation.dialect)}.'
            f'{quote_identifier(MF_IDX, relation.dialect)} ASC'
        ]
    return select_columns(
        relation,
        output_cols,
        where=where_clause,
        order_by=order_by,
    )
