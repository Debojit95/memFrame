"""Read-only compiler context and table metadata access."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Tuple

from memframe.core.indexing import assert_user_column, visible_columns
from memframe.exceptions import (
    ConfigurationError,
    ConnectionNotReady,
    OperationError,
)
from memframe.sqlbuilder.render import (
    normalize_dialect,
    qualified_table,
    quote_identifier,
)
from memframe.utils.helper import SQLIdentifierSanitizer


@dataclass(frozen=True)
class TableMetadata:
    """Read-only metadata for one source table."""

    table: str
    schema: str
    column_types: Mapping[str, str]
    dialect: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "dialect", normalize_dialect(self.dialect))
        object.__setattr__(
            self,
            "column_types",
            MappingProxyType(dict(self.column_types)),
        )

    @property
    def columns(self) -> Tuple[str, ...]:
        return tuple(self.column_types.keys())

    @property
    def visible_columns(self) -> Tuple[str, ...]:
        return tuple(visible_columns(self.columns))

    @property
    def qualified_name(self) -> str:
        return qualified_table(self.table, self.schema, self.dialect)

    def column_type(self, column: str) -> Optional[str]:
        return self.column_types.get(column)

    def has_column(self, column: str) -> bool:
        try:
            safe = SQLIdentifierSanitizer.sanitize(
                column, allow_qualified=False
            )
        except ConfigurationError:
            return False
        return safe in self.column_types

    def resolve_column(self, column: str) -> str:
        """Resolve a user column case-insensitively against this table."""
        if not isinstance(column, str) or not column:
            raise OperationError("Column name must be a non-empty string")
        try:
            safe = SQLIdentifierSanitizer.sanitize(
                column, allow_qualified=False
            )
        except ConfigurationError as exc:
            raise OperationError(str(exc)) from exc
        try:
            assert_user_column(safe)
        except ValueError as exc:
            raise OperationError(str(exc)) from exc
        if safe in self.column_types:
            return safe
        lowered = safe.lower()
        for actual in self.column_types:
            if str(actual).lower() == lowered:
                return str(actual)
        raise OperationError(
            f"Column '{safe}' not found in "
            f"'{self.schema}.{self.table}'"
        )

    def require_column(self, column: str) -> str:
        """Validate a user column against this table and return its safe name."""
        return self.resolve_column(column)


class CompilerContext:
    """Resolve the active dataset and read-only metadata for SQL compilation.

    This object intentionally exposes only metadata operations. It never calls
    adapter execute/fetch paths, creates tables, or updates cache/registry rows.
    """

    def __init__(self, source_context: Any, memframe: Any = None):
        self.source_context = source_context
        self.memframe = memframe or source_context.memframe
        self._prepared = False
        self._adapter = None
        self._dialect: Optional[str] = None
        self._source_table: Optional[str] = None
        self._source_schema: Optional[str] = None
        self._metadata: Dict[Tuple[str, str], TableMetadata] = {}

    async def prepare(self) -> "CompilerContext":
        """Resolve backend, dialect, adapter, and the active source table."""
        if self._prepared:
            return self
        backend = getattr(self.memframe, "_backend", None)
        pool = getattr(self.memframe, "_pool", None)
        if backend is None or pool is None:
            raise ConnectionNotReady(
                "Not connected. Call await connect() first."
            )
        await self.source_context._ensure_adapter()
        adapter = getattr(self.source_context, "_adapter", None)
        if adapter is None:
            raise ConnectionNotReady(
                "Database adapter is not available; call await connect() first."
            )
        table, schema = await self.source_context._get_active_context()
        self._adapter = adapter
        self._dialect = normalize_dialect(backend)
        self._source_table = str(table)
        self._source_schema = str(schema or "")
        self._prepared = True
        return self

    def _require_prepared(self) -> None:
        if not self._prepared:
            raise ConfigurationError(
                "CompilerContext.prepare() must be awaited before use"
            )

    @property
    def dialect(self) -> str:
        self._require_prepared()
        assert self._dialect is not None
        return self._dialect

    @property
    def source_table(self) -> str:
        self._require_prepared()
        assert self._source_table is not None
        return self._source_table

    @property
    def source_schema(self) -> str:
        self._require_prepared()
        assert self._source_schema is not None
        return self._source_schema

    @property
    def adapter(self) -> Any:
        """Read-only metadata adapter access (no execution helpers exposed)."""
        self._require_prepared()
        return self._adapter

    def quote_identifier(self, name: str) -> str:
        return quote_identifier(name, self.dialect)

    def qualified_table(
        self, table: Optional[str] = None, schema: Optional[str] = None
    ) -> str:
        resolved_table = self.source_table if table is None else table
        resolved_schema = (
            self.source_schema
            if schema is None and table is None
            else (self.source_schema if schema is None else schema)
        )
        return qualified_table(resolved_table, resolved_schema, self.dialect)

    async def table_metadata(
        self,
        table: Optional[str] = None,
        schema: Optional[str] = None,
    ) -> TableMetadata:
        """Return cached metadata resolved with read-only introspection."""
        await self.prepare()
        resolved_table = self.source_table if table is None else str(table)
        resolved_schema = (
            self.source_schema
            if schema is None and table is None
            else (self.source_schema if schema is None else str(schema))
        )
        key = (resolved_schema, resolved_table)
        cached = self._metadata.get(key)
        if cached is not None:
            return cached
        raw_types = await self._adapter.get_column_types(
            resolved_table, resolved_schema
        )
        types = {
            str(name): str(sql_type)
            for name, sql_type in dict(raw_types or {}).items()
        }
        metadata = TableMetadata(
            table=resolved_table,
            schema=resolved_schema,
            column_types=types,
            dialect=self.dialect,
        )
        self._metadata[key] = metadata
        return metadata

    async def source_metadata(self) -> TableMetadata:
        return await self.table_metadata()

    async def table_exists(
        self,
        table: Optional[str] = None,
        schema: Optional[str] = None,
    ) -> bool:
        await self.prepare()
        resolved_table = self.source_table if table is None else str(table)
        resolved_schema = (
            self.source_schema
            if schema is None and table is None
            else (self.source_schema if schema is None else str(schema))
        )
        return bool(
            await self._adapter.table_exists(resolved_table, resolved_schema)
        )
