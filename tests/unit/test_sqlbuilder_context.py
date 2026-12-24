"""Read-only compiler context and table metadata."""

import asyncio

import pytest

from memframe.exceptions import (
    ConfigurationError,
    ConnectionNotReady,
    OperationError,
)
from memframe.sqlbuilder.context import CompilerContext, TableMetadata


class _Backend:
    backend = "postgres"


class _MetadataAdapter:
    def __init__(self):
        self.calls = []

    async def get_column_types(self, table, schema):
        self.calls.append(("get_column_types", table, schema))
        return {
            "_mf_idx": "BIGINT",
            "id": "INTEGER",
            "score": "DOUBLE PRECISION",
            "grp": "TEXT",
        }

    async def table_exists(self, table, schema):
        self.calls.append(("table_exists", table, schema))
        return table == "sales"

    async def execute(self, *args, **kwargs):
        raise AssertionError("compiler context must never execute SQL")

    async def fetch(self, *args, **kwargs):
        raise AssertionError("compiler context must never fetch SQL results")


class _MemFrameStub:
    def __init__(self, backend=None, pool=object()):
        self._backend = backend
        self._pool = pool


class _SourceContextStub:
    def __init__(self, adapter, table="sales", schema="public"):
        self.memframe = _MemFrameStub(_Backend())
        self._adapter = None
        self._target_adapter = adapter
        self._table = table
        self._schema = schema
        self.calls = []

    async def _ensure_adapter(self):
        self.calls.append("ensure_adapter")
        self._adapter = self._target_adapter

    async def _get_active_context(self):
        self.calls.append("get_active_context")
        return self._table, self._schema


def test_prepare_resolves_dialect_source_and_caches():
    adapter = _MetadataAdapter()
    source = _SourceContextStub(adapter)
    cctx = CompilerContext(source)

    with pytest.raises(ConfigurationError, match="prepare"):
        _ = cctx.dialect
    with pytest.raises(ConfigurationError, match="prepare"):
        _ = cctx.source_table

    assert asyncio.run(cctx.prepare()) is cctx
    assert asyncio.run(cctx.prepare()) is cctx
    assert cctx.dialect == "postgres"
    assert cctx.source_table == "sales"
    assert cctx.source_schema == "public"
    assert cctx.qualified_table() == '"public"."sales"'
    assert cctx.quote_identifier("a`b") == '"a`b"'
    assert source.calls == ["ensure_adapter", "get_active_context"]


def test_prepare_requires_live_connection():
    adapter = _MetadataAdapter()
    source = _SourceContextStub(adapter)
    source.memframe = _MemFrameStub(backend=None, pool=None)

    with pytest.raises(ConnectionNotReady, match="connect"):
        asyncio.run(CompilerContext(source).prepare())


def test_source_metadata_is_read_only_and_cached():
    adapter = _MetadataAdapter()
    source = _SourceContextStub(adapter)
    cctx = asyncio.run(CompilerContext(source).prepare())

    meta = asyncio.run(cctx.source_metadata())
    meta_again = asyncio.run(cctx.source_metadata())

    assert meta is meta_again
    assert adapter.calls == [
        ("get_column_types", "sales", "public"),
    ]
    assert meta.columns == ("_mf_idx", "id", "score", "grp")
    assert meta.visible_columns == ("id", "score", "grp")
    assert meta.qualified_name == '"public"."sales"'
    assert meta.column_type("score") == "DOUBLE PRECISION"
    assert meta.has_column("grp") is True
    assert meta.has_column("missing") is False


def test_table_metadata_supports_secondary_tables():
    adapter = _MetadataAdapter()
    source = _SourceContextStub(adapter)
    cctx = asyncio.run(CompilerContext(source).prepare())

    meta = asyncio.run(cctx.table_metadata("customers", "reporting"))
    assert meta.schema == "reporting"
    assert meta.qualified_name == '"reporting"."customers"'
    assert ("get_column_types", "customers", "reporting") in adapter.calls

    # Explicit table with omitted schema uses the active dataset schema.
    other = asyncio.run(cctx.table_metadata("customers"))
    assert other.schema == "public"
    assert ("get_column_types", "customers", "public") in adapter.calls


def test_table_exists_uses_adapter_metadata_only():
    adapter = _MetadataAdapter()
    cctx = asyncio.run(
        CompilerContext(_SourceContextStub(adapter)).prepare()
    )
    assert asyncio.run(cctx.table_exists()) is True
    assert asyncio.run(cctx.table_exists("missing")) is False
    assert adapter.calls == [
        ("table_exists", "sales", "public"),
        ("table_exists", "missing", "public"),
    ]


def test_metadata_require_column_validates_and_protects_reserved():
    meta = TableMetadata(
        table="sales",
        schema="public",
        column_types={"id": "INTEGER", "score": "DOUBLE PRECISION", "_mf_idx": "BIGINT"},
        dialect="DuckDB",
    )
    assert meta.require_column("score") == "score"
    assert meta.resolve_column("SCORE") == "score"
    with pytest.raises(OperationError, match="reserved"):
        meta.require_column("_mf_idx")
    with pytest.raises(OperationError, match="not found"):
        meta.require_column("missing")
    with pytest.raises(OperationError, match="non-empty"):
        meta.require_column("")
    assert meta.dialect == "duckdb"
