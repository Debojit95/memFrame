"""Shared fake context/adapter helpers for sqlbuilder unit tests."""

from __future__ import annotations

from typing import Any, Dict, Optional

from memframe.db_manager.context import ContextManager


class FakeBackend:
    def __init__(self, dialect: str = "duckdb"):
        self.backend = dialect


class FakeMemFrame:
    def __init__(self, dialect: str = "duckdb", sql_builder: bool = True):
        self._backend = FakeBackend(dialect)
        self._pool = object()
        self.sql_builder = sql_builder
        self.renderer = "inline"


class MetadataAdapter:
    """Metadata-only adapter; execution paths fail if builder mode touches them."""

    def __init__(
        self,
        column_types: Optional[Dict[str, str]] = None,
        *,
        dialect: str = "duckdb",
    ):
        self.dialect = dialect
        self.column_types = dict(
            column_types
            or {
                "_mf_idx": "BIGINT",
                "id": "INTEGER",
                "grp": "VARCHAR",
                "x": "DOUBLE PRECISION",
                "y": "DOUBLE PRECISION",
                "created_at": "TIMESTAMP",
            }
        )
        self.calls: list[tuple[Any, ...]] = []

    async def get_column_types(self, table: str, schema: str):
        self.calls.append(("get_column_types", table, schema))
        return dict(self.column_types)

    async def table_exists(self, table: str, schema: str) -> bool:
        self.calls.append(("table_exists", table, schema))
        return table == "sales"

    async def execute(self, *args: Any, **kwargs: Any):
        raise AssertionError("sql_builder mode must not execute SQL")

    async def fetch(self, *args: Any, **kwargs: Any):
        raise AssertionError("sql_builder mode must not fetch rows")

    async def fetchval(self, *args: Any, **kwargs: Any):
        raise AssertionError("sql_builder mode must not fetch values")

    async def fetchrow(self, *args: Any, **kwargs: Any):
        raise AssertionError("sql_builder mode must not fetch rows")

    async def fetch_table(self, *args: Any, **kwargs: Any):
        raise AssertionError("sql_builder mode must not fetch tables")


class FakeContextManager(ContextManager):
    """Real ContextManager routing over a metadata-only fake connection."""

    def __init__(
        self,
        *,
        dialect: str = "duckdb",
        table: str = "sales",
        schema: str = "main",
        column_types: Optional[Dict[str, str]] = None,
        sql_builder: bool = True,
    ):
        self._fake_memframe = FakeMemFrame(
            dialect=dialect, sql_builder=sql_builder
        )
        super().__init__(self._fake_memframe, data_id="testid")
        self._adapter = MetadataAdapter(column_types, dialect=dialect)
        self._fake_table = table
        self._fake_schema = schema
        self._context_calls: list[tuple[Any, ...]] = []

    async def _ensure_adapter(self):
        return None

    async def _get_active_context(self):
        self._context_calls.append(("_get_active_context",))
        return self._fake_table, self._fake_schema


def make_context(**kwargs: Any) -> FakeContextManager:
    return FakeContextManager(**kwargs)
