"""Capability and canonical index-type tests for PostgreSQL and ClickHouse."""

import asyncio

from memframe.core.analytix.index import ClickHouseIndexOps, PostgresIndexOps


class _FakeAdapter:
    def __init__(self, version="16.4"):
        self.version = version
        self.calls = []

    async def execute(self, sql, *args):
        self.calls.append(("execute", " ".join(sql.split())))

    async def fetch(self, sql, *args):
        self.calls.append(("fetch", " ".join(sql.split())))
        return []

    async def fetchval(self, sql, *args):
        self.calls.append(("fetchval", " ".join(sql.split())))
        return self.version

    async def get_column_types(self, table, schema=None):
        return {"id": "BIGINT", "name": "TEXT"}

    def quote_identifier(self, name):
        return f'"{name}"'

    def placeholder(self, index=1):
        return "$1"


def test_postgres_capabilities():
    caps = asyncio.run(PostgresIndexOps(_FakeAdapter()).capabilities())

    assert caps["backend"] == "postgres"
    assert caps["default_index_type"] == "btree"
    assert "spgist" in caps["index_types"]
    assert caps["supports"]["expression"] is True
    assert caps["supports"]["partial"] is True


def test_postgres_index_type_alias():
    ops = PostgresIndexOps(_FakeAdapter())

    result = asyncio.run(
        ops.create_index("t", "s", columns=["id"], index_type="brin")
    )

    assert result["is_error"] is False
    assert result["result"]["index_type"] == "brin"


def test_postgres_index_type_and_method_conflict():
    ops = PostgresIndexOps(_FakeAdapter())

    result = asyncio.run(
        ops.create_index(
            "t", "s", columns=["id"], method="btree", index_type="brin"
        )
    )

    assert result["is_error"] is True
    assert "disagree" in result["error_message"]


def test_postgres_unsupported_index_type():
    ops = PostgresIndexOps(_FakeAdapter())

    result = asyncio.run(
        ops.create_index("t", "s", columns=["id"], index_type="art")
    )

    assert result["is_error"] is True
    assert "choose from" in result["error_message"]


def test_clickhouse_capabilities():
    caps = asyncio.run(
        ClickHouseIndexOps(_FakeAdapter("25.6.1")).capabilities()
    )

    assert caps["backend"] == "clickhouse"
    assert caps["default_index_type"] == "projection"
    assert caps["projection_index_supported"] is True
    assert caps["supports"]["physical_order_by"] is True
    assert caps["supports"]["data_skipping"] is True


def test_clickhouse_old_projection_gate():
    caps = asyncio.run(
        ClickHouseIndexOps(_FakeAdapter("24.8.1")).capabilities()
    )

    assert caps["projection_index_supported"] is False


def test_clickhouse_order_by_is_rejected():
    ops = ClickHouseIndexOps(_FakeAdapter("25.6.1"))

    result = asyncio.run(
        ops.create_index("t", "db", columns=["id"], index_type="order_by")
    )

    assert result["is_error"] is True
    assert "set_order_by" in result["error_message"]


def test_clickhouse_set_requires_positive_n():
    ops = ClickHouseIndexOps(_FakeAdapter("25.6.1"))

    for value in ("set", "set(0)"):
        result = asyncio.run(
            ops.create_index("t", "db", columns=["id"], index_type=value)
        )
        assert result["is_error"] is True
        assert "set(100)" in result["error_message"]


def test_clickhouse_rejects_analyze():
    ops = ClickHouseIndexOps(_FakeAdapter("25.6.1"))

    result = asyncio.run(
        ops.create_index("t", "db", columns=["id"], analyze=True)
    )

    assert result["is_error"] is True
    assert "analyze" in result["error_message"]
