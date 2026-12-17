import asyncio

import pandas as pd
import pytest

from memframe.exceptions import OperationError
from memframe.client import MemFrame
from memframe.core.analytix.index import DuckDBIndexOps


@pytest.fixture
def ctx():
    memframe = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
    renderer="pandas")
    asyncio.run(memframe.aconnect())
    try:
        yield memframe.upload_df(
            pd.DataFrame(
                {
                    "id": [1, 2, 3],
                    "name": ["a", "b", "c"],
                }
            ),
            filename="indexes_response",
        )
    finally:
        asyncio.run(memframe.aclose())


def test_create_list_drop(ctx):
    created = ctx.create_index(columns=["id"], name="idx_id")

    assert created["name"] == "idx_id"
    assert created["unique"] is False
    assert created["source"] == "index"
    assert any(row["name"] == "idx_id" for row in ctx.list_indexes())

    dropped = ctx.drop_index("idx_id")
    assert dropped["dropped"] is True
    assert all(row["name"] != "idx_id" for row in ctx.list_indexes())


def test_generated_index_name(ctx):
    created = ctx.create_index(columns=["id"])

    assert created["name"].endswith("_id_idx")


def test_expression_index_names_are_distinct():
    ops = DuckDBIndexOps(None)
    first = ops._resolve_name(None, "events", [], "lower(name)")
    second = ops._resolve_name(None, "events", [], "upper(name)")

    assert first != second
    assert ops._resolve_name(None, "events", [], "lower(name)") == first
    assert len(first) <= ops.index_name_limit


def test_duckdb_list_reports_columns(ctx):
    ctx.create_index(columns=["id", "name"], name="idx_id_name")

    row = next(r for r in ctx.list_indexes() if r["name"] == "idx_id_name")
    assert row["columns"] == ["id", "name"]
    assert row["index_type"] == "art"
    assert row["valid"] is True
    assert row["expression"] is None


def test_unique_index_rejects_duplicate_data():
    memframe = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
    renderer="pandas")
    asyncio.run(memframe.aconnect())
    try:
        ctx = memframe.upload_df(
            pd.DataFrame({"name": ["a", "a"]}), filename="indexes_dupes"
        )
        with pytest.raises(OperationError, match="create_index"):
            ctx.create_index(columns=["name"], unique=True)
    finally:
        asyncio.run(memframe.aclose())


def test_missing_column_raises(ctx):
    with pytest.raises(OperationError, match="not found"):
        ctx.create_index(columns=["missing"])


def test_if_not_exists_is_idempotent(ctx):
    first = ctx.create_index(columns=["id"], name="idx_id")
    second = ctx.create_index(columns=["id"], name="idx_id")

    assert first["name"] == second["name"] == "idx_id"


def test_drop_missing_index_if_exists(ctx):
    result = ctx.drop_index("does_not_exist")

    assert result["dropped"] is False


def test_clear_cache(ctx):
    ctx.filter("id >= 1")
    ctx.clear_cache()
    ctx.clear_cache()
    assert len(ctx.filter("id >= 1")) > 0


def test_logical_index_api_is_gone(ctx):
    with pytest.raises(AttributeError):
        ctx.set_index
    with pytest.raises(AttributeError):
        ctx.index


def test_set_order_by_is_clickhouse_only(ctx):
    with pytest.raises(OperationError, match="ClickHouse"):
        ctx.set_order_by(columns=["id"])


def test_index_capabilities(ctx):
    caps = ctx.index_capabilities()

    assert caps["backend"] == "duckdb"
    assert caps["default_index_type"] == "art"
    assert set(caps["index_types"]) == {"art", "auto"}
    assert caps["supports"]["zonemap_automatic"] is True
    assert caps["supports"]["secondary_index"] is True


def test_duckdb_index_type_alias(ctx):
    for kind in ("art", "auto"):
        created = ctx.create_index(
            columns=["id"], name=f"idx_{kind}", index_type=kind
        )
        assert created["index_type"] == "art"


def test_duckdb_unsupported_index_type(ctx):
    with pytest.raises(OperationError, match="choose from"):
        ctx.create_index(columns=["id"], index_type="btree")


def test_duckdb_rejects_analyze(ctx):
    with pytest.raises(OperationError, match="analyze"):
        ctx.create_index(columns=["id"], analyze=True)


def test_async_twins():
    async def run():
        memframe = MemFrame(
            connection_type="local",
            connection_params={"db_path": ":memory:"},
        renderer="pandas")
        await memframe.aconnect()
        try:
            ctx = await memframe.aupload_df(
                pd.DataFrame({"id": [1, 2]}), filename="indexes_async"
            )
            created = await ctx.acreate_index(columns=["id"], name="idx_async")
            assert created["name"] == "idx_async"
            assert any(
                row["name"] == "idx_async" for row in await ctx.alist_indexes()
            )
            caps = await ctx.aindex_capabilities()
            assert caps["backend"] == "duckdb"
            await ctx.aclear_cache()
            assert (await ctx.adrop_index("idx_async"))["dropped"] is True
        finally:
            await memframe.aclose()

    asyncio.run(run())
