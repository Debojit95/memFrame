"""Dataset-bound run_sql tests (DuckDB)."""

import asyncio

import pandas as pd
import pytest

from memframe.client import MemFrame
from memframe.exceptions import OperationError


@pytest.fixture
def ctx():
    memframe = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
    renderer="pandas")
    memframe.connect()
    try:
        yield memframe.upload_df(
            pd.DataFrame(
                {
                    "id": [1, 2, 3],
                    "name": ["a", "b", "c"],
                    "score": [10, 20, 30],
                }
            ),
            filename="run_sql",
        )
    finally:
        memframe.close()


def _wrapper(ctx):
    ctx._lazy_init_wrappers()
    return next(w for w in ctx._wrappers if w.__class__.__name__ == "SqlWrapper")


def test_scalar(ctx):
    assert ctx.run_sql("SELECT count(*) FROM {table}") == 3


def test_list(ctx):
    assert ctx.run_sql("SELECT id FROM {table} ORDER BY id") == [1, 2, 3]


def test_one_column_empty_list(ctx):
    assert (
        ctx.run_sql("SELECT id FROM {table} WHERE 1 = 0", shape="list") == []
    )


def test_dataframe(ctx):
    result = ctx.run_sql("SELECT id, name FROM {table} ORDER BY id")
    assert list(result.columns) == ["id", "name"]
    assert list(result["id"]) == [1, 2, 3]


def test_one_row_dataframe(ctx):
    result = ctx.run_sql("SELECT * FROM {table} ORDER BY id LIMIT 1")
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 1


def test_empty_dataframe(ctx):
    result = ctx.run_sql("SELECT id, name FROM {table} WHERE 1 = 0")
    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["id", "name"]
    assert result.empty


def test_table_placeholder_inside_literal_is_untouched(ctx):
    assert ctx.run_sql("SELECT '{table}' AS s") == "{table}"


def test_table_placeholder_replaces_every_occurrence(ctx):
    result = ctx.run_sql(
        "SELECT count(*) FROM {table} a JOIN {table} b ON a.id = b.id"
    )
    assert result == 3


def test_params(ctx):
    assert (
        ctx.run_sql("SELECT name FROM {table} WHERE id = ?", params=(2,))
        == "b"
    )


def test_shape_df(ctx):
    result = ctx.run_sql("SELECT count(*) FROM {table}", shape="df")
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 1


def test_shape_scalar_rejects_multiple_rows(ctx):
    with pytest.raises(OperationError, match="one row and one column"):
        ctx.run_sql("SELECT id FROM {table} ORDER BY id", shape="scalar")


def test_shape_list_rejects_multiple_columns(ctx):
    with pytest.raises(OperationError, match="one column"):
        ctx.run_sql("SELECT id, name FROM {table}", shape="list")


def test_cache_hit(ctx):
    wrapper = _wrapper(ctx)
    first = asyncio.run(wrapper.arun_sql("SELECT count(*) FROM {table}"))
    second = asyncio.run(wrapper.arun_sql("SELECT count(*) FROM {table}"))

    assert first["_cache"]["from_cache"] is False
    assert second["_cache"]["from_cache"] is True
    assert second["result"] == 3


def test_refresh_forces_execution(ctx):
    wrapper = _wrapper(ctx)
    asyncio.run(wrapper.arun_sql("SELECT count(*) FROM {table}"))
    refreshed = asyncio.run(
        wrapper.arun_sql("SELECT count(*) FROM {table}", refresh=True)
    )
    assert refreshed["_cache"]["from_cache"] is False


def test_write_requires_opt_in(ctx):
    with pytest.raises(OperationError, match="allow_write"):
        ctx.run_sql("DELETE FROM {table}")


def test_write_with_opt_in_and_cache_invalidation(ctx):
    ctx.run_sql("SELECT count(*) FROM {table}")  # warm a cache entry
    ctx.run_sql("DELETE FROM {table} WHERE id = 1", allow_write=True)
    assert ctx.run_sql("SELECT count(*) FROM {table}") == 2


def test_multiple_statements_are_rejected(ctx):
    with pytest.raises(OperationError, match="one SQL statement"):
        ctx.run_sql("SELECT 1; SELECT 2")


def test_trailing_semicolon_is_allowed(ctx):
    assert ctx.run_sql("SELECT count(*) FROM {table};") == 3


def test_read_only_with_cte(ctx):
    assert ctx.run_sql("WITH x AS (SELECT 1 AS n) SELECT n FROM x") == 1


def test_root_scalar():
    memframe = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
    renderer="pandas")
    memframe.connect()
    try:
        assert memframe.run_sql("SELECT 1") == 1
    finally:
        memframe.close()


def test_root_dataframe():
    memframe = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
    renderer="pandas")
    memframe.connect()
    try:
        result = memframe.run_sql("SELECT 1 AS a, 2 AS b")
        assert list(result.columns) == ["a", "b"]
        assert list(result.iloc[0]) == [1, 2]
    finally:
        memframe.close()


def test_root_cache_hit_and_clear():
    memframe = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
    renderer="pandas")
    memframe.connect()
    try:
        memframe._lazy_init_wrappers()
        wrapper = next(
            w for w in memframe._wrappers if w.__class__.__name__ == "SqlWrapper"
        )
        first = asyncio.run(wrapper.arun_sql("SELECT 1"))
        second = asyncio.run(wrapper.arun_sql("SELECT 1"))
        assert first["_cache"]["from_cache"] is False
        assert second["_cache"]["from_cache"] is True

        memframe.clear_sql_cache()
        third = asyncio.run(wrapper.arun_sql("SELECT 1"))
        assert third["_cache"]["from_cache"] is False
    finally:
        memframe.close()


def test_root_clear_cache_falls_back_to_sql_scope():
    memframe = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
    renderer="pandas")
    memframe.connect()
    try:
        memframe._lazy_init_wrappers()
        wrapper = next(
            w for w in memframe._wrappers if w.__class__.__name__ == "SqlWrapper"
        )
        asyncio.run(wrapper.arun_sql("SELECT 1"))
        memframe.clear_cache()
        refreshed = asyncio.run(wrapper.arun_sql("SELECT 1"))
        assert refreshed["_cache"]["from_cache"] is False
    finally:
        memframe.close()


def test_root_rejects_table_placeholder():
    memframe = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
    renderer="pandas")
    memframe.connect()
    try:
        with pytest.raises(OperationError, match="does not bind"):
            memframe.run_sql("SELECT count(*) FROM {table}")
    finally:
        memframe.close()


def test_root_refresh():
    memframe = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
    renderer="pandas")
    memframe.connect()
    try:
        memframe._lazy_init_wrappers()
        wrapper = next(
            w for w in memframe._wrappers if w.__class__.__name__ == "SqlWrapper"
        )
        asyncio.run(wrapper.arun_sql("SELECT 1"))
        refreshed = asyncio.run(wrapper.arun_sql("SELECT 1", refresh=True))
        assert refreshed["_cache"]["from_cache"] is False
    finally:
        memframe.close()


def test_async_twin():
    async def run():
        memframe = MemFrame(
            connection_type="local",
            connection_params={"db_path": ":memory:"},
        renderer="pandas")
        await memframe.aconnect()
        try:
            ctx = await memframe.aupload_df(
                pd.DataFrame({"id": [1, 2]}), filename="run_sql_async"
            )
            assert await ctx.arun_sql("SELECT count(*) FROM {table}") == 2
            assert await ctx.arun_sql(
                "SELECT id FROM {table} ORDER BY id"
            ) == [1, 2]
            await ctx.aclear_cache()
        finally:
            await memframe.aclose()

    asyncio.run(run())


def test_root_async_twin():
    async def run():
        memframe = MemFrame(
            connection_type="local",
            connection_params={"db_path": ":memory:"},
        renderer="pandas")
        await memframe.aconnect()
        try:
            assert await memframe.arun_sql("SELECT 1") == 1
            await memframe.aclear_sql_cache()
        finally:
            await memframe.aclose()

    asyncio.run(run())


def _root_cache_flags(init_deep, calls):
    memframe = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
        deep_cache=init_deep,
    renderer="pandas")
    memframe.connect()
    try:
        memframe._lazy_init_wrappers()
        wrapper = next(
            w for w in memframe._wrappers if w.__class__.__name__ == "SqlWrapper"
        )
        flags = []
        for call in calls:
            result = asyncio.run(wrapper.arun_sql("SELECT 1", **call))
            flags.append(result["_cache"]["from_cache"])
        return flags
    finally:
        memframe.close()


def test_deep_cache_override_init_true():
    flags = _root_cache_flags(
        True,
        [
            {},
            {},
            {"deep_cache": False},
            {"deep_cache": False},
            {"deep_cache": True},
            {"deep_cache": True},
        ],
    )
    assert flags == [False, True, False, False, True, True]


def test_deep_cache_force_true_init_false():
    flags = _root_cache_flags(
        False,
        [{}, {}, {"deep_cache": True}, {"deep_cache": True}],
    )
    assert flags == [False, False, False, True]


def test_deep_cache_init_none():
    flags = _root_cache_flags(
        None,
        [{}, {}, {"deep_cache": False}, {"deep_cache": False}],
    )
    assert flags == [False, True, False, False]


def test_deep_cache_override_on_context():
    memframe = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
        deep_cache=True,
    renderer="pandas")
    memframe.connect()
    try:
        ctx = memframe.upload_df(
            pd.DataFrame({"id": [1, 2, 3]}), filename="run_sql_cache"
        )
        ctx._lazy_init_wrappers()
        wrapper = next(
            w for w in ctx._wrappers if w.__class__.__name__ == "SqlWrapper"
        )
        flags = []
        for call in (
            {},
            {},
            {"deep_cache": False},
            {"deep_cache": False},
            {"deep_cache": True},
        ):
            result = asyncio.run(
                wrapper.arun_sql("SELECT count(*) FROM {table}", **call)
            )
            flags.append(result["_cache"]["from_cache"])
        assert flags == [False, True, False, False, True]
    finally:
        memframe.close()
