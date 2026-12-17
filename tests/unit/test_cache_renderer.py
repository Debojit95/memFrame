import asyncio

import pandas as pd

from memframe import MemFrame
from memframe.cache.cache_manager import CacheManager
from memframe.core.table import TableData
from memframe.utils.render import InlineTable


def _open(renderer="inline"):
    mf = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
        deep_cache=True,
        renderer=renderer,
    )
    asyncio.run(mf.aconnect())
    return mf


def _upload(mf):
    return mf.memFrame(data={"a": [1, 2, 3], "b": ["x", "y", "z"]})


def _registry_count(mf, data_id):
    return asyncio.run(
        mf._backend.fetchval(
            f"SELECT COUNT(*) FROM {mf._backend.cache_registry_table} "
            f"WHERE data_id = {mf._backend.placeholder(1)} "
            "AND operation_type = 'method_call'",
            data_id,
        )
    )


def test_actual_payload_roundtrip_is_arrow_not_pandas():
    table = TableData.from_records(
        [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}],
        index=[10, 20],
        index_names=["row"],
    )
    fmt, data = CacheManager._encode_actual(table)
    assert fmt == "arrow"
    decoded = CacheManager._decode_actual(fmt, data)
    assert isinstance(decoded, TableData)
    assert decoded.index == ((10,), (20,))
    assert decoded.index_names == ("row",)
    assert decoded.to_pandas().equals(table.to_pandas())


def test_table_data_json_signature_hash_is_content_based():
    from memframe.cache.cache_manager import CacheManager

    m = CacheManager()
    t1 = TableData.from_records([{"a": 1}, {"a": 2}])
    t2 = TableData.from_records([{"a": 2}, {"a": 1}])
    assert m._signature((t1,)) == m._signature((t1,))
    assert m._signature((t1,)) != m._signature((t2,))


def test_pandas_content_hash_without_pandas_import_in_cache():
    h1 = CacheManager._content_hash(pd.DataFrame({"x": [1, 2]}))
    h2 = CacheManager._content_hash(pd.DataFrame({"x": [2, 1]}))
    assert isinstance(h1, str) and len(h1) == 64
    assert h1 != h2
    assert h1 == CacheManager._content_hash(pd.DataFrame({"x": [1, 2]}))


def test_cache_replay_materializes_for_active_renderer():
    mf = _open("pandas")
    try:
        ctx = _upload(mf)
        data_id = ctx._data_id
        first = ctx.sort_values(by="a")
        assert isinstance(first, pd.DataFrame)
        count = _registry_count(mf, data_id)

        mf.renderer = "inline"
        inline = ctx.sort_values(by="a")
        assert isinstance(inline, InlineTable)
        assert "| a | b |" in inline

        mf.renderer = "polars"
        import polars as pl

        polars_out = ctx.sort_values(by="a")
        assert isinstance(polars_out, pl.DataFrame)
        assert polars_out["a"].to_list() == [1, 2, 3]

        # Renderer changes must reuse the same neutral cache entry.
        assert _registry_count(mf, data_id) == count
    finally:
        asyncio.run(mf.aclose())


def test_chunked_cache_replay_uses_active_renderer():
    import polars as pl

    async def collect(iterator):
        return [chunk async for chunk in iterator]

    for renderer, expected_type in (
        ("inline", InlineTable),
        ("pandas", pd.DataFrame),
        ("polars", pl.DataFrame),
    ):
        mf = _open(renderer)
        try:
            ctx = _upload(mf)
            first = ctx.filter("a > 1", chunk_size=2)
            asyncio.run(collect(first))
            second = ctx.filter("a > 1", chunk_size=2)
            chunks = asyncio.run(collect(second))
            assert chunks
            assert all(isinstance(chunk, expected_type) for chunk in chunks)
        finally:
            asyncio.run(mf.aclose())


def test_inline_cache_path_never_calls_pandas_conversion(monkeypatch):
    mf = _open("inline")
    try:
        ctx = _upload(mf)
        ctx.head(1)  # warm metadata/cache path

        def boom(*args, **kwargs):
            raise AssertionError("pandas conversion must not run in inline cache path")

        monkeypatch.setattr(pd, "DataFrame", boom)
        monkeypatch.setattr(pd, "read_parquet", boom)

        first = ctx.filter("a > 1")
        second = ctx.filter("a > 1")
        assert isinstance(first, InlineTable)
        assert isinstance(second, InlineTable)
        assert "| a |" in second
    finally:
        asyncio.run(mf.aclose())


def test_inline_assignment_metadata_survives_cache_hit():
    mf = _open("inline")
    try:
        ctx = _upload(mf)
        ctx["twice"] = ctx.add("a", "a")
        out = ctx.head(3)
        assert isinstance(out, InlineTable)
        assert "twice" in out
    finally:
        asyncio.run(mf.aclose())
