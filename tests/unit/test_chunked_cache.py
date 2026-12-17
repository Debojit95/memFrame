import asyncio
import json

import pandas as pd
import pytest

from memframe import MemFrame
from memframe.cache.cache_manager import CacheManager
from memframe.wrappers.analytix.filter import FilteringWrapper
from memframe.wrappers.analytix.reshape import ReshapingWrapper
from memframe.wrappers.analytix.selection import SelectionWrapper
from memframe.wrappers.analytix.sorting import SortingWrapper


def _frame():
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "value": [10.0, 20.0, 30.0, 40.0, 50.0],
            "category": ["a", "a", "b", "b", "a"],
        }
    )


@pytest.fixture
def chunk_ctx():
    mf = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
        deep_cache=True,
    renderer="pandas")
    asyncio.run(mf.aconnect())
    try:
        yield mf.upload_df(_frame(), filename="chunk_cache")
    finally:
        asyncio.run(mf.aclose())


async def _collect(iterator):
    return [chunk async for chunk in iterator]


def _materialize(iterator):
    chunks = asyncio.run(_collect(iterator))
    if not chunks:
        return [], pd.DataFrame()
    frames = [
        chunk.to_pandas() if hasattr(chunk, "to_pandas") else chunk
        for chunk in chunks
    ]
    return chunks, pd.concat(frames, ignore_index=True)


PUBLIC_CASES = [
    ("filter", lambda ctx: ctx.filter("value > 10", chunk_size=2)),
    (
        "sort",
        lambda ctx: ctx.sort_values(by="value", ascending=False, chunk_size=2),
    ),
    ("select_dtypes", lambda ctx: ctx.select_dtypes(include="numeric", chunk_size=2)),
    ("rank", lambda ctx: ctx.rank(columns="value", chunk_size=2)),
    (
        "groupby_rank",
        lambda ctx: ctx.groupby_rank(
            groupby="category", columns="value", chunk_size=2
        ),
    ),
]


@pytest.mark.parametrize("name, call", PUBLIC_CASES, ids=[c[0] for c in PUBLIC_CASES])
def test_cached_chunked_public_api_returns_iterators(chunk_ctx, name, call):
    first = call(chunk_ctx)
    assert hasattr(first, "__aiter__")
    first_chunks, first_df = _materialize(first)

    second = call(chunk_ctx)
    assert hasattr(second, "__aiter__")
    second_chunks, second_df = _materialize(second)

    assert first_chunks
    assert all(len(chunk) <= 2 for chunk in first_chunks)
    assert all(len(chunk) <= 2 for chunk in second_chunks)
    pd.testing.assert_frame_equal(first_df, second_df)


def test_cached_chunked_wrapper_envelope_is_streaming(chunk_ctx):
    wrapper = FilteringWrapper(chunk_ctx)
    first = asyncio.run(wrapper.afilter("value > 10", chunk_size=2))
    assert first.get("result") is None
    assert hasattr(first["iterator"], "__aiter__")
    assert not isinstance(first["iterator"], dict)
    _materialize(first["iterator"])

    second = asyncio.run(wrapper.afilter("value > 10", chunk_size=2))
    assert second["result"] is None
    assert hasattr(second["iterator"], "__aiter__")
    assert not isinstance(second["iterator"], dict)
    assert second["chunk_size"] == 2
    assert second["_cache"]["from_cache"] is True
    assert second["result_metadata"]["from_cache"] is True
    assert second["result_metadata"]["streaming"] is True


@pytest.mark.parametrize(
    "wrapper_cls, method, kwargs",
    [
        (SelectionWrapper, "aselect_dtypes", {"include": "numeric"}),
        (SortingWrapper, "asort_values", {"by": "value"}),
        (ReshapingWrapper, "arank", {"columns": "value"}),
        (
            ReshapingWrapper,
            "agroupby_rank",
            {"groupby": "category", "columns": "value"},
        ),
    ],
)
def test_cached_chunked_wrapper_returns_iterator_on_hit(
    chunk_ctx, wrapper_cls, method, kwargs
):
    wrapper = wrapper_cls(chunk_ctx)
    first = asyncio.run(getattr(wrapper, method)(chunk_size=2, **kwargs))
    first_chunks = asyncio.run(_collect(first["iterator"]))
    first_df = pd.concat(
        [chunk.to_pandas() if hasattr(chunk, "to_pandas") else chunk for chunk in first_chunks],
        ignore_index=True,
    )

    second = asyncio.run(getattr(wrapper, method)(chunk_size=2, **kwargs))
    assert second["result"] is None
    assert hasattr(second["iterator"], "__aiter__")
    assert second["_cache"]["from_cache"] is True
    second_chunks = asyncio.run(_collect(second["iterator"]))
    second_df = pd.concat(
        [chunk.to_pandas() if hasattr(chunk, "to_pandas") else chunk for chunk in second_chunks],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(first_df, second_df)


def test_cached_chunked_ignores_preview_rows():
    mf = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
        deep_cache=True,
        preview_rows=2,
    renderer="pandas")
    asyncio.run(mf.aconnect())
    try:
        ctx = mf.upload_df(_frame(), filename="chunk_preview")
        for call in (
            lambda: ctx.filter("value > 10", chunk_size=2),
            lambda: ctx.sort_values(by="value", chunk_size=2),
        ):
            first_chunks, first_df = _materialize(call())
            second_chunks, second_df = _materialize(call())
            assert len(first_df) > 2
            pd.testing.assert_frame_equal(first_df, second_df)
            assert all(len(chunk) <= 2 for chunk in first_chunks)
            assert all(len(chunk) <= 2 for chunk in second_chunks)
    finally:
        asyncio.run(mf.aclose())


def test_cached_chunked_polars_renderer():
    import polars as pl

    mf = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
        deep_cache=True,
        renderer="polars",
    )
    asyncio.run(mf.aconnect())
    try:
        ctx = mf.upload_df(_frame(), filename="chunk_polars")
        first = ctx.filter("value > 10", chunk_size=2)
        first_chunks = asyncio.run(_collect(first))
        second = ctx.filter("value > 10", chunk_size=2)
        second_chunks = asyncio.run(_collect(second))
        assert first_chunks and second_chunks
        assert all(isinstance(chunk, pl.DataFrame) for chunk in second_chunks)
        assert sum(len(chunk) for chunk in second_chunks) == sum(
            len(chunk) for chunk in first_chunks
        )
    finally:
        asyncio.run(mf.aclose())


def test_stale_serialized_iterator_is_stripped_on_hit():
    payload = {
        "class_name": "FilteringWrapper",
        "method_name": "filter",
        "_backend": None,
    }
    response = CacheManager()._make_hit_response(
        payload,
        pd.DataFrame({"a": [1]}),
        "t",
        "s",
        envelope=json.dumps({"iterator": {"__repr__": "stale"}, "new_columns": []}),
        kind="ref",
    )
    assert response["result"].equals(pd.DataFrame({"a": [1]}))
    assert "iterator" not in response
