import asyncio
import uuid

import pandas as pd

from memframe import MemFrame


async def _collect(iterator):
    return [chunk async for chunk in iterator]


def _materialize(iterator):
    chunks = asyncio.run(_collect(iterator))
    return chunks, pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def test_chunked_cache_hits_return_iterators(backend_config, sample_df):
    mf = MemFrame(
        connection_type=backend_config["connection_type"],
        connection_params=dict(backend_config.get("params", {})),
        deep_cache=True,
    renderer="pandas")
    asyncio.run(mf.aconnect())
    try:
        ctx = mf.upload_df(
            sample_df, filename=f"chunk_cache_{uuid.uuid4().hex[:6]}"
        )
        data_id = ctx._data_id
        calls = [
            lambda: ctx.filter("a > 20", chunk_size=2),
            lambda: ctx.sort_values(by="a", ascending=False, chunk_size=2),
            lambda: ctx.select_dtypes(include="numeric", chunk_size=2),
            lambda: ctx.rank(columns="a", chunk_size=2),
            lambda: ctx.groupby_rank(groupby="cat", columns="a", chunk_size=2),
        ]
        for call in calls:
            first = call()
            assert hasattr(first, "__aiter__")
            first_chunks, first_df = _materialize(first)

            second = call()
            assert hasattr(second, "__aiter__")
            second_chunks, second_df = _materialize(second)

            assert first_chunks
            assert all(len(chunk) <= 2 for chunk in second_chunks)
            pd.testing.assert_frame_equal(first_df, second_df)

        asyncio.run(mf.adelete_table(data_id=data_id))
    finally:
        asyncio.run(mf.aclose())
