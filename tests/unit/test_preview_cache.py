import asyncio

import pandas as pd

from memframe import MemFrame
from memframe.core.table import TableData
from memframe.cache import record_call
from memframe.wrappers.analytix.groupby_stats import GroupByStatsWrapper
from memframe.wrappers.analytix.sorting import SortingWrapper


def _frame():
    return pd.DataFrame(
        {
            "g": [f"g{i % 5}" for i in range(20)],
            "v": [None if i % 4 == 0 else float(i) for i in range(20)],
            "x": list(range(20)),
        }
    )


def _open(path, preview_rows):
    mf = MemFrame(
        connection_type="local",
        connection_params={"db_path": str(path)},
        deep_cache=True,
        preview_rows=preview_rows,
    renderer="pandas")
    asyncio.run(mf.aconnect())
    return mf


def _cache_kind(mf, data_id):
    return asyncio.run(
        mf._backend.fetchval(
            f"SELECT cache_kind FROM {mf._backend.cache_registry_table} "
            f"WHERE data_id = {mf._backend.placeholder(1)} "
            "AND operation_type = 'method_call' "
            "ORDER BY opidx DESC LIMIT 1",
            data_id,
        )
    )


def _base_count(mf, data_id):
    return asyncio.run(
        mf._backend.fetchval(
            f'SELECT COUNT(*) FROM memframe_upload."{data_id}__base"'
        )
    )


def test_fillna_preview_is_view_only_across_reconnect(tmp_path):
    db = tmp_path / "preview_fillna.duckdb"
    mf = _open(db, 5)
    try:
        ctx = asyncio.run(mf.aupload_df(_frame(), filename="fillna_preview"))
        data_id = ctx._data_id

        first = ctx.fillna("v", method="mean")
        assert len(first) == 5
        assert _base_count(mf, data_id) == 20
        assert _cache_kind(mf, data_id) == "ref"

        filled = asyncio.run(
            mf._backend.fetchval(
                f'SELECT COUNT("cleaned_v_mean_filled") '
                f'FROM memframe_upload."{data_id}__base"'
            )
        )
        assert filled == 20
    finally:
        asyncio.run(mf.aclose())

    mf = _open(db, 2)
    try:
        ctx = mf.set_active(data_id)
        second = ctx.fillna("v", method="mean")
        assert len(second) == 2
        assert second.attrs["memframe_op"]["from_cache"] is True

        # Assignment adopts the full generated column, not the preview rows.
        ctx["filled_copy"] = second
        assert _base_count(mf, data_id) == 20
        copied = asyncio.run(
            mf._backend.fetchval(
                f'SELECT COUNT("filled_copy") FROM memframe_upload."{data_id}__base"'
            )
        )
        assert copied == 20
    finally:
        asyncio.run(mf.aclose())

    mf = _open(db, None)
    try:
        ctx = mf.set_active(data_id)
        third = ctx.fillna("v", method="mean")
        assert len(third) == 20
        assert third.attrs["memframe_op"]["from_cache"] is True
    finally:
        asyncio.run(mf.aclose())


def test_groupby_actual_payload_is_sliced_on_hit(tmp_path):
    db = tmp_path / "preview_groupby_full.duckdb"
    mf = _open(db, None)
    try:
        ctx = asyncio.run(mf.aupload_df(_frame(), filename="groupby_preview"))
        data_id = ctx._data_id
        first = GroupByStatsWrapper(ctx).groupby("g").agg({"v": ["sum"]})
        assert first["cache_kind"] == "actual"
        assert len(first["result"].to_pandas()) == 5
    finally:
        asyncio.run(mf.aclose())

    mf = _open(db, 3)
    try:
        ctx = mf.set_active(data_id)
        second = GroupByStatsWrapper(ctx).groupby("g").agg({"v": ["sum"]})
        assert second["result_metadata"]["from_cache"] is True
        assert len(second["result"].to_pandas()) == 3
    finally:
        asyncio.run(mf.aclose())


def test_groupby_preview_uses_ref_so_larger_preview_works(tmp_path):
    db = tmp_path / "preview_groupby_ref.duckdb"
    mf = _open(db, 3)
    try:
        ctx = asyncio.run(mf.aupload_df(_frame(), filename="groupby_ref"))
        data_id = ctx._data_id
        first = GroupByStatsWrapper(ctx).groupby("g").agg({"v": ["sum"]})
        assert first["cache_kind"] == "ref"
        assert len(first["result"].to_pandas()) == 3
    finally:
        asyncio.run(mf.aclose())

    mf = _open(db, None)
    try:
        ctx = mf.set_active(data_id)
        second = GroupByStatsWrapper(ctx).groupby("g").agg({"v": ["sum"]})
        assert second["result_metadata"]["from_cache"] is True
        assert len(second["result"].to_pandas()) == 5
    finally:
        asyncio.run(mf.aclose())


def test_sorting_preview_uses_ref_so_larger_preview_works(tmp_path):
    db = tmp_path / "preview_sorting.duckdb"
    mf = _open(db, 3)
    try:
        ctx = asyncio.run(mf.aupload_df(_frame(), filename="sorting_preview"))
        data_id = ctx._data_id
        first = SortingWrapper(ctx).sort_values(by="x", ascending=False)
        assert first["cache_kind"] == "ref"
        assert len(first["result"].to_pandas()) == 3
    finally:
        asyncio.run(mf.aclose())

    mf = _open(db, None)
    try:
        ctx = mf.set_active(data_id)
        second = SortingWrapper(ctx).sort_values(by="x", ascending=False)
        assert second["result_metadata"]["from_cache"] is True
        assert len(second["result"].to_pandas()) == 20
        assert second["result"].to_pandas()["x"].iloc[0] == 19
    finally:
        asyncio.run(mf.aclose())


class _RawActualOps:
    def __init__(self, mf, data_id):
        self._memframe = mf
        self._data_id = data_id

    @record_call(deep_cache=True)
    async def do(self):
        return {
            "is_error": False,
            "cache_kind": "actual",
            "result": TableData.from_records([{"x": 1}, {"x": 2}], columns=["x"]),
        }


def test_unmarked_actual_is_not_preview_sliced(tmp_path):
    db = tmp_path / "preview_unmarked.duckdb"
    mf = _open(db, 1)
    try:
        ctx = asyncio.run(mf.aupload_df(_frame(), filename="unmarked"))
        ops = _RawActualOps(mf, ctx._data_id)
        first = asyncio.run(ops.do())
        second = asyncio.run(ops.do())
        assert second["result_metadata"]["from_cache"] is True
        assert len(first["result"].to_pandas()) == 2
        assert len(second["result"].to_pandas()) == 2
    finally:
        asyncio.run(mf.aclose())
