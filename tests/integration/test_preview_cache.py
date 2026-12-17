import asyncio
import uuid

from memframe import MemFrame
from memframe.wrappers.analytix.groupby_stats import GroupByStatsWrapper
from memframe.wrappers.analytix.sorting import SortingWrapper


def _connect(backend_config, preview_rows, tmp_path):
    params = dict(backend_config.get("params", {}))
    if backend_config["backend"] == "duckdb":
        params = {"db_path": str(tmp_path / "preview_cache.duckdb")}
    mf = MemFrame(
        connection_type=backend_config["connection_type"],
        connection_params=params,
        deep_cache=True,
        preview_rows=preview_rows,
    renderer="pandas")
    asyncio.run(mf.aconnect())
    return mf


def test_sorting_ref_cache_survives_preview_change(backend_config, sample_df, tmp_path):
    filename = f"preview_sort_{uuid.uuid4().hex[:6]}"

    mf = _connect(backend_config, 2, tmp_path)
    try:
        ctx = asyncio.run(mf.aupload_df(sample_df, filename=filename))
        data_id = ctx._data_id
        first = SortingWrapper(ctx).sort_values(by="a", ascending=False)
        assert first["cache_kind"] == "ref"
        assert len(first["result"]) == 2
    finally:
        asyncio.run(mf.aclose())

    mf = _connect(backend_config, None, tmp_path)
    try:
        ctx = mf.set_active(data_id)
        second = SortingWrapper(ctx).sort_values(by="a", ascending=False)
        assert second["result_metadata"]["from_cache"] is True
        assert len(second["result"]) == len(sample_df)
        result = second["result"].to_pandas() if hasattr(second["result"], "to_pandas") else second["result"]
        assert result["a"].iloc[0] == max(sample_df["a"])
        asyncio.run(mf.adelete_table(data_id=data_id))
    finally:
        asyncio.run(mf.aclose())


def test_groupby_preview_cache_survives_preview_change(backend_config, sample_df, tmp_path):
    filename = f"preview_groupby_{uuid.uuid4().hex[:6]}"

    mf = _connect(backend_config, 1, tmp_path)
    try:
        ctx = asyncio.run(mf.aupload_df(sample_df, filename=filename))
        data_id = ctx._data_id
        first = GroupByStatsWrapper(ctx).groupby("cat").agg({"a": ["sum"]})
        assert first["cache_kind"] == "ref"
        assert len(first["result"]) == 1
    finally:
        asyncio.run(mf.aclose())

    mf = _connect(backend_config, None, tmp_path)
    try:
        ctx = mf.set_active(data_id)
        second = GroupByStatsWrapper(ctx).groupby("cat").agg({"a": ["sum"]})
        assert second["result_metadata"]["from_cache"] is True
        assert len(second["result"]) == 2
        asyncio.run(mf.adelete_table(data_id=data_id))
    finally:
        asyncio.run(mf.aclose())
