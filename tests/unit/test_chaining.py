"""Lazy operation chaining over the existing engines (DuckDB)."""

import asyncio

import pandas as pd
import pytest

from memframe import MemFrame
from memframe.db_manager.context import ContextManager
from memframe.exceptions import OperationError


@pytest.fixture
def mf():
    instance = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
        renderer="pandas",
    )
    asyncio.run(instance.aconnect())
    try:
        yield instance
    finally:
        asyncio.run(instance.aclose())


@pytest.fixture
def ctx(mf):
    return mf.upload_df(
        pd.DataFrame(
            {
                "id": [1, 2, 3, 4, 5],
                "grp": ["a", "b", "a", "b", "a"],
                "score": [10.0, None, 30.0, 40.0, 50.0],
            }
        ),
        filename="chain_source",
    )


@pytest.fixture
def rich_ctx(mf):
    return mf.upload_df(
        pd.DataFrame(
            {
                "id": [1, 2, 3, 4, 5, 6],
                "grp": ["a", "b", "a", "b", "a", "b"],
                "score": [10.0, None, 30.0, 40.0, 50.0, 20.0],
                "ts": pd.to_datetime(
                    [
                        "2024-01-01", "2024-01-02", "2024-01-03",
                        "2024-01-04", "2024-01-05", "2024-01-06",
                    ]
                ),
            }
        ),
        filename="chain_rich",
    )


def _chain_tables(mf):
    return asyncio.run(
        mf._backend.fetch(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'memframe_cache' AND table_name LIKE 'chain_%'"
        )
    )


def _cache_rows(mf, data_id):
    return asyncio.run(
        mf._backend.fetchval(
            f"SELECT COUNT(*) FROM {mf._backend.cache_registry_table} "
            f"WHERE data_id = {mf._placeholder(1)}",
            data_id,
        )
    )


def _snapshot_rows(mf):
    table = (
        f"{mf._backend.registry_schema}.memframe_chain_snapshots"
    )
    try:
        return asyncio.run(
            mf._backend.fetch(
                f"SELECT root_key, path_key FROM {table}"
            )
        )
    except Exception:
        return []


def _snapshot_tables(mf):
    return asyncio.run(
        mf._backend.fetch(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'memframe_cache' "
            "AND table_name LIKE 'mfsnap_%'"
        )
    )


def test_filter_head_mean(ctx):
    result = ctx.chain().filter("score >= 30").head(2).mean("score").run()
    assert result == pytest.approx(35.0)
    source = ctx.head(10)
    assert source["score"].tolist()[:1] == [10.0]
    assert "cleaned_score_mean_filled" not in source.columns


def test_derived_column_is_isolated(ctx):
    result = ctx.chain().fillna("score", method="mean").head(5).run()
    assert "cleaned_score_mean_filled" in result.columns
    assert result["cleaned_score_mean_filled"].tolist() == [
        10.0, 32.5, 30.0, 40.0, 50.0,
    ]
    source = ctx.head(10)
    assert "cleaned_score_mean_filled" not in source.columns
    assert pd.isna(source.loc[1, "score"])


def test_dropna_sort_head_and_projections(ctx):
    sorted_rows = ctx.chain().dropna().sort_values("score", ascending=False).head(2).run()
    assert sorted_rows["score"].tolist() == [50.0, 40.0]

    numeric = ctx.chain().select_dtypes(include=["numeric"]).head(1).run()
    assert list(numeric.columns) == ["id", "score"]

    dropped = ctx.chain().drop(axis=1, columns=["grp"]).head(1).run()
    assert list(dropped.columns) == ["id", "score"]

    projected = ctx.chain().get(["id", "missing"]).head(2).run()
    assert list(projected.columns) == ["id", "missing"]
    assert projected["missing"].tolist() == [None, None]


def test_sort_and_head_as_final_nodes(ctx):
    sorted_rows = ctx.chain().sort_values("score", ascending=True).run()
    assert sorted_rows["score"].iloc[:4].tolist() == [10.0, 30.0, 40.0, 50.0]
    assert pd.isna(sorted_rows["score"].iloc[4])
    preview = ctx.chain().head(2).run()
    assert preview["id"].tolist() == [1, 2]


def test_branch_execution_and_cleanup(mf, ctx):
    tables_before = asyncio.run(mf.alist_tables())
    source_cache_before = _cache_rows(mf, ctx._data_id)

    base = ctx.chain().filter("score >= 30")
    left = base.head(1).run()
    right = base.tail(1).run()
    assert left["score"].tolist() == [30.0]
    assert right["score"].tolist() == [50.0]

    assert asyncio.run(mf.alist_tables()) == tables_before
    assert _cache_rows(mf, ctx._data_id) == source_cache_before
    assert _chain_tables(mf) == []


def test_non_table_intermediate_raises_and_cleans_up(mf, ctx):
    tables_before = asyncio.run(mf.alist_tables())
    with pytest.raises(OperationError):
        ctx.chain().mean("score").head(2).run()
    assert asyncio.run(mf.alist_tables()) == tables_before
    assert _chain_tables(mf) == []


def test_async_execution_and_unknown_attribute(ctx):
    async def run():
        return await ctx.chain().filter("score >= 30").tail(2).mean("score").arun()

    # mean of [40, 50]
    assert asyncio.run(run()) == pytest.approx(45.0)
    with pytest.raises(AttributeError):
        ctx.chain().not_a_method
    with pytest.raises(ValueError):
        ctx.chain().groupby()
    with pytest.raises(AttributeError):
        ctx.chain().groupby("grp").not_a_method


def test_groupby_aggregate_builder_and_map_feature(rich_ctx):
    grouped = rich_ctx.chain().groupby("grp").sum("score").head(1).run()
    assert grouped["grp"].tolist() == ["a"]
    assert grouped["score_sum"].iloc[0] == pytest.approx(90.0)

    mapped = (
        rich_ctx.chain()
        .groupby("grp")
        .mean("score", map_feature=True)
        .head(2)
        .run()
    )
    assert "score_mean" in mapped.columns
    assert "score_mean" not in rich_ctx.head(10).columns

    cumulative = (
        rich_ctx.chain()
        .groupby("grp")
        .cumsum("score", order_col="id")
        .head(2)
        .run()
    )
    assert "cum_score_sum_by_grp_order_by_id" in cumulative.columns

    rolling = (
        rich_ctx.chain()
        .groupby("grp")
        .rolling(2, order_by="id")
        .mean("score")
        .head(2)
        .run()
    )
    assert "score_rolling_mean_w2_by_grp" in rolling.columns

    filled = (
        rich_ctx.chain()
        .groupby("grp")
        .fillna("score", method="mean")
        .head(2)
        .run()
    )
    assert "cleaned_score_mean_filled" in filled.columns


def test_dt_namespace_chain(rich_ctx):
    result = rich_ctx.chain().dt.year("ts").mean("dt_ts_year").run()
    assert result == pytest.approx(2024.0)
    assert "dt_ts_year" not in rich_ctx.head(10).columns


def test_sample_and_asof_as_intermediates(rich_ctx):
    sampled_mean = rich_ctx.chain().sample(n=2, random_state=1).mean("id").run()
    assert 1.0 <= sampled_mean <= 6.0

    asof_rows = (
        rich_ctx.chain()
        .asof(where=["2024-01-02", "2024-01-05"], on="ts", subset=["score"])
        .head(2)
        .run()
    )
    assert len(asof_rows) == 2
    assert asof_rows["score"].tolist() == [10.0, 50.0]


def test_merge_and_concat_with_chain_inputs(mf, rich_ctx):
    right = mf.upload_df(
        pd.DataFrame({"grp": ["a", "b"], "w": [1, 2]}),
        filename="chain_right",
    )
    tables_before = asyncio.run(mf.alist_tables())
    cache_before = _cache_rows(mf, rich_ctx._data_id)

    merged = (
        rich_ctx.chain()
        .head(3)
        .merge(right.chain().head(2), on="grp")
        .head(5)
        .run()
    )
    assert len(merged) == 3
    assert "w" in merged.columns

    intermediate = (
        rich_ctx.chain()
        .filter("score >= 20")
        .merge(right, on="grp")
        .head(2)
        .run()
    )
    assert len(intermediate) == 2 and "w" in intermediate.columns

    combined = (
        rich_ctx.chain()
        .head(2)
        .concat([right.chain().head(2)], axis=0)
        .head(2)
        .run()
    )
    assert len(combined) == 2 and "w" in combined.columns

    assert asyncio.run(mf.alist_tables()) == tables_before
    assert _cache_rows(mf, rich_ctx._data_id) == cache_before
    assert _chain_tables(mf) == []


def test_collect_returns_persistent_dataset(mf, ctx):
    tables_before = asyncio.run(mf.alist_tables())
    source_cache_before = _cache_rows(mf, ctx._data_id)

    collected = ctx.chain().filter("score >= 30").head(2).collect()
    assert isinstance(collected, ContextManager)
    assert collected._data_id != ctx._data_id
    assert collected.head(5)["score"].tolist() == [30.0, 40.0]
    assert any(
        table["data_id"] == collected._data_id
        for table in asyncio.run(mf.alist_tables())
    )
    assert _cache_rows(mf, ctx._data_id) == source_cache_before
    assert _chain_tables(mf) == []
    assert ctx.shape[0] == 5

    asyncio.run(mf.adelete_table(data_id=collected._data_id))
    assert asyncio.run(mf.alist_tables()) == tables_before


def test_collect_non_table_raises_and_cleans_up(mf, ctx):
    tables_before = asyncio.run(mf.alist_tables())
    with pytest.raises(OperationError):
        ctx.chain().mean("score").collect()
    assert asyncio.run(mf.alist_tables()) == tables_before
    assert _chain_tables(mf) == []


def test_run_many_shares_prefix_and_cleans_up(mf, ctx, monkeypatch):
    from memframe.chaining.executor import ChainExecutor

    calls = {"filter": 0}
    original = ChainExecutor._materialize_filter

    async def counted(self, *args, **kwargs):
        calls["filter"] += 1
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(ChainExecutor, "_materialize_filter", counted)
    tables_before = asyncio.run(mf.alist_tables())
    source_cache_before = _cache_rows(mf, ctx._data_id)

    base = ctx.chain().filter("score >= 30")
    left = base.head(1).mean("score")
    right = base.tail(1).mean("score")
    results = left.run_many(right)

    assert results[0] == pytest.approx(30.0)
    assert results[1] == pytest.approx(50.0)
    assert calls["filter"] == 1
    assert asyncio.run(mf.alist_tables()) == tables_before
    assert _cache_rows(mf, ctx._data_id) == source_cache_before
    assert _chain_tables(mf) == []


def test_run_many_isolates_mutating_branches(mf, ctx):
    base = ctx.chain().filter("id >= 1")
    mutated = base.fillna("score", method="constant", value=999).head(3)
    plain = base.head(3)

    mutated_out, plain_out = mutated.run_many(plain)
    assert "cleaned_score_constant_filled_999" in mutated_out.columns
    assert "cleaned_score_constant_filled_999" not in plain_out.columns
    assert pd.isna(plain_out.loc[1, "score"])
    assert "cleaned_score_constant_filled_999" not in ctx.head(10).columns
    assert _chain_tables(mf) == []


def test_run_many_requires_same_graph(mf, ctx):
    other = mf.upload_df(
        pd.DataFrame({"id": [1, 2], "score": [1.0, 2.0]}),
        filename="chain_other",
    )
    with pytest.raises(OperationError):
        ctx.chain().head(1).run_many(other.chain().head(1))


def test_chain_snapshots_reuse_across_runs_and_invalidate(mf, ctx, monkeypatch):
    from memframe.chaining.executor import ChainExecutor

    calls = {"filter": 0, "head": 0}
    orig_filter = ChainExecutor._materialize_filter
    orig_limit = ChainExecutor._materialize_limit

    async def counted_filter(self, *args, **kwargs):
        calls["filter"] += 1
        return await orig_filter(self, *args, **kwargs)

    async def counted_limit(self, *args, **kwargs):
        calls["head"] += 1
        return await orig_limit(self, *args, **kwargs)

    monkeypatch.setattr(ChainExecutor, "_materialize_filter", counted_filter)
    monkeypatch.setattr(ChainExecutor, "_materialize_limit", counted_limit)

    source_cache_before = _cache_rows(mf, ctx._data_id)
    chain = ctx.chain().filter("score >= 30").head(2).mean("score")
    assert chain.run() == pytest.approx(35.0)
    assert calls == {"filter": 1, "head": 1}
    assert _snapshot_rows(mf)
    assert _snapshot_tables(mf)
    assert _cache_rows(mf, ctx._data_id) == source_cache_before

    assert chain.run() == pytest.approx(35.0)
    assert calls == {"filter": 1, "head": 1}

    # Source mutation changes fingerprint/epoch -> stale snapshots miss.
    ctx.add("score", 5)
    assert chain.run() == pytest.approx(35.0)
    assert calls == {"filter": 2, "head": 2}


def test_chain_snapshots_share_prefix_across_separate_runs(mf, ctx, monkeypatch):
    from memframe.chaining.executor import ChainExecutor

    calls = {"filter": 0}
    original = ChainExecutor._materialize_filter

    async def counted(self, *args, **kwargs):
        calls["filter"] += 1
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(ChainExecutor, "_materialize_filter", counted)
    base = ctx.chain().filter("score >= 30")
    left = base.head(1).mean("score")
    right = base.tail(1).mean("score")

    assert left.run() == pytest.approx(30.0)
    assert right.run() == pytest.approx(50.0)
    assert calls["filter"] == 1


def test_chain_snapshot_clear_and_source_delete_cleanup(mf, ctx):
    base = ctx.chain().filter("score >= 30").head(1)
    assert base.run()["id"].tolist() == [3]
    assert _snapshot_rows(mf) and _snapshot_tables(mf)

    base.clear_cache()
    assert _snapshot_rows(mf) == []
    assert _snapshot_tables(mf) == []

    base.run()
    assert _snapshot_rows(mf) and _snapshot_tables(mf)
    asyncio.run(mf.adelete_table(data_id=ctx._data_id))
    assert _snapshot_rows(mf) == []
    assert _snapshot_tables(mf) == []


def test_chain_snapshot_cleanup_on_source_cache_clear(mf, ctx):
    ctx.chain().filter("score >= 30").head(1).run()
    assert _snapshot_rows(mf) and _snapshot_tables(mf)
    asyncio.run(mf._aclear_cache(ctx._data_id))
    assert _snapshot_rows(mf) == []
    assert _snapshot_tables(mf) == []


def test_chain_assign_arithmetic_and_follow_on_filter(mf, ctx):
    result = (
        ctx.chain()
        .assign("double", "mul", "score", 2)
        .filter("double >= 40")
        .head(2)
        .run()
    )
    assert list(result.columns) == ["id", "grp", "score", "double"]
    assert result["double"].tolist() == [60.0, 80.0, 100.0][: len(result)]
    preview = ctx.chain().assign("double", "mul", "score", 2).run()
    assert "double" in preview.columns
    assert "double" not in ctx.head(10).columns
    assert pd.isna(ctx.head(10).loc[1, "score"])


def test_chain_assign_cleaning_and_validation(mf, ctx):
    result = (
        ctx.chain()
        .assign("filled", "fillna", "score", method="mean")
        .head(5)
        .run()
    )
    assert "filled" in result.columns
    assert "cleaned_score_mean_filled" not in result.columns
    assert result["filled"].tolist() == [10.0, 32.5, 30.0, 40.0, 50.0]
    assert "filled" not in ctx.head(10).columns

    with pytest.raises(OperationError):
        ctx.chain().assign("x", "dropna").run()
    with pytest.raises(OperationError):
        ctx.chain().assign("_mf_idx", "mul", "score", 2).run()
    assert "x" not in ctx.head(10).columns
    assert _chain_tables(mf) == []


def test_chain_assign_async(ctx):
    async def run():
        return await (
            ctx.chain()
            .assign("double", "mul", "score", 2)
            .head(2)
            .arun()
        )

    result = asyncio.run(run())
    assert result["double"].iloc[0] == 20.0
    assert pd.isna(result["double"].iloc[1])


def test_read_only_chain_skips_source_snapshot(mf, ctx, monkeypatch):
    calls = {"clone": 0}
    uploader_cls = type(mf._uploader)
    original = uploader_cls._aupload_context

    async def counted(self, *args, **kwargs):
        calls["clone"] += 1
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(uploader_cls, "_aupload_context", counted)

    result = ctx.chain().filter("score >= 30").head(2).mean("score").run()
    assert result == pytest.approx(35.0)
    assert calls["clone"] == 0

    ctx.chain().fillna("score", method="mean").head(1).run()
    assert calls["clone"] == 1
    assert "cleaned_score_mean_filled" not in ctx.head(10).columns


def test_filter_create_flag_is_treated_as_mutating(mf, ctx, monkeypatch):
    calls = {"clone": 0}
    uploader_cls = type(mf._uploader)
    original = uploader_cls._aupload_context

    async def counted(self, *args, **kwargs):
        calls["clone"] += 1
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(uploader_cls, "_aupload_context", counted)
    preview = ctx.chain().filter("score >= 30", create_flag=True).head(2).run()
    assert calls["clone"] == 1
    assert "filter_flag_score_gte_30" in preview.columns
    assert "filter_flag_score_gte_30" not in ctx.head(10).columns
