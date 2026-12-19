"""Chaining across every configured database backend."""

import asyncio

import pandas as pd
import pytest

from memframe.chaining.cache import _qtable
from memframe.exceptions import OperationError

pytestmark = pytest.mark.integration


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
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
    )


@pytest.fixture
def chain_data(connected_memframe):
    mf = connected_memframe
    created: list[str] = []

    def upload(frame: pd.DataFrame, filename: str):
        ctx = mf.upload_df(frame, filename=filename)
        created.append(ctx._data_id)
        return ctx

    try:
        yield mf, upload
    finally:
        for data_id in created:
            try:
                asyncio.run(mf.adelete_table(data_id=data_id))
            except Exception:
                pass


def _snapshot_count(mf) -> int:
    qtable = _qtable(mf._backend)
    try:
        return int(
            asyncio.run(
                mf._backend.fetchval(f"SELECT COUNT(*) FROM {qtable}")
            )
            or 0
        )
    except Exception:
        return 0


def test_chain_filter_head_mean(chain_data):
    mf, upload = chain_data
    ctx = upload(_frame(), "chain_filter")
    result = ctx.chain().filter("score >= 30").head(2).mean("score").run()
    assert result == pytest.approx(35.0)
    source = ctx.head(10)
    assert "cleaned_score_mean_filled" not in source.columns
    assert len(source) == 6


def test_chain_relation_materializers(chain_data):
    mf, upload = chain_data
    ctx = upload(_frame(), "chain_relations")

    sorted_rows = (
        ctx.chain()
        .dropna()
        .sort_values("score", ascending=False)
        .head(2)
        .run()
    )
    assert sorted_rows["score"].tolist() == [50.0, 40.0]

    numeric = ctx.chain().select_dtypes(include=["numeric"]).head(1).run()
    assert list(numeric.columns) == ["id", "score"]

    projected = ctx.chain().get(["id", "missing"]).head(2).run()
    assert list(projected.columns) == ["id", "missing"]
    assert projected["missing"].isna().all()

    assigned = (
        ctx.chain()
        .assign("double", "mul", "id", 2)
        .assign("filled", "fillna", "score", method="mean")
        .filter("double >= 6")
        .head(2)
        .run()
    )
    assert "double" in assigned.columns and "filled" in assigned.columns
    assert assigned["score"].tolist() == [30.0, 40.0]
    assert "double" not in ctx.head(10).columns

    grouped = (
        ctx.chain()
        .groupby("grp")
        .sum("score")
        .sort_values("grp")
        .head(1)
        .run()
    )
    assert grouped["grp"].tolist() == ["a"]
    assert grouped["score_sum"].iloc[0] == pytest.approx(90.0)


def test_chain_sample_and_asof_materializers(chain_data):
    mf, upload = chain_data
    ctx = upload(_frame(), "chain_sample_asof")

    sampled = ctx.chain().sample(n=2, random_state=1).mean("id").run()
    assert 1.0 <= sampled <= 6.0

    asof_rows = (
        ctx.chain()
        .asof(where=["2024-01-02", "2024-01-05"], on="ts", subset=["score"])
        .head(2)
        .run()
    )
    assert len(asof_rows) == 2
    assert asof_rows["score"].tolist() == [10.0, 50.0]
    assert asof_rows["ts"].iloc[0].strftime("%Y-%m-%d") == "2024-01-01"


def test_chain_merge_concat_and_cleanup(chain_data):
    mf, upload = chain_data
    ctx = upload(_frame(), "chain_merge_left")
    right = upload(
        pd.DataFrame({"grp": ["a", "b"], "w": [1, 2]}),
        "chain_merge_right",
    )
    tables_before = asyncio.run(mf.alist_tables())

    merged = (
        ctx.chain()
        .head(3)
        .merge(right.chain().head(2), on="grp")
        .head(5)
        .run()
    )
    assert len(merged) == 3 and "w" in merged.columns

    combined = (
        ctx.chain()
        .head(2)
        .concat([right.chain().head(2)], axis=0)
        .head(2)
        .run()
    )
    assert len(combined) == 2 and "w" in combined.columns
    assert {t["data_id"] for t in asyncio.run(mf.alist_tables())} == {
        t["data_id"] for t in tables_before
    }


def test_chain_snapshot_reuse_and_clear(chain_data, monkeypatch):
    from memframe.chaining.executor import ChainExecutor

    mf, upload = chain_data
    ctx = upload(_frame(), "chain_snapshot")
    calls = {"filter": 0}
    original = ChainExecutor._materialize_filter

    async def counted(self, *args, **kwargs):
        calls["filter"] += 1
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(ChainExecutor, "_materialize_filter", counted)
    chain = ctx.chain().filter("score >= 30").head(2).mean("score")
    first = chain.run()
    second = chain.run()
    assert first == pytest.approx(35.0)
    assert second == pytest.approx(35.0)
    assert calls["filter"] == 1
    assert _snapshot_count(mf) > 0

    chain.clear_cache()
    assert _snapshot_count(mf) == 0


def test_chain_invalid_intermediate_cleanup(chain_data):
    mf, upload = chain_data
    ctx = upload(_frame(), "chain_invalid")
    tables_before = asyncio.run(mf.alist_tables())
    with pytest.raises(OperationError):
        ctx.chain().mean("score").head(2).run()
    assert asyncio.run(mf.alist_tables()) == tables_before
