"""Assignment support for single-column cleaning operations."""

import asyncio
import json

import pandas as pd
import pytest

from memframe import MemFrame
from memframe.exceptions import OperationError
from memframe.wrappers.analytix.cleaning import CleaningWrapper


@pytest.fixture
def ctx():
    memframe = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
    renderer="pandas")
    asyncio.run(memframe.aconnect())
    frame = pd.DataFrame(
        {
            "num": [1.0, None, 3.0, 4.0, 100.0],
            "grp": ["a", "a", "b", "b", "a"],
            "cat": ["a", "b", "a", "c", "b"],
            "cat2": ["a", "b", "a", "c", "b"],
            "text": ["1", "2", "x", "4", "5"],
            "date_text": [
                "2024-01-01", "bad-date", "2024-03-01",
                "2024-04-01", "2024-05-01",
            ],
            "dt": pd.to_datetime(
                [
                    "2024-01-01", "2024-02-01", "2024-03-01",
                    "2024-04-01", "2024-05-01",
                ]
            ),
        }
    )
    try:
        yield memframe.upload_df(frame, filename="cleaning_assignment")
    finally:
        asyncio.run(memframe.aclose())


def _frame(ctx):
    return ctx.head(20)


def _entries(ctx, method):
    backend = ctx.memframe._backend
    return asyncio.run(
        backend.fetch(
            f"SELECT opidx, generated_cols, result_cols, assigned "
            f"FROM {backend.cache_registry_table} "
            f"WHERE data_id = {backend.placeholder(1)} "
            f"AND method_name = {backend.placeholder(2)} ORDER BY opidx",
            ctx._data_id, method,
        )
    )


@pytest.mark.parametrize(
    ("name", "run", "source"),
    [
        ("fillna", lambda c: c.fillna("num", method="mean"), "num"),
        ("interpolate", lambda c: c.interpolate("num"), "num"),
        (
            "replace",
            lambda c: c.replace(column="cat", to_replace="a", value="A"),
            "cat",
        ),
        ("clip", lambda c: c.clip("num", lower=0, upper=50), "num"),
        ("drop_outliers", lambda c: c.drop_outliers("num", z_thresh=1.5), "num"),
        (
            "map_values",
            lambda c: c.map_values("cat", {"a": "A", "b": "B"}),
            "cat",
        ),
        ("filter_valid", lambda c: c.filter_valid("cat", ["a", "b"]), "cat"),
        ("compress_rare", lambda c: c.compress_rare("cat", min_count=2), "cat"),
        ("fix_dates", lambda c: c.fix_dates("date_text"), "date_text"),
        (
            "clip_dates",
            lambda c: c.clip_dates(
                "dt", min_dt="2024-01-15", max_dt="2024-04-30"
            ),
            "dt",
        ),
    ],
)
def test_single_column_cleaning_assignment(ctx, name, run, source):
    result = run(ctx)
    ctx["target"] = result
    frame = _frame(ctx)

    assert "target" in frame.columns, name
    assert not [c for c in frame.columns if c.startswith("cleaned_")], name


def test_async_item_assignment_adopts_awaited_interpolate(ctx):
    async def run():
        ctx["score_interpolated"] = await ctx.ainterpolate(column="num")

    asyncio.run(run())
    frame = _frame(ctx)

    assert frame["score_interpolated"].tolist() == [1.0, 2.0, 3.0, 4.0, 100.0]
    assert "cleaned_num_interpolated" not in frame.columns


def test_cleaning_assignment_retargets_and_copies_cache(ctx):
    ctx["clean1"] = ctx.fillna("num")
    entries = _entries(ctx, "fillna")

    assert len(entries) == 1
    assert json.loads(entries[0][1]) == ["clean1"]
    assert json.loads(entries[0][2]) == ["clean1"]
    assert bool(entries[0][3]) is True

    ctx["clean2"] = ctx.fillna("num")
    entries = _entries(ctx, "fillna")

    assert len(entries) == 2
    assert json.loads(entries[1][1]) == ["clean2"]
    assert bool(entries[1][3]) is True
    expected = [1.0, 27.0, 3.0, 4.0, 100.0]
    assert _frame(ctx)["clean1"].tolist() == expected
    assert _frame(ctx)["clean2"].tolist() == expected

    response = asyncio.run(CleaningWrapper(ctx).afillna("num"))
    assert response["result_metadata"]["from_cache"] is True
    assert response["generated_cols"] == ["clean2"]
    assert response["_cache"]["assigned"] is True


def test_groupby_fillna_assignment_uses_target_name(ctx):
    ctx["filled"] = ctx.groupby("grp").fillna("num")
    frame = _frame(ctx)

    assert "filled" in frame.columns
    assert not [c for c in frame.columns if c.startswith("cleaned_")]
    assert frame["filled"].notna().all()


def test_groupby_fillna_cache_retargets_and_copies(ctx):
    ctx["f1"] = ctx.groupby("grp").fillna("num")
    entries = _entries(ctx, "groupby_fillna")

    assert len(entries) == 1
    assert json.loads(entries[0][1]) == ["f1"]
    assert json.loads(entries[0][2]) == ["f1"]
    assert bool(entries[0][3]) is True

    ctx["f2"] = ctx.groupby("grp").fillna("num")
    entries = _entries(ctx, "groupby_fillna")

    assert len(entries) == 2
    assert json.loads(entries[1][1]) == ["f2"]
    assert bool(entries[1][3]) is True
    assert _frame(ctx)["f1"].tolist() == _frame(ctx)["f2"].tolist()


def test_to_numeric_conversion_is_not_assignable(ctx):
    # to_numeric converts the source column in place; it does not generate a
    # new column, so there is nothing to adopt.
    with pytest.raises(OperationError, match="exactly one column"):
        ctx["x"] = ctx.to_numeric("text")

    assert "x" not in _frame(ctx).columns


def test_multi_column_replace_assignment_rolls_back(ctx):
    with pytest.raises(OperationError, match="exactly one column"):
        ctx["x"] = ctx.replace(
            column=["cat", "cat2"], to_replace="a", value="A"
        )

    frame = _frame(ctx)
    assert "x" not in frame.columns
    assert not [c for c in frame.columns if c.startswith("cleaned_")]
    assert "cat" in frame.columns
    assert "cat2" in frame.columns


@pytest.mark.parametrize(
    "run",
    [
        lambda c: c.dropna(),
        lambda c: c.drop(columns=["num"], axis=1),
        lambda c: c.drop_duplicates(),
        lambda c: c.isna(),
        lambda c: c.notna(),
        lambda c: c.duplicated(),
    ],
)
def test_table_level_cleaning_results_cannot_be_assigned(ctx, run):
    with pytest.raises(OperationError, match="active dataset|exactly one column"):
        ctx["x"] = run(ctx)

    assert "x" not in _frame(ctx).columns
