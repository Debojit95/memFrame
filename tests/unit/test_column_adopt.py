"""Adopt a generated single column under an assigned name.

Phase 1 covers the assignment engine and the inspect module. Cache
retargeting is covered separately once the registry plumbing lands.
"""

import asyncio
import json

import pandas as pd
import pytest

from memframe import MemFrame
from memframe.exceptions import ConfigurationError, OperationError
from memframe.wrappers.analytix.inspection import TableOpsWrapper


@pytest.fixture
def ctx():
    memframe = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
    renderer="pandas")
    asyncio.run(memframe.aconnect())
    try:
        yield memframe.upload_df(
            pd.DataFrame({"a": [1, 2, 3], "b": [10, 20, 30]}),
            filename="column_adopt",
        )
    finally:
        asyncio.run(memframe.aclose())


def _frame(ctx):
    return ctx.head(10)


def test_assign_insert_generated_column(ctx):
    ctx["x"] = ctx.insert(column="y", value=[4, 5, 6])
    frame = _frame(ctx)

    assert frame["x"].tolist() == [4, 5, 6]
    assert "y" not in frame.columns


def test_assign_overwrites_existing_target(ctx):
    ctx["x"] = ctx.insert(column="y", value=[4, 5, 6])
    ctx["x"] = ctx.insert(column="z", value=[7, 8, 9])
    frame = _frame(ctx)

    assert frame["x"].tolist() == [7, 8, 9]
    assert "y" not in frame.columns
    assert "z" not in frame.columns


def test_assigning_generated_column_to_its_own_name_is_noop(ctx):
    ctx["x"] = ctx.insert(column="x", value=[4, 5, 6])
    assert _frame(ctx)["x"].tolist() == [4, 5, 6]


def test_assign_new_table_result_is_rejected(ctx):
    with pytest.raises(OperationError, match="active dataset"):
        ctx["x"] = ctx.dropna()

    assert "x" not in _frame(ctx).columns


def test_assign_dataframe_without_operation_metadata_is_rejected(ctx):
    with pytest.raises(ConfigurationError, match="DataFrame assignment"):
        ctx["x"] = pd.DataFrame({"z": [1, 2, 3]})


def test_assign_reserved_target_rolls_back_generated_column(ctx):
    with pytest.raises(OperationError, match="reserved"):
        ctx["_mf_idx"] = ctx.insert(column="res", value=[1, 2, 3])

    assert "res" not in _frame(ctx).columns


def test_assign_multi_column_result_rolls_back_generated_columns(ctx):
    ctx["g1"] = [1, 2, 3]
    ctx["g2"] = [4, 5, 6]

    with pytest.raises(OperationError, match="exactly one column"):
        ctx._adopt_generated(
            "x", {"generated_cols": ["g1", "g2"], "new_table": None}
        )

    frame = _frame(ctx)
    assert "g1" not in frame.columns
    assert "g2" not in frame.columns


def test_assign_updates_public_view(ctx):
    ctx["x"] = ctx.insert(column="y", value=[4, 5, 6])
    backend = ctx.memframe._backend
    rows = asyncio.run(
        backend.fetch(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'memframe_upload' AND table_name = "
            f"{backend.placeholder(1)} ORDER BY ordinal_position",
            ctx._data_id,
        )
    )
    columns = [row[0] for row in rows]

    assert "x" in columns
    assert "y" not in columns


def test_async_aset_adopts_generated_column(ctx):
    async def run():
        await ctx.aset("w", await ctx.ainsert("q", [11, 12, 13]))

    asyncio.run(run())
    frame = _frame(ctx)

    assert frame["w"].tolist() == [11, 12, 13]
    assert "q" not in frame.columns


def test_async_item_assignment_adopts_awaited_generated_column(ctx):
    async def run():
        ctx["w"] = await ctx.ainsert("q", [11, 12, 13])

    asyncio.run(run())
    frame = _frame(ctx)

    assert frame["w"].tolist() == [11, 12, 13]
    assert "q" not in frame.columns


def _insert_entries(ctx):
    backend = ctx.memframe._backend
    return asyncio.run(
        backend.fetch(
            f"SELECT opidx, generated_cols, result_cols, assigned, epoch, "
            f"base_fingerprint FROM {backend.cache_registry_table} "
            f"WHERE data_id = {backend.placeholder(1)} "
            f"AND method_name = 'insert' ORDER BY opidx",
            ctx._data_id,
        )
    )


def test_first_assignment_retargets_cache_entry(ctx):
    ctx["a1"] = ctx.insert(column="y", value=[4, 5, 6])
    entries = _insert_entries(ctx)

    assert len(entries) == 1
    _, generated, result_cols, assigned, epoch, fingerprint = entries[0]
    assert json.loads(generated) == ["a1"]
    assert json.loads(result_cols) == ["a1"]
    assert bool(assigned) is True
    assert int(epoch) > 0
    assert "a1" in fingerprint


def test_second_assignment_copies_and_creates_a_new_cache_entry(ctx):
    ctx["a1"] = ctx.insert(column="y", value=[4, 5, 6])
    ctx["b1"] = ctx.insert(column="y", value=[4, 5, 6])

    frame = _frame(ctx)
    assert frame["a1"].tolist() == [4, 5, 6]
    assert frame["b1"].tolist() == [4, 5, 6]

    entries = _insert_entries(ctx)
    assert len(entries) == 2
    assert json.loads(entries[0][1]) == ["a1"]
    assert json.loads(entries[1][1]) == ["b1"]
    assert all(bool(entry[3]) for entry in entries)


def test_bare_repeat_hits_latest_assigned_column(ctx):
    ctx["a1"] = ctx.insert(column="y", value=[4, 5, 6])
    ctx["b1"] = ctx.insert(column="y", value=[4, 5, 6])

    response = asyncio.run(
        TableOpsWrapper(ctx).ainsert(column="y", value=[4, 5, 6])
    )

    assert response["result_metadata"]["from_cache"] is True
    assert response["generated_cols"] == ["b1"]
    assert response["_cache"]["assigned"] is True
    assert list(response["result"].columns) == ["b1"]


def test_source_change_invalidates_assigned_entry(ctx):
    ctx["a1"] = ctx.insert(column="y", value=[4, 5, 6])
    ctx["a1"] = [10, 20, 30]
    ctx["c1"] = ctx.insert(column="y", value=[4, 5, 6])

    frame = _frame(ctx)
    assert frame["a1"].tolist() == [10, 20, 30]
    assert frame["c1"].tolist() == [4, 5, 6]

    entries = _insert_entries(ctx)
    generated = [json.loads(entry[1]) for entry in entries]
    assert ["c1"] in generated
