"""Adopt a generated single column under an assigned name.

Phase 1 covers the assignment engine and the inspect module. Cache
retargeting is covered separately once the registry plumbing lands.
"""

import asyncio

import pandas as pd
import pytest

from memframe import MemFrame
from memframe.exceptions import ConfigurationError, OperationError


@pytest.fixture
def ctx():
    memframe = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
    )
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
