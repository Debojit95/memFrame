"""Fluent window builders compile in sql_builder mode."""

import asyncio

import pytest

from memframe.exceptions import OperationError
from tests.unit.sqlbuilder_helpers import FakeContextManager


def test_rolling_builder_matches_direct_sql():
    ctx = FakeContextManager()
    direct = ctx.rolling("x", 3, "mean", order_by="id", min_periods=1)
    fluent = ctx.on("x").rolling(3, min_periods=1).mean(order_by="id")
    assert fluent == direct

    via_rolling = ctx.rolling("x", 3, min_periods=1).mean(order_by="id")
    assert via_rolling == direct

    summed = ctx.on("x").rolling(2).sum()
    assert '"x_rolling_sum_w2"' in summed and "SUM(" in summed

    quantile = ctx.on("x").rolling(3).quantile(q=0.9, order_by="id")
    assert '"x_rolling_quantile_w3"' in quantile
    assert "QUANTILE_CONT(" in quantile and ", 0.9)" in quantile
    assert 'ORDER BY "_src"."id"' in quantile

    ranked = ctx.on("x").rolling(3).rank(method="dense", ascending=False)
    assert '"x_rolling_rank_w3"' in ranked and "RANK()" in ranked

    async_sql = asyncio.run(ctx.on("x").rolling(2).amean())
    assert async_sql == ctx.on("x").rolling(2).mean()


def test_expanding_and_ewm_builders():
    ctx = FakeContextManager()
    expanded = ctx.on("x").expanding(min_periods=2).sum(order_by="id")
    assert expanded == ctx.expanding("x", "sum", order_by="id", min_periods=2)
    via_entry = ctx.expanding("x", min_periods=2).mean()
    assert '"x_expanding_mean"' in via_entry and 'ROWS BETWEEN UNBOUNDED PRECEDING' in via_entry

    ewm = ctx.on("x").ewm(span=2).mean(order_by="id")
    assert ewm == ctx.ewm("x", span=2, func="mean", order_by="id")
    via_ewm = ctx.on("x").ewm(alpha=0.5).sum()
    assert '"x_ewm_sum"' in via_ewm and "POWER(" in via_ewm
    async_ewm = asyncio.run(ctx.on("x").ewm(span=2).amean())
    assert async_ewm == ctx.on("x").ewm(span=2).mean()


def test_window_builder_validation_and_metadata_only():
    ctx = FakeContextManager()
    with pytest.raises(AttributeError):
        ctx.on("x").rolling(2).not_a_window_func
    with pytest.raises(AttributeError):
        ctx.on("x").ewm(span=2).min()
    with pytest.raises(OperationError, match="interpolation"):
        ctx.on("x").rolling(2).quantile(interpolation="nearest")
    with pytest.raises(OperationError, match="not found"):
        ctx.on("missing").rolling(2).mean()
    with pytest.raises(OperationError, match="Unsupported window builder"):
        ctx.on("x").rolling(2).mean(bogus=1)
    with pytest.raises(OperationError, match="positive integer"):
        ctx.on("x").rolling(0).mean()

    ctx.on("x").rolling(2).mean()
    ctx.on("x").expanding().sum()
    ctx.on("x").ewm(span=2).mean()
    assert all(call[0] == "get_column_types" for call in ctx._adapter.calls)
    assert len(ctx._adapter.calls) == 5
