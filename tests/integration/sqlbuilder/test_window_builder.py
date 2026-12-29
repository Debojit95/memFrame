"""Compiled fluent window builders roundtrip through run_sql."""

import pytest


def _window_ctx(mf):
    return mf.DataFrame(
        {"id": [1, 2, 3], "x": [10.0, 20.0, 30.0]},
        filename="sqlbuilder_window_builder",
    )


def test_rolling_expanding_ewm_builder_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _window_ctx(mf)
    tables_before = mf.list_tables()

    rolling = mf.run_sql(
        ctx.on("x").rolling(2, min_periods=1).sum(order_by="id")
    ).sort_values("id")
    assert rolling["x_rolling_sum_w2"].tolist() == [10.0, 30.0, 50.0]

    expanded = mf.run_sql(
        ctx.on("x").expanding(min_periods=1).mean(order_by="id")
    ).sort_values("id")
    assert expanded["x_expanding_mean"].tolist() == [10.0, 15.0, 20.0]

    direct = mf.run_sql(ctx.ewm("x", span=2, func="mean")).sort_values("id")
    fluent = mf.run_sql(
        ctx.on("x").ewm(span=2).mean()
    ).sort_values("id")
    assert fluent["x_ewm_mean"].tolist() == pytest.approx(
        direct["x_ewm_mean"].tolist()
    )
    assert mf.list_tables() == tables_before
