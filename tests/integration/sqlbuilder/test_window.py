"""Compiled window queries roundtrip through run_sql."""

import math

import pytest


def _window_ctx(mf):
    return mf.DataFrame(
        {"id": [1, 2, 3, 4, 5], "x": [10.0, 20.0, 30.0, 40.0, 50.0]},
        filename="sqlbuilder_window",
    )


def test_rolling_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _window_ctx(mf)
    tables_before = mf.list_tables()

    mean = mf.run_sql(ctx.rolling("x", 2, "mean"))
    values = mean["x_rolling_mean_w2"].tolist()
    assert math.isnan(values[0])
    assert values[1:] == pytest.approx([15.0, 25.0, 35.0, 45.0])

    multi = mf.run_sql(ctx.rolling("x", 3, ["sum", "mean"], min_periods=1))
    assert multi["x_rolling_sum_w3"].tolist() == pytest.approx(
        [10.0, 30.0, 60.0, 90.0, 120.0]
    )
    assert multi["x_rolling_mean_w3"].tolist() == pytest.approx(
        [10.0, 15.0, 20.0, 30.0, 40.0]
    )

    centered = mf.run_sql(
        ctx.rolling("x", 3, "mean", center=True, min_periods=1)
    )
    assert centered["x_rolling_mean_w3"].tolist() == pytest.approx(
        [15.0, 20.0, 30.0, 40.0, 45.0]
    )
    assert mf.list_tables() == tables_before


def test_expanding_and_ewm_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _window_ctx(mf)

    expanding = mf.run_sql(ctx.expanding("x", ["sum", "mean"]))
    assert expanding["x_expanding_sum"].tolist() == pytest.approx(
        [10.0, 30.0, 60.0, 100.0, 150.0]
    )
    assert expanding["x_expanding_mean"].tolist() == pytest.approx(
        [10.0, 15.0, 20.0, 25.0, 30.0]
    )

    ewm = mf.run_sql(ctx.ewm("x", span=2, func="mean"))
    assert ewm["x_ewm_mean"].iloc[0] == pytest.approx(10.0)
    assert ewm["x_ewm_mean"].iloc[1] == pytest.approx(17.5)
    ewm_sum = mf.run_sql(ctx.ewm("x", com=1.0, func="sum"))
    assert ewm_sum["x_ewm_sum"].iloc[0] == pytest.approx(10.0)
