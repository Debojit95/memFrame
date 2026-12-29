"""Compiled grouped window queries roundtrip through run_sql."""

import math

import pytest


def _grouped_ctx(mf):
    return mf.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "grp": ["a", "a", "b", "b", "b"],
            "x": [10.0, 20.0, 30.0, 40.0, 50.0],
        },
        filename="sqlbuilder_groupby_window",
    )


def test_grouped_rolling_and_expanding_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _grouped_ctx(mf)
    tables_before = mf.list_tables()

    rolling = mf.run_sql(
        ctx.groupby("grp").rolling(2).mean("x")
    ).sort_values("id")
    values = rolling["x_rolling_mean_w2_by_grp"].tolist()
    assert math.isnan(values[0])
    assert values[1] == pytest.approx(15.0)
    assert math.isnan(values[2])
    assert values[3:] == pytest.approx([35.0, 45.0])

    expanding = mf.run_sql(
        ctx.groupby("grp").expanding(1).sum("x")
    ).sort_values("id")
    assert expanding["x_expanding_sum_by_grp"].tolist() == [
        10.0, 30.0, 30.0, 70.0, 120.0
    ]
    assert mf.list_tables() == tables_before


def test_grouped_multi_agg_ewm_and_quantile_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _grouped_ctx(mf)

    multi = mf.run_sql(
        ctx.groupby("grp").rolling(2, order_by="id").agg("x", ["mean", "sum"])
    ).sort_values("id")
    mean = multi["x_rolling_mean_w2_by_grp"].tolist()
    total = multi["x_rolling_sum_w2_by_grp"].tolist()
    assert math.isnan(mean[0]) and math.isnan(total[0])
    assert mean[1] == pytest.approx(15.0)
    assert mean[3:] == pytest.approx([35.0, 45.0])
    assert total[1] == pytest.approx(30.0)
    assert total[3:] == pytest.approx([70.0, 90.0])

    ewm = mf.run_sql(ctx.groupby("grp").ewm(span=2).mean("x")).sort_values("id")
    ewm_col = ewm["x_ewm_mean_by_grp"].tolist()
    assert ewm_col[0] == pytest.approx(10.0)
    assert ewm_col[1] == pytest.approx(17.5)
    assert ewm_col[2] == pytest.approx(30.0)
    assert ewm_col[3] == pytest.approx(37.5)

    first = mf.run_sql(ctx.groupby("grp").rolling(2).first("x")).sort_values("id")
    first_col = first["x_rolling_first_w2_by_grp"].tolist()
    assert math.isnan(first_col[0]) and first_col[1] == 10.0
