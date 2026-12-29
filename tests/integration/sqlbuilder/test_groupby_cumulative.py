"""Compiled group-by cumulative queries roundtrip through run_sql."""

import pytest


def test_groupby_cumulative_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = mf.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "grp": ["a", "a", "b", "b", "b"],
            "x": [10.0, 20.0, 30.0, 40.0, 50.0],
        },
        filename="sqlbuilder_groupby_cum",
    )
    result = mf.run_sql(ctx.groupby("grp").cumsum("x")).sort_values("id")
    assert result["cum_x_sum_by_grp"].tolist() == [10.0, 30.0, 30.0, 70.0, 120.0]
    assert result["id"].tolist() == [1, 2, 3, 4, 5]

    mean = mf.run_sql(ctx.groupby("grp").cummean("x")).sort_values("id")
    assert mean["cum_x_mean_by_grp"].tolist() == pytest.approx(
        [10.0, 15.0, 30.0, 35.0, 40.0]
    )

    maxed = mf.run_sql(ctx.groupby("grp").cummax("x")).sort_values("id")
    assert maxed["cum_x_max_by_grp"].tolist() == [10.0, 20.0, 30.0, 40.0, 50.0]

    source = ctx.run_sql("SELECT * FROM {table}")
    assert "cum_x_sum_by_grp" not in source.columns
