"""Compiled cumulative projections roundtrip through run_sql."""

import pytest


def test_cumulative_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = mf.DataFrame(
        {
            "id": [1, 2, 3],
            "x": [10.0, 20.0, 30.0],
        },
        filename="sqlbuilder_cumulative",
    )
    tables_before = mf.list_tables()

    def run(sql):
        return mf.run_sql(sql).sort_values("id").reset_index(drop=True)

    assert run(ctx.cumsum("x"))["cum_x_sum"].tolist() == [10.0, 30.0, 60.0]
    assert run(ctx.cummax("x"))["cum_x_max"].tolist() == [10.0, 20.0, 30.0]
    assert run(ctx.cummin("x"))["cum_x_min"].tolist() == [10.0, 10.0, 10.0]
    assert run(ctx.cummean("x"))["cum_x_mean"].tolist() == pytest.approx(
        [10.0, 15.0, 20.0]
    )
    assert run(ctx.cumcount("x"))["cum_x_count"].tolist() == [1, 2, 3]
    assert run(ctx.cumstd("x"))["cum_x_std"].tolist() == pytest.approx(
        [0.0, 5.0, 8.16496580927726]
    )
    assert run(ctx.cumvar("x"))["cum_x_var"].tolist() == pytest.approx(
        [0.0, 25.0, 66.66666666666667]
    )

    reverse = run(
        ctx.cumsum("x", order_col="id")
    )
    assert reverse["cum_x_sum"].tolist() == [10.0, 30.0, 60.0]

    source = ctx.run_sql("SELECT * FROM {table}")
    assert "cum_x_sum" not in source.columns
    assert mf.list_tables() == tables_before
