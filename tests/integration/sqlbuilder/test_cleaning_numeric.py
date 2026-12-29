"""Compiled numeric cleaning queries roundtrip through run_sql."""

import math

import pytest


def _numeric_ctx(mf):
    return mf.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "x": [10.0, None, 30.0, 100.0],
            "y": [1.0, None, None, 4.0],
            "txt": ["1", "2x", "bad", "4"],
        },
        filename="sqlbuilder_cleaning_numeric",
    )


def test_fillna_interpolate_clip_outliers_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _numeric_ctx(mf)
    tables_before = mf.list_tables()

    filled = mf.run_sql(ctx.fillna("x", method="mean"))
    assert filled["cleaned_x_mean_filled"].tolist() == pytest.approx(
        [10.0, 140 / 3, 30.0, 100.0]
    )
    constant = mf.run_sql(ctx.fillna("y", value=0, method="constant"))
    assert constant["cleaned_y_constant_filled_0"].tolist() == [1.0, 0, 0, 4.0]

    interpolated = mf.run_sql(ctx.interpolate("x")).sort_values("id")
    assert interpolated["cleaned_x_interpolated"].tolist() == pytest.approx(
        [10.0, 20.0, 30.0, 100.0]
    )

    clipped = mf.run_sql(ctx.clip("x", lower=15, upper=40))
    values = clipped["cleaned_x_range_15_40"].tolist()
    assert math.isnan(values[0])
    assert math.isnan(values[1])
    assert values[2] == pytest.approx(30.0)
    assert math.isnan(values[3])

    outliers = mf.run_sql(ctx.drop_outliers("x", z_thresh=1.0))
    assert math.isnan(outliers["cleaned_x_zscore_filtered_1_0"].tolist()[3])
    assert mf.list_tables() == tables_before


def test_to_numeric_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _numeric_ctx(mf)
    converted = mf.run_sql(ctx.to_numeric("txt"))
    values = converted["txt"].tolist()
    assert values[0] == 1.0
    assert values[1] == 2.0
    assert math.isnan(values[2])
    assert values[3] == 4.0
