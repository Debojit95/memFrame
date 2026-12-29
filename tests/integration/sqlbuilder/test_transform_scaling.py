"""Compiled scaling transforms roundtrip through run_sql."""

import math

import pytest


def _transform_ctx(mf):
    return mf.DataFrame(
        {"id": [1, 2, 3, 4], "x": [10.0, 20.0, 30.0, 40.0]},
        filename="sqlbuilder_transform_scaling",
    )


def test_scaling_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _transform_ctx(mf)
    tables_before = mf.list_tables()

    scaled = mf.run_sql(ctx.scale("x"))["transformed_x_standardized"].tolist()
    assert scaled == pytest.approx([
        -1.3416407864998738, -0.4472135954999579,
        0.4472135954999579, 1.3416407864998738,
    ])
    minmax = mf.run_sql(ctx.minmax("x"))["transformed_x_minmax"].tolist()
    assert minmax == pytest.approx([0.0, 1 / 3, 2 / 3, 1.0])
    robust = mf.run_sql(ctx.robust_scale("x"))["transformed_x_robust"].tolist()
    assert robust == pytest.approx([-1.0, -1 / 3, 1 / 3, 1.0])
    maxabs = mf.run_sql(ctx.maxabs_scale("x"))["transformed_x_maxabs"].tolist()
    assert maxabs == pytest.approx([0.25, 0.5, 0.75, 1.0])
    normalized = mf.run_sql(ctx.normalize("x"))["transformed_x_normalized"].tolist()
    assert normalized == pytest.approx([1.0, 1.0, 1.0, 1.0])

    logged = mf.run_sql(ctx.log_transform("x"))["transformed_x_log"].tolist()
    assert logged == pytest.approx([math.log(v) for v in (10, 20, 30, 40)])
    quantile = mf.run_sql(ctx.quantile_transform("x"))[
        "transformed_x_quantile"
    ].tolist()
    assert quantile == pytest.approx([0.0, 1 / 3, 2 / 3, 1.0])
    power = mf.run_sql(ctx.power_transform("x"))["transformed_x_power"].tolist()
    assert power == pytest.approx([math.sqrt(v) for v in (10, 20, 30, 40)])
    assert mf.list_tables() == tables_before
