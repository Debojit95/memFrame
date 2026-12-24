"""Compiled arithmetic projections roundtrip through run_sql."""

import math

import pandas as pd
import pytest


def _data_ctx(mf):
    return mf.DataFrame(
        {
            "id": [1, 2, 3],
            "x": [10.0, 20.0, 30.0],
            "y": [3.0, 6.0, 7.0],
            "neg": [-2.0, 0.0, 4.0],
            "dec": [1.21, 2.34, 3.45],
            "angle": [0.0, math.pi / 4, math.pi / 6],
            "ratio": [-1.0, 0.0, 0.5],
            "code": ["11", "22", "bad"],
        },
        filename="sqlbuilder_arithmetic",
    )


def test_binary_and_unary_arithmetic_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _data_ctx(mf)
    tables_before = mf.list_tables()

    added = mf.run_sql(ctx.add("x", 2))
    assert added["x_add__2"].tolist() == [12.0, 22.0, 32.0]

    subtracted = mf.run_sql(ctx.subtract("x", "y"))
    assert subtracted["x_sub_y"].tolist() == [7.0, 14.0, 23.0]

    multiplied = mf.run_sql(ctx.mul("x", "y"))
    assert multiplied["x_mul_y"].tolist() == [30.0, 120.0, 210.0]

    divided = mf.run_sql(ctx.div("x", "y"))
    assert divided["x_div_y"].tolist() == pytest.approx([10 / 3, 20 / 6, 30 / 7])

    modulo = mf.run_sql(ctx.mod("x", "y"))
    assert modulo["x_mod_y"].tolist() == [1.0, 2.0, 2.0]

    power = mf.run_sql(ctx.pow("x", 2))
    assert power["x_pow__2"].tolist() == [100.0, 400.0, 900.0]

    absolute = mf.run_sql(ctx.abs("neg"))
    assert absolute["neg_abs"].tolist() == [2.0, 0.0, 4.0]

    negated = mf.run_sql(ctx.negate("x"))
    assert negated["x_neg"].tolist() == [-10.0, -20.0, -30.0]

    rounded = mf.run_sql(ctx.round("dec", 1))
    assert rounded["dec_round1"].tolist() == [1.2, 2.3, 3.5]

    ceiled = mf.run_sql(ctx.ceil("dec"))
    assert ceiled["dec_ceil"].tolist() == [2.0, 3.0, 4.0]

    floored = mf.run_sql(ctx.floor("dec"))
    assert floored["dec_floor"].tolist() == [1.0, 2.0, 3.0]

    truncated = mf.run_sql(ctx.truncate("dec", 1))
    assert truncated["dec_trunc1"].tolist() == [1.2, 2.3, 3.4]

    for produced in (
        added, subtracted, multiplied, divided, modulo, power,
        absolute, negated, rounded, ceiled, floored, truncated,
    ):
        assert "_mf_idx" not in produced.columns
        assert produced["id"].tolist() == [1, 2, 3]

    source = ctx.run_sql("SELECT * FROM {table}")
    assert source["x"].tolist() == [10.0, 20.0, 30.0]
    assert "x_add__2" not in source.columns
    assert mf.list_tables() == tables_before


def test_math_trigonometry_and_complex_arithmetic_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _data_ctx(mf)

    assert mf.run_sql(ctx.exp("y"))["y_exp"].tolist() == pytest.approx(
        [math.exp(3.0), math.exp(6.0), math.exp(7.0)]
    )
    assert mf.run_sql(ctx.log("x"))["x_ln"].tolist() == pytest.approx(
        [math.log(10.0), math.log(20.0), math.log(30.0)]
    )
    assert mf.run_sql(ctx.log10("x"))["x_log10"].tolist() == pytest.approx(
        [math.log10(10.0), math.log10(20.0), math.log10(30.0)]
    )
    assert mf.run_sql(ctx.sqrt("x"))["x_sqrt"].tolist() == pytest.approx(
        [math.sqrt(10.0), math.sqrt(20.0), math.sqrt(30.0)]
    )

    assert mf.run_sql(ctx.sin("angle"))["angle_sin"].tolist() == pytest.approx(
        [0.0, math.sin(math.pi / 4), 0.5]
    )
    assert mf.run_sql(ctx.cos("angle"))["angle_cos"].tolist() == pytest.approx(
        [1.0, math.cos(math.pi / 4), math.cos(math.pi / 6)]
    )
    assert mf.run_sql(ctx.tan("angle"))["angle_tan"].tolist() == pytest.approx(
        [0.0, 1.0, math.tan(math.pi / 6)]
    )
    assert mf.run_sql(ctx.asin("ratio"))["ratio_asin"].tolist() == pytest.approx(
        [math.asin(-1.0), 0.0, math.asin(0.5)]
    )
    assert mf.run_sql(ctx.acos("ratio"))["ratio_acos"].tolist() == pytest.approx(
        [math.acos(-1.0), math.acos(0.0), math.acos(0.5)]
    )
    assert mf.run_sql(ctx.atan("ratio"))["ratio_atan"].tolist() == pytest.approx(
        [math.atan(-1.0), 0.0, math.atan(0.5)]
    )
    assert mf.run_sql(ctx.atan2("y", "x"))["y_atan2_x"].tolist() == pytest.approx(
        [math.atan2(3.0, 10.0), math.atan2(6.0, 20.0), math.atan2(7.0, 30.0)]
    )

    weighted = mf.run_sql(ctx.weighted_sum("x", "y", 2, 3))
    expected_weighted = [
        (10 * 2 + 3 * 3) / 5,
        (20 * 2 + 6 * 3) / 5,
        (30 * 2 + 7 * 3) / 5,
    ]
    assert weighted["x_wavg_y"].tolist() == pytest.approx(expected_weighted)

    pct = mf.run_sql(ctx.percentage_change("x", "y"))
    expected_pct = [
        ((y - x) / abs(x)) * 100 for x, y in zip([10.0, 20.0, 30.0], [3.0, 6.0, 7.0])
    ]
    assert pct["y_pctch_x"].tolist() == pytest.approx(expected_pct)

    normalized = mf.run_sql(ctx.normalize_range("x"))
    assert normalized["x_norm"].tolist() == pytest.approx([0.0, 0.5, 1.0])

    casted = mf.run_sql(ctx.add("code", 1))
    values = casted["code_add__1"].tolist()
    assert values[:2] == [12.0, 23.0]
    assert pd.isna(values[2])
