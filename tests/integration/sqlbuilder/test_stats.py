"""Compiled statistics queries roundtrip through run_sql."""

import datetime
import math

import pytest


def _stats_ctx(mf):
    return mf.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "x": [10.0, 20.0, 30.0, 40.0, 50.0],
            "y": [2.0, 4.0, 6.0, 8.0, 10.0],
            "grp": ["a", "b", "a", "b", "c"],
            "ts": [
                datetime.datetime(2024, 1, day)
                for day in range(1, 6)
            ],
        },
        filename="sqlbuilder_stats",
    )


def test_basic_stats_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _stats_ctx(mf)
    tables_before = mf.list_tables()

    assert mf.run_sql(ctx.count("x")) == 5
    assert mf.run_sql(ctx.mean("x")) == pytest.approx(30.0)
    assert mf.run_sql(ctx.median("x")) == pytest.approx(30.0)
    assert mf.run_sql(ctx.sum("x")) == pytest.approx(150.0)
    assert mf.run_sql(ctx.min("x")) == pytest.approx(10.0)
    assert mf.run_sql(ctx.max("x")) == pytest.approx(50.0)
    assert mf.run_sql(ctx.std("x")) == pytest.approx(math.sqrt(200))
    assert mf.run_sql(ctx.var("x")) == pytest.approx(200.0)
    assert mf.run_sql(ctx.range("x")) == pytest.approx(40.0)
    assert mf.run_sql(ctx.iqr("x")) == pytest.approx(20.0)
    assert mf.run_sql(ctx.mad("x")) == pytest.approx(12.0)

    quantiles = mf.run_sql(ctx.quantile("x"))
    assert quantiles["p_25"].iloc[0] == pytest.approx(20.0)
    assert quantiles["p_50"].iloc[0] == pytest.approx(30.0)
    assert quantiles["p_75"].iloc[0] == pytest.approx(40.0)

    outliers = mf.run_sql(ctx.outliers_iqr("x"))
    assert outliers["q1"].iloc[0] == pytest.approx(20.0)
    assert outliers["q3"].iloc[0] == pytest.approx(40.0)

    zscore = mf.run_sql(ctx.outliers_zscore("x", threshold=1.0))
    assert zscore["mean"].iloc[0] == pytest.approx(30.0)

    whole = mf.run_sql(ctx.mean())
    assert whole["x"].iloc[0] == pytest.approx(30.0)
    assert whole["y"].iloc[0] == pytest.approx(6.0)

    assert mf.list_tables() == tables_before


def test_categorical_stats_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _stats_ctx(mf)

    assert set(mf.run_sql(ctx.unique("grp"))) == {"a", "b", "c"}
    assert mf.run_sql(ctx.nunique("grp")) == 3

    counts = mf.run_sql(ctx.value_counts("grp"))
    assert counts.sort_values("value")["count"].tolist() == [2, 2, 1]

    mode = mf.run_sql(ctx.mode("grp"))
    assert mode["freq"].iloc[0] == 2

    proportions = mf.run_sql(ctx.proportions("grp"))
    assert proportions["proportion"].sum() == pytest.approx(1.0)

    assert mf.run_sql(ctx.entropy("grp")) == pytest.approx(
        -(2 / 5 * math.log(2 / 5) * 2 + 1 / 5 * math.log(1 / 5))
    )


def test_correlation_covariance_and_datetime_stats_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _stats_ctx(mf)

    corr = mf.run_sql(ctx.corr(["x", "y"]))
    assert corr["x"].iloc[0] == pytest.approx(1.0)
    assert corr["y"].iloc[1] == pytest.approx(1.0)

    cov = mf.run_sql(ctx.cov(["x", "y"]))
    assert cov["x"].iloc[0] == pytest.approx(250.0)
    assert cov["x"].iloc[1] == pytest.approx(50.0)

    diff = mf.run_sql(ctx.datetime_diff("ts")).sort_values("id")
    values = diff["ts__diff_seconds"].tolist()
    assert values[0] is None or math.isnan(values[0])
    assert values[1:] == [86400.0, 86400.0, 86400.0, 86400.0]

    delta = mf.run_sql(ctx.time_delta_stats("ts"))
    assert delta["cnt"].iloc[0] == 4
    assert delta["min_d"].iloc[0] == pytest.approx(86400.0)

    units = mf.run_sql(ctx.time_unit_counts("ts", unit="day"))
    assert units["cnt"].tolist() == [1, 1, 1, 1, 1]

    weekday = mf.run_sql(ctx.weekday_weekend_counts("ts"))
    assert set(weekday["type"]) <= {"weekday", "weekend"}

    holiday = mf.run_sql(ctx.holiday_counts("ts"))
    assert holiday["cnt"].sum() == 5
