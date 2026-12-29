"""Compiled inspection queries roundtrip through run_sql."""

import statistics

import pytest


def _inspect_ctx(mf):
    return mf.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "grp": ["a", "b", "a", None],
            "x": [10.0, 20.0, None, 40.0],
            "y": [1.0, 2.0, 3.0, 4.0],
        },
        filename="sqlbuilder_inspection",
    )


def test_describe_info_and_nulls_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _inspect_ctx(mf)
    tables_before = mf.list_tables()

    described = mf.run_sql(ctx.describe()).set_index("statistic")
    assert described.loc["count", "x"] == pytest.approx(3.0)
    assert described.loc["mean", "x"] == pytest.approx(70.0 / 3.0)
    assert described.loc["std", "x"] == pytest.approx(
        statistics.stdev([10.0, 20.0, 40.0])
    )
    assert described.loc["min", "x"] == pytest.approx(10.0)
    assert described.loc["25%", "x"] == pytest.approx(15.0)
    assert described.loc["50%", "x"] == pytest.approx(20.0)
    assert described.loc["75%", "x"] == pytest.approx(30.0)
    assert described.loc["max", "x"] == pytest.approx(40.0)
    assert "grp" not in described.columns

    info = mf.run_sql(ctx.info()).set_index("column_name")
    x_row = info.loc["x"]
    assert x_row["data_type"].lower() == "double"
    assert x_row["null_count"] == 1
    assert x_row["non_null_count"] == 3
    assert x_row["null_percentage"] == pytest.approx(25.0)
    assert x_row["distinct_count"] == 3
    assert info.loc["grp", "null_count"] == 1

    nulls = mf.run_sql(ctx.null_analysis()).set_index("column_name")
    assert bool(nulls.loc["x", "contains_null"]) is True
    assert nulls.loc["x", "percent_missing"] == pytest.approx(25.0)
    assert bool(nulls.loc["y", "contains_null"]) is False
    assert mf.list_tables() == tables_before


def test_quality_and_profile_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _inspect_ctx(mf)

    missing = mf.run_sql(
        ctx.data_quality_missing_values(columns=["x", "grp"])
    ).set_index("column_name")
    assert missing.loc["x", "total"] == 4
    assert missing.loc["x", "non_null"] == 3
    assert missing.loc["x", "missing"] == 1
    assert missing.loc["x", "missing_pct"] == pytest.approx(25.0)

    comp = mf.run_sql(
        ctx.data_quality_completeness_score(columns=["x"])
    ).set_index("column_name")
    assert comp.loc["x", "completeness"] == pytest.approx(75.0)

    summary = mf.run_sql(
        ctx.comprehensive_numeric_summary(columns=["x", "y"])
    ).set_index("column_name")
    assert summary.loc["x", "count"] == pytest.approx(3.0)
    assert summary.loc["x", "mean"] == pytest.approx(70.0 / 3.0)
    assert summary.loc["x", "nulls"] == pytest.approx(1.0)
    assert summary.loc["y", "mean"] == pytest.approx(2.5)
    assert summary.loc["y", "nulls"] == pytest.approx(0.0)

    profile = mf.run_sql(
        ctx.statistical_profile_report(columns=["x"])
    ).set_index("column_name")
    assert profile.loc["x", "completeness"] == pytest.approx(75.0)
    assert profile.loc["x", "count"] == pytest.approx(3.0)
    assert profile.loc["x", "max"] == pytest.approx(40.0)


def test_full_table_and_values_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _inspect_ctx(mf)

    full = mf.run_sql(ctx.full_table(columns=["id", "x"])).sort_values("id")
    assert list(full.columns) == ["id", "x"]
    assert full["id"].tolist() == [1, 2, 3, 4]

    values = mf.run_sql(ctx.values())
    assert set(values.columns) == {"id", "grp", "x", "y"}
    assert len(values) == 4
