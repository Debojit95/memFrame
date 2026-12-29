"""Inspection summaries compile to standalone SQL queries."""

import pytest

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from tests.unit.sqlbuilder_helpers import FakeContextManager

OPS = (
    "describe", "info", "null_analysis",
    "data_quality_missing_values",
    "data_quality_completeness_score",
    "comprehensive_numeric_summary",
    "statistical_profile_report",
    "full_table", "values",
)


def test_inspection_operations_registered():
    assert all(dispatch.is_registered(name) for name in OPS)


def test_describe_and_info_sql():
    ctx = FakeContextManager()
    described = ctx.describe()
    assert '"statistic"' in described
    assert 'AS "id"' in described and 'AS "x"' in described
    assert 'AVG("_src"."x")' in described
    assert "STDDEV_SAMP(" in described and "QUANTILE_CONT(" in described
    assert "UNION ALL" in described
    assert 'AS "grp"' not in described
    assert 'AS "created_at"' not in described

    explicit = ctx.describe(columns=["grp"])
    assert '"statistic"' in explicit and 'AS "grp"' in explicit

    info = ctx.info()
    for alias in (
        "column_name", "data_type", "null_count",
        "non_null_count", "null_percentage", "distinct_count",
    ):
        assert f'"{alias}"' in info
    assert "'grp'" in info and "COUNT(DISTINCT" in info


def test_quality_summaries_sql():
    ctx = FakeContextManager()
    nulls = ctx.null_analysis()
    assert '"contains_null"' in nulls and '"percent_missing"' in nulls
    assert "COUNT(*) > COUNT(" in nulls

    explicit = ctx.null_analysis(columns=["x"])
    assert 'AS "x"' not in explicit
    assert "'x'" in explicit and "'grp'" not in explicit

    missing = ctx.data_quality_missing_values(columns=["x", "grp"])
    assert '"total"' in missing and '"missing_pct"' in missing
    assert "'x'" in missing and "'grp'" in missing

    comp = ctx.data_quality_completeness_score(columns=["x"])
    assert '"completeness"' in comp
    assert "'x'" in comp and "'grp'" not in comp

    summary = ctx.comprehensive_numeric_summary(columns=["x", "y"])
    assert '"column_name"' in summary and '"25%"' in summary
    assert '"nulls"' in summary and "UNION ALL" in summary

    profile = ctx.statistical_profile_report(columns=["x"])
    assert '"completeness"' in profile and '"mean"' in profile
    assert "'x'" in profile and "'grp'" not in profile


def test_full_table_values_and_validation():
    ctx = FakeContextManager()
    full = ctx.full_table()
    assert full.startswith('SELECT "id", "grp", "x", "y", "created_at" FROM')
    selected = ctx.full_table(columns=["id", "x"])
    assert selected.startswith('SELECT "id", "x" FROM (')
    fallback = ctx.full_table(columns=["missing"])
    assert '"grp"' in fallback and '"x"' in fallback

    values = ctx.values()
    assert '"grp"' in values and '"created_at"' in values

    with pytest.raises(OperationError, match="chunk_size"):
        ctx.full_table(chunk_size=2)
    with pytest.raises(OperationError, match="No valid columns"):
        ctx.data_quality_completeness_score(columns=["missing"])
    with pytest.raises(OperationError, match="No valid columns"):
        ctx.null_analysis(columns=["missing"])
    with pytest.raises(OperationError, match="chunk_size"):
        ctx.full_table(columns=["x"], chunk_size=1)


def test_inspection_dialects_and_metadata_only():
    pg = FakeContextManager(dialect="postgres")
    pg_sql = pg.describe(columns=["x"])
    assert "PERCENTILE_CONT(" in pg_sql
    assert "STDDEV_SAMP(" in pg_sql

    ch = FakeContextManager(dialect="clickhouse")
    ch_sql = ch.describe(columns=["x"])
    assert "quantile(" in ch_sql and "stddevSamp(" in ch_sql
    assert "toFloat64(" in ch_sql

    ctx = FakeContextManager()
    ctx.describe()
    ctx.info()
    ctx.null_analysis()
    ctx.comprehensive_numeric_summary(columns=["x"])
    assert all(call[0] == "get_column_types" for call in ctx._adapter.calls)
    assert len(ctx._adapter.calls) == 4
