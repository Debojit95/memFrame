"""Statistics operations compile to standalone aggregate SQL."""

import pytest

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from tests.unit.sqlbuilder_helpers import FakeContextManager

OPERATIONS = [
    "count", "min", "max", "mode", "unique", "nunique", "value_counts",
    "mean", "median", "sum", "std", "var", "sem", "mad", "iqr", "range",
    "skew", "kurtosis", "entropy", "quantile", "autocorr",
    "coefficient_of_variation", "outliers_iqr", "outliers_zscore",
    "corr", "cov", "proportions", "datetime_diff", "time_delta_stats",
    "event_rate", "time_unit_counts", "weekday_weekend_counts",
    "holiday_counts",
]


def test_all_stats_operations_registered():
    assert not [name for name in OPERATIONS if not dispatch.is_registered(name)]


def test_scalar_statistics_compile_with_expected_functions():
    ctx = FakeContextManager()
    assert 'AVG("_src"."x") AS "mean"' in ctx.mean("x")
    assert 'MEDIAN("_src"."x") AS "median"' in ctx.median("x")
    assert 'SUM("_src"."x") AS "sum"' in ctx.sum("x")
    assert 'STDDEV_POP("_src"."x") AS "std"' in ctx.std("x")
    assert 'VAR_POP("_src"."x") AS "var"' in ctx.var("x")
    assert 'COUNT("_src"."x") AS "x"' in ctx.count("x")
    assert 'COUNT(DISTINCT "_src"."grp") AS "nunique"' in ctx.nunique("grp")
    assert 'MAX("_src"."x") - MIN("_src"."x")' in ctx.range("x")
    assert 'QUANTILE_CONT("_src"."x", 0.75)' in ctx.iqr("x")


def test_whole_table_mean_aggregates_compatible_columns():
    ctx = FakeContextManager()
    sql = ctx.mean()
    assert 'AS "id"' in sql
    assert 'AS "x"' in sql
    assert 'AS "y"' in sql
    assert '"grp"' not in sql.split(" FROM ", 1)[0]


def test_median_quantile_dialect_functions():
    duck = FakeContextManager()
    assert "MEDIAN(" in duck.median("x")
    assert "QUANTILE_CONT(" in duck.quantile("x")[0:]

    pg = FakeContextManager(dialect="postgres")
    assert "PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY" in pg.median("x")
    assert "PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY" in pg.quantile("x")

    ch = FakeContextManager(dialect="clickhouse")
    assert "quantile(0.5)(" in ch.median("x")
    assert "stddevPop(`_src`.`x`)" in ch.std("x")


def test_row_returning_statistics_sql():
    ctx = FakeContextManager()
    mode = ctx.mode("grp", top_n=2)
    assert 'GROUP BY "_src"."grp"' in mode
    assert 'ORDER BY "freq" DESC LIMIT 2' in mode

    unique = ctx.unique("grp")
    assert 'SELECT DISTINCT "grp" AS "value"' in unique
    assert 'ORDER BY "value"' in unique

    counts = ctx.value_counts("grp", top_n=5)
    assert 'AS "value"' in counts and 'AS "count"' in counts
    assert 'ORDER BY "count" DESC LIMIT 5' in counts

    proportions = ctx.proportions("grp")
    assert 'AS "category"' in proportions
    assert 'AS "proportion"' in proportions


def test_quantile_outliers_autocorr_and_entropy_sql():
    ctx = FakeContextManager()
    quantiles = ctx.quantile("x", q=[0.1, 0.9])
    assert 'AS "p_10"' in quantiles and 'AS "p_90"' in quantiles

    iqr = ctx.outliers_iqr("x")
    assert '"lower_bound"' in iqr and '"upper_bound"' in iqr
    assert "1.5 *" in iqr

    zscore = ctx.outliers_zscore("x", threshold=2.5)
    assert '"threshold"' in zscore
    assert "2.5" in zscore

    autocorr = ctx.autocorr("x", lag=2)
    assert "LAG(\"x\", 2)" in autocorr
    assert "CORR(cur, prev)" in autocorr

    entropy = ctx.entropy("grp")
    assert "WITH counts AS" in entropy
    assert "LN(" in entropy


def test_correlation_and_covariance_matrix_sql():
    ctx = FakeContextManager()
    corr = ctx.corr()
    assert 'AS "_index"' in corr
    assert 'CORR(CAST("_src"."x" AS DOUBLE)' in corr
    cov = ctx.cov(["x", "y"])
    assert "COVAR_SAMP" in cov
    assert 'SELECT \'x\' AS "_index"' in cov


def test_datetime_statistics_sql():
    ctx = FakeContextManager()
    diff = ctx.datetime_diff("created_at")
    assert 'AS "created_at__diff_seconds"' in diff
    assert "LAG(" in diff

    delta = ctx.time_delta_stats("created_at")
    assert "WITH ordered AS" in delta
    assert "diffs AS" in delta
    assert "MEDIAN(d) AS median_d" in delta

    event = ctx.event_rate("created_at", unit="hour")
    assert "3600" in event
    assert "NULLIF" in event

    units = ctx.time_unit_counts("created_at", unit="month")
    assert "EXTRACT(MONTH FROM" in units
    assert 'AS "time_unit"' in units

    weekend = ctx.weekday_weekend_counts("created_at")
    assert "weekend" in weekend and "weekday" in weekend

    holiday = ctx.holiday_counts("created_at")
    assert "New Year" in holiday and "Christmas" in holiday


def test_datetime_clickhouse_statistics_use_native_functions():
    ch = FakeContextManager(dialect="clickhouse")
    assert "toUnixTimestamp" in ch.datetime_diff("created_at")
    assert "toMonth(" in ch.time_unit_counts("created_at", unit="month")
    assert "toDayOfWeek(" in ch.weekday_weekend_counts("created_at")


def test_stats_validation_errors():
    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="needs one of"):
        ctx.mean("grp")
    with pytest.raises(OperationError, match="not found"):
        ctx.mean("missing")
    with pytest.raises(OperationError, match="reserved"):
        ctx.sum("_mf_idx")
    with pytest.raises(OperationError, match="top_n"):
        ctx.mode("grp", top_n=0)
    with pytest.raises(OperationError, match="quantile"):
        ctx.quantile("x", q=[])
    with pytest.raises(OperationError, match="lag"):
        ctx.autocorr("x", lag="1")


def test_stats_only_use_metadata():
    ctx = FakeContextManager()
    ctx.mean("x")
    ctx.unique("grp")
    ctx.corr()
    assert all(call[0] == "get_column_types" for call in ctx._adapter.calls)
    assert len(ctx._adapter.calls) == 3
