"""Datetime namespace operations compile to standalone projections."""

import pytest

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from tests.unit.sqlbuilder_helpers import FakeContextManager

DT_OPERATIONS = [
    "extract", "year", "month", "day", "hour", "minute", "second",
    "dayofweek", "dayofyear", "week", "quarter",
    "floor", "ceil", "round", "tz_localize", "tz_convert",
    "days_in_month", "week_of_month", "is_month_start", "is_month_end",
    "is_year_start", "is_year_end", "is_quarter_start", "is_quarter_end",
    "is_weekend", "is_weekday", "is_business_day", "day_name", "month_name",
    "timestamp", "from_timestamp", "strftime", "strptime", "add", "sub",
    "replace", "normalize", "diff", "to_datetime", "between", "before",
    "after", "select_year", "select_month", "add_offset", "resample", "asfreq",
]


def test_all_datetime_operations_registered():
    missing = [
        name for name in DT_OPERATIONS
        if not dispatch.is_registered(name, namespace="dt")
    ]
    assert missing == []


def test_extract_operations_compile_to_expected_columns():
    ctx = FakeContextManager()
    assert 'EXTRACT(YEAR FROM "_src"."created_at")' in ctx.dt.year("created_at")
    assert 'AS "dt_created_at_year"' in ctx.dt.year("created_at")
    assert 'AS "dt_created_at_month"' in ctx.dt.month("created_at")
    assert 'AS "dt_created_at_dayofweek"' in ctx.dt.dayofweek("created_at")
    assert 'AS "dt_created_at_quarter"' in ctx.dt.extract("created_at", "quarter")
    assert "_mf_idx" not in ctx.dt.year("created_at").split(" FROM ", 1)[0]


def test_datetime_clickhouse_functions():
    ch = FakeContextManager(dialect="clickhouse")
    sql = ch.dt.year("created_at")
    assert "toYear(`_src`.`created_at`)" in sql
    assert "`dt_created_at_year`" in sql
    assert "toDayOfWeek(`_src`.`created_at`) % 7" in ch.dt.dayofweek("created_at")
    assert "toStartOfMonth(`_src`.`created_at`)" in ch.dt.floor("created_at", "month")
    assert "daysInMonth(" in ch.dt.days_in_month("created_at")


def test_floor_ceil_round_sql():
    ctx = FakeContextManager()
    assert 'DATE_TRUNC(\'month\', "_src"."created_at")' in ctx.dt.floor("created_at", "month")
    assert "CASE WHEN" in ctx.dt.ceil("created_at", "month")
    assert "INTERVAL '15 day'" in ctx.dt.round("created_at", "month")
    assert 'AS "dt_created_at_floor_month"' in ctx.dt.floor("created_at", "month")


def test_timezone_and_boolean_checks_sql():
    ctx = FakeContextManager()
    localized = ctx.dt.tz_localize("created_at", "UTC")
    assert 'AT TIME ZONE \'UTC\'' in localized
    assert 'AS "dt_created_at_tz_UTC"' in localized
    converted = ctx.dt.tz_convert("created_at", "America/New_York")
    assert 'AT TIME ZONE \'America/New_York\'' in converted
    assert 'AS "dt_created_at_tzconvert_America_New_York"' in converted

    assert 'EXTRACT(DAY FROM "_src"."created_at") = 1' in ctx.dt.is_month_start("created_at")
    assert 'EXTRACT(MONTH FROM "_src"."created_at") IN (1, 4, 7, 10)' in (
        ctx.dt.is_quarter_start("created_at")
    )
    assert "EXTRACT(DOW FROM" in ctx.dt.is_weekend("created_at")
    assert "FLOOR(" in ctx.dt.week_of_month("created_at")
    assert 'AS "dt_created_at_is_weekend"' in ctx.dt.is_weekend("created_at")
    assert "DAYNAME(" in ctx.dt.day_name("created_at")
    assert "MONTHNAME(" in ctx.dt.month_name("created_at")


def test_timestamp_conversion_formatting_and_parsing_sql():
    ctx = FakeContextManager()
    assert "epoch(" in ctx.dt.timestamp("created_at")
    assert "TO_TIMESTAMP(CAST(" in ctx.dt.from_timestamp("created_at")
    assert "TO_TIMESTAMP(1700000000)" in ctx.dt.from_timestamp(value=1700000000)
    assert "STRFTIME('" in ctx.dt.strftime("created_at", "%Y-%m")
    assert "STRPTIME(CAST(" in ctx.dt.strptime("created_at", "%Y-%m-%d")
    assert 'AS "dt_created_at_todatetime"' in ctx.dt.to_datetime("created_at")
    assert "TRY_CAST(" in ctx.dt.to_datetime("created_at", errors="coerce")


def test_interval_replace_normalize_and_diff_sql():
    ctx = FakeContextManager()
    assert "INTERVAL '1 day'" in ctx.dt.add("created_at", "1 day")
    assert "INTERVAL '2 hours'" in ctx.dt.sub("created_at", "2 hours")
    assert 'AS "dt_created_at_add"' in ctx.dt.add("created_at", "1 day")
    replaced = ctx.dt.replace("created_at", year=2025)
    assert "MAKE_TIMESTAMP(" in replaced
    assert "2025" in replaced
    assert "DATE_TRUNC('day'," in ctx.dt.normalize("created_at")
    diff = ctx.dt.diff("created_at", "created_at", "day")
    assert 'AS "dt_created_at_created_at_diff_day"' in diff


def test_filtering_operations_use_where_clauses():
    ctx = FakeContextManager()
    between = ctx.dt.between("created_at", "2024-01-02", "2024-01-04")
    assert "BETWEEN TIMESTAMP '2024-01-02 00:00:00'" in between
    assert 'ORDER BY "_src"."_mf_idx" ASC' in between
    before = ctx.dt.before("created_at", "2024-01-04")
    assert "TIMESTAMP '2024-01-04 00:00:00'" in before
    after = ctx.dt.after("created_at", "2024-01-04")
    assert " > TIMESTAMP '2024-01-04 00:00:00'" in after
    year = ctx.dt.select_year("created_at", [2024])
    assert 'EXTRACT(YEAR FROM "_src"."created_at") IN (2024)' in year
    month = ctx.dt.select_month("created_at", 1)
    assert 'EXTRACT(MONTH FROM "_src"."created_at") IN (1)' in month


def test_resample_asfreq_and_add_offset_sql():
    ctx = FakeContextManager()
    resampled = ctx.dt.resample("created_at", "ME")
    assert "DATE_TRUNC('month'," in resampled
    assert "COUNT(*) AS" in resampled
    assert "GROUP BY" in resampled
    assert "ORDER BY" in resampled
    asfreq = ctx.dt.asfreq("created_at", "day")
    assert "generate_series" in asfreq
    assert "g.bucket" in asfreq
    offset = ctx.dt.add_offset("created_at", months=1)
    assert 'AS "dt_created_at_offset"' in offset
    assert "INTERVAL '1 months'" in offset
    bday = ctx.dt.add_offset("created_at", days=5, business_day=True)
    assert "GREATEST(" in bday


def test_datetime_validation_errors():
    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="not found"):
        ctx.dt.year("missing")
    with pytest.raises(OperationError, match="reserved"):
        ctx.dt.year("_mf_idx")
    with pytest.raises(OperationError, match="Unsupported datetime field"):
        ctx.dt.extract("created_at", "century")
    with pytest.raises(OperationError, match="floor unit"):
        ctx.dt.floor("created_at", "fortnight")
    with pytest.raises(OperationError, match="freq"):
        ctx.dt.resample("created_at", "fortnight")
    with pytest.raises(OperationError, match="1..12"):
        ctx.dt.select_month("created_at", [13])
    with pytest.raises(OperationError, match="errors"):
        ctx.dt.to_datetime("created_at", errors="ignore")
    with pytest.raises(OperationError, match="either column or value"):
        ctx.dt.from_timestamp()
    with pytest.raises(OperationError, match="at least one offset"):
        ctx.dt.add_offset("created_at")
    with pytest.raises(OperationError, match="business_day"):
        ctx.dt.add_offset("created_at", days=1, business_day=True, months=1)
    with pytest.raises(OperationError, match="asfreq"):
        ctx.dt.asfreq("created_at", "day", method="ffill")


def test_datetime_uses_metadata_only():
    ctx = FakeContextManager()
    ctx.dt.year("created_at")
    ctx.dt.between("created_at", "2024-01-01", "2024-01-02")
    ctx.dt.ceil("created_at", "month")
    assert all(call[0] == "get_column_types" for call in ctx._adapter.calls)
    assert len(ctx._adapter.calls) == 3
