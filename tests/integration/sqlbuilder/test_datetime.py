"""Compiled datetime namespace queries roundtrip through run_sql."""

import datetime

import pytest


def _dt_ctx(mf):
    return mf.DataFrame(
        {
            "id": [1, 2, 3],
            "ts": [
                datetime.datetime(2024, 1, 1, 6, 30),
                datetime.datetime(2024, 2, 10, 12, 0),
                datetime.datetime(2024, 3, 20, 18, 45),
            ],
            "date_text": ["2024-01-01", "2024-02-10", "2024-03-20"],
        },
        filename="sqlbuilder_datetime",
    )


def test_datetime_extract_floor_and_flags_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _dt_ctx(mf)
    tables_before = mf.list_tables()

    year = mf.run_sql(ctx.dt.year("ts"))
    assert year["dt_ts_year"].tolist() == [2024, 2024, 2024]
    month = mf.run_sql(ctx.dt.month("ts"))
    assert month["dt_ts_month"].tolist() == [1, 2, 3]
    day = mf.run_sql(ctx.dt.day("ts"))
    assert day["dt_ts_day"].tolist() == [1, 10, 20]
    hour = mf.run_sql(ctx.dt.hour("ts"))
    assert hour["dt_ts_hour"].tolist() == [6, 12, 18]
    assert mf.run_sql(ctx.dt.day_name("ts"))["dt_ts_day_name"].tolist() == [
        "Monday", "Saturday", "Wednesday"
    ]
    assert mf.run_sql(ctx.dt.month_name("ts"))["dt_ts_month_name"].tolist() == [
        "January", "February", "March"
    ]

    floored = mf.run_sql(ctx.dt.floor("ts", "month"))
    assert [value.month for value in floored["dt_ts_floor_month"]] == [1, 2, 3]
    ceiled = mf.run_sql(ctx.dt.ceil("ts", "month"))
    assert [value.month for value in ceiled["dt_ts_ceil_month"]] == [2, 3, 4]
    rounded = mf.run_sql(ctx.dt.round("ts", "day"))
    assert [value.day for value in rounded["dt_ts_round_day"]] == [1, 11, 21]

    normalized = mf.run_sql(ctx.dt.normalize("ts"))
    assert [value.hour for value in normalized["dt_ts_normalize"]] == [0, 0, 0]

    flags = mf.run_sql(ctx.dt.is_weekend("ts"))
    assert flags["dt_ts_is_weekend"].tolist() == [False, True, False]
    assert mf.run_sql(ctx.dt.days_in_month("ts"))["dt_ts_days_in_month"].tolist() == [
        31, 29, 31
    ]
    assert mf.run_sql(ctx.dt.is_month_start("ts"))["dt_ts_is_month_start"].tolist() == [
        True, False, False
    ]

    assert mf.list_tables() == tables_before


def test_datetime_format_parse_timestamp_and_arithmetic_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _dt_ctx(mf)

    formatted = mf.run_sql(ctx.dt.strftime("ts", "%Y-%m"))
    assert formatted["dt_ts_strftime"].tolist() == [
        "2024-01", "2024-02", "2024-03"
    ]
    parsed = mf.run_sql(ctx.dt.strptime("date_text", "%Y-%m-%d"))
    assert [value.day for value in parsed["dt_date_text_strptime"]] == [1, 10, 20]
    converted = mf.run_sql(ctx.dt.to_datetime("date_text"))
    assert [value.month for value in converted["dt_date_text_todatetime"]] == [1, 2, 3]

    ts_values = mf.run_sql(ctx.dt.timestamp("ts"))
    assert ts_values["dt_ts_timestamp"].tolist() == pytest.approx([
        datetime.datetime(2024, 1, 1, 6, 30).timestamp(),
        datetime.datetime(2024, 2, 10, 12, 0).timestamp(),
        datetime.datetime(2024, 3, 20, 18, 45).timestamp(),
    ])
    from_value = mf.run_sql(ctx.dt.from_timestamp(value=1700000000))
    assert from_value["dt_value_fromtimestamp"].iloc[0] == datetime.datetime(2023, 11, 14, 22, 13, 20)

    added = mf.run_sql(ctx.dt.add("ts", "1 day"))
    assert added["dt_ts_add"].iloc[0] == datetime.datetime(2024, 1, 2, 6, 30)
    subtracted = mf.run_sql(ctx.dt.sub("ts", "2 hours"))
    assert subtracted["dt_ts_sub"].iloc[0] == datetime.datetime(2024, 1, 1, 4, 30)
    replaced = mf.run_sql(ctx.dt.replace("ts", year=2025))
    assert replaced["dt_ts_replace"].dt.year.tolist() == [2025, 2025, 2025]
    offset = mf.run_sql(ctx.dt.add_offset("ts", months=1))
    assert offset["dt_ts_offset"].dt.month.tolist() == [2, 3, 4]

    diff = mf.run_sql(ctx.dt.diff("ts", "ts", "day"))
    assert diff["dt_ts_ts_diff_day"].tolist() == [0.0, 0.0, 0.0]


def test_datetime_filtering_and_resample_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _dt_ctx(mf)

    between = mf.run_sql(
        ctx.dt.between("ts", "2024-01-15", "2024-03-01")
    )
    assert between["id"].tolist() == [2]
    before = mf.run_sql(ctx.dt.before("ts", "2024-02-01"))
    assert before["id"].tolist() == [1]
    after = mf.run_sql(ctx.dt.after("ts", "2024-02-01"))
    assert after["id"].tolist() == [2, 3]
    years = mf.run_sql(ctx.dt.select_year("ts", 2024))
    assert years["id"].tolist() == [1, 2, 3]
    months = mf.run_sql(ctx.dt.select_month("ts", [2]))
    assert months["id"].tolist() == [2]

    resampled = mf.run_sql(ctx.dt.resample("ts", "month"))
    assert resampled["value"].tolist() == [1, 1, 1]
    asfreq = mf.run_sql(ctx.dt.asfreq("ts", "month"))
    assert len(asfreq) == 3
    assert asfreq["ts"].dt.month.tolist() == [1, 2, 3]
