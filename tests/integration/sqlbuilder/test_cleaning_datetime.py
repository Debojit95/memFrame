"""Compiled datetime cleaning queries roundtrip through run_sql."""

import datetime


def _date_ctx(mf):
    return mf.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "d": [
                datetime.date(2023, 12, 31),
                datetime.date(2024, 1, 1),
                datetime.date(2024, 6, 1),
                datetime.date(2025, 1, 1),
            ],
        },
        filename="sqlbuilder_cleaning_date",
    )


def test_clip_dates_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _date_ctx(mf)
    tables_before = mf.list_tables()
    clipped = mf.run_sql(
        ctx.clip_dates("d", min_dt="2024-01-01", max_dt="2024-12-31")
    )
    values = clipped["cleaned_d_range_filtered"].tolist()
    assert values[0] is None or str(values[0]) == "NaT"
    assert str(values[1])[:10] == "2024-01-01"
    assert str(values[2])[:10] == "2024-06-01"
    assert values[3] is None or str(values[3]) == "NaT"
    assert mf.list_tables() == tables_before
