"""Compiled comparison projections roundtrip through run_sql."""

import datetime


def test_compare_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = mf.DataFrame(
        {
            "id": [1, 2, 3],
            "x": [10.0, 20.0, 30.0],
            "y": [20.0, 15.0, 30.0],
            "grp": ["a", "b", "c"],
            "grp2": ["a", "z", "c"],
            "ts1": [
                datetime.datetime(2024, 1, 1),
                datetime.datetime(2024, 1, 3),
                datetime.datetime(2024, 1, 5),
            ],
            "ts2": [
                datetime.datetime(2024, 1, 2),
                datetime.datetime(2024, 1, 2),
                datetime.datetime(2024, 1, 4),
            ],
        },
        filename="sqlbuilder_compare",
    )
    tables_before = mf.list_tables()

    numeric = mf.run_sql(ctx.compare("x >= y"))
    assert numeric["cmp_x_ge_y"].tolist() == [False, True, True]
    assert "_mf_idx" not in numeric.columns

    categorical = mf.run_sql(ctx.compare("grp", "grp2", "=="))
    assert categorical["cmp_grp_eq_grp2"].tolist() == [True, False, True]

    dates = mf.run_sql(ctx.compare("ts1", "ts2", "<"))
    assert dates["cmp_ts1_lt_ts2"].tolist() == [True, False, False]

    source = ctx.run_sql("SELECT * FROM {table}")
    assert "cmp_x_ge_y" not in source.columns
    assert mf.list_tables() == tables_before
