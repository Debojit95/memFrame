"""Compiled group-by aggregate queries roundtrip through run_sql."""

import pytest


def _group_ctx(mf):
    return mf.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "grp": ["a", "a", "b", "b", "b"],
            "x": [10.0, 20.0, 30.0, 40.0, 50.0],
            "y": [1.0, 3.0, 5.0, 7.0, 9.0],
        },
        filename="sqlbuilder_groupby_stats",
    )


def test_groupby_mean_and_agg_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _group_ctx(mf)
    tables_before = mf.list_tables()

    mean = mf.run_sql(ctx.groupby("grp").mean("x")).sort_values("grp")
    assert mean["grp"].tolist() == ["a", "b"]
    assert mean["x_mean"].tolist() == [15.0, 40.0]

    agg = mf.run_sql(
        ctx.groupby("grp").agg({"x": ["sum", "mean"], "y": ["max"]})
    ).sort_values("grp")
    assert agg["x_sum"].tolist() == [30.0, 120.0]
    assert agg["x_mean"].tolist() == [15.0, 40.0]
    assert agg["y_max"].tolist() == [3.0, 9.0]

    count = mf.run_sql(ctx.groupby("grp").count("id")).sort_values("grp")
    assert count["id_count"].tolist() == [2, 3]

    direct = mf.run_sql(
        ctx.agg(group_cols="grp", agg_dict={"x": ["sum"], "y": ["max"]})
    ).sort_values("grp")
    assert direct["x_sum"].tolist() == [30.0, 120.0]
    assert direct["y_max"].tolist() == [3.0, 9.0]
    assert mf.list_tables() == tables_before


def test_groupby_map_feature_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _group_ctx(mf)
    mapped = mf.run_sql(ctx.groupby("grp").mean("x", map_feature=True))
    assert mapped["x"].tolist() == [10.0, 20.0, 30.0, 40.0, 50.0]
    assert mapped["x_mean"].tolist() == [15.0, 15.0, 40.0, 40.0, 40.0]
    source = ctx.run_sql("SELECT * FROM {table}")
    assert "x_mean" not in source.columns


def test_groupby_event_rate_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = mf.DataFrame(
        {
            "grp": ["a", "a", "b", "b"],
            "ts": [
                __import__("datetime").datetime(2024, 1, 1),
                __import__("datetime").datetime(2024, 1, 2),
                __import__("datetime").datetime(2024, 1, 1),
                __import__("datetime").datetime(2024, 1, 3),
            ],
        },
        filename="sqlbuilder_groupby_event",
    )
    result = mf.run_sql(
        ctx.groupby("grp").event_rate("ts", unit="day")
    ).sort_values("grp")
    assert result["cnt"].tolist() == [2, 2]
    assert result["event_rate"].tolist() == pytest.approx([2.0, 1.0])
