"""Compiled chain queries roundtrip through run_sql."""

import pytest


def test_chain_filter_head_mean_roundtrip(builder_env):
    mf, ctx = builder_env
    tables_before = mf.list_tables()

    sql = ctx.chain().filter("x >= 30").head(2).mean("x").run()
    assert sql.startswith("WITH ")
    assert mf.run_sql(sql) == pytest.approx(35.0)
    assert mf.list_tables() == tables_before


def test_chain_sort_head_and_assign_roundtrip(builder_env):
    mf, ctx = builder_env

    sorted_sql = (
        ctx.chain()
        .sort_values("x", ascending=False)
        .head(2)
        .to_sql()
    )
    result = mf.run_sql(sorted_sql)
    assert result["id"].tolist() == [5, 4]
    assert result["x"].tolist() == [50.0, 40.0]

    assigned_sql = (
        ctx.chain()
        .assign("double", "mul", "id", 2)
        .filter("double >= 6")
        .head(2)
        .run()
    )
    assigned = mf.run_sql(assigned_sql)
    assert assigned["id"].tolist() == [3, 4]
    assert assigned["double"].tolist() == [6, 8]
    source = ctx.run_sql("SELECT * FROM {table}")
    assert "double" not in source.columns


def test_chain_cumulative_and_comparison_roundtrip(builder_env):
    mf, ctx = builder_env

    cumulative = mf.run_sql(
        ctx.chain().cumsum("x").head(3).run()
    )
    assert cumulative["cum_x_sum"].tolist() == [10.0, 30.0, 60.0]

    compared = mf.run_sql(
        ctx.chain().compare("x", "x", ">").to_sql()
    )
    assert compared["cmp_x_gt_x"].tolist() == [False] * 5


def test_chain_run_many_and_collect_behavior(builder_env):
    mf, ctx = builder_env
    base = ctx.chain().filter("x >= 30")
    sqls = base.run_many(base.head(1), base.head(2))
    assert len(sqls) == 3
    all_rows = mf.run_sql(sqls[0])
    first = mf.run_sql(sqls[1])
    second = mf.run_sql(sqls[2])
    assert all_rows["id"].tolist() == [3, 4, 5]
    assert first["id"].tolist() == [3]
    assert second["id"].tolist() == [3, 4]
    assert base.to_sql().startswith("SELECT ")
