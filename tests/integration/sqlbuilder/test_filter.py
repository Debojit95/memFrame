"""Compiled filter queries execute directly through run_sql."""

import asyncio

from memframe.core.analytix.filter.filter_I import F


def test_filter_sql_roundtrip_and_no_side_effects(builder_env):
    mf, ctx = builder_env
    tables_before = mf.list_tables()

    sql = ctx.filter("x >= 30", columns=["id", "x"])
    result = mf.run_sql(sql)

    assert list(result.columns) == ["id", "x"]
    assert result["id"].tolist() == [3, 4, 5]
    assert result["x"].tolist() == [30.0, 40.0, 50.0]

    assert mf.list_tables() == tables_before
    table, schema = asyncio.run(ctx._get_active_context())
    source = mf.run_sql(
        f'SELECT * FROM "{schema}"."{table}" ORDER BY "_mf_idx"'
    )
    assert source["x"].tolist() == [10.0, 20.0, 30.0, 40.0, 50.0]
    assert "filter_flag" not in source.columns


def test_filter_escaped_literal_roundtrip(builder_env):
    mf, ctx = builder_env
    sql = ctx.filter(F.cat.eq("grp", "O'Brien"), columns=["id", "grp"])
    result = mf.run_sql(sql)
    assert result["id"].tolist() == [5]
    assert result["grp"].tolist() == ["O'Brien"]


def test_no_chain_or_cache_tables_created(builder_env):
    mf, ctx = builder_env
    sql = ctx.filter("x > 0", columns=["id"])

    assert sql.startswith("SELECT")
    assert ";" not in sql
    tables = asyncio.run(mf._backend.fetch(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = 'memframe_cache' "
        "AND table_name LIKE 'chain_%'"
    ))
    assert tables == []
    assert isinstance(mf.run_sql("SELECT COUNT(*) FROM ( {} ) AS q".format(sql)), int)
