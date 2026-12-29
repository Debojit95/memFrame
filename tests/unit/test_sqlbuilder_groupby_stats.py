"""Group-by aggregate operations compile to grouped SQL."""

import pytest

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from tests.unit.sqlbuilder_helpers import FakeContextManager

STATS_OPS = [
    "agg", "sum", "mean", "min", "max", "count", "median", "mode",
    "std", "var", "sem", "nunique", "range", "product", "event_rate",
]


def test_all_groupby_stats_operations_registered():
    missing = [
        name for name in STATS_OPS
        if not dispatch.is_registered(name, namespace="groupby")
    ]
    assert missing == []


def test_groupby_mean_and_agg_sql():
    ctx = FakeContextManager()
    sql = ctx.groupby("grp").mean("x")
    assert sql.startswith(
        'SELECT "_src"."grp", AVG("_src"."x") AS "x_mean" FROM ('
    )
    assert 'GROUP BY "_src"."grp"' in sql
    assert 'ORDER BY "_src"."grp"' in sql

    agg = ctx.groupby("grp").agg({"x": ["sum", "mean"], "y": ["min"]})
    assert 'SUM("_src"."x") AS "x_sum"' in agg
    assert 'AVG("_src"."x") AS "x_mean"' in agg
    assert 'MIN("_src"."y") AS "y_min"' in agg

    direct = ctx.agg(group_cols=["grp"], agg_dict={"x": ["sum", "mean"]})
    assert direct == ctx.groupby("grp").agg({"x": ["sum", "mean"]})
    direct_str = ctx.agg(group_cols="grp", agg_dict={"x": ["sum"]})
    assert 'SUM("_src"."x") AS "x_sum"' in direct_str
    mapped = ctx.agg(
        group_cols="grp",
        agg_dict={"x": ["mean"]},
        map_feature=True,
    )
    assert 'OVER (PARTITION BY "_src"."grp")' in mapped


def test_groupby_multiple_groups_and_case_resolution():
    ctx = FakeContextManager()
    sql = ctx.groupby("GRP", "ID").sum("X")
    assert '"grp"' in sql and '"id"' in sql
    assert 'SUM("_src"."x") AS "x_sum"' in sql


def test_groupby_map_feature_uses_window_aggregates():
    ctx = FakeContextManager()
    sql = ctx.groupby("grp").mean("x", map_feature=True)
    assert sql.startswith('SELECT "id", "grp", "x"')
    assert 'AS "x_mean"' in sql
    assert 'OVER (PARTITION BY "_src"."grp")' in sql
    assert "_mf_idx" not in sql.split(" FROM ", 1)[0]


def test_groupby_dialect_functions():
    pg = FakeContextManager(dialect="postgres")
    assert "PERCENTILE_CONT(0.5)" in pg.groupby("grp").median("x")
    assert "MODE() WITHIN GROUP" in pg.groupby("grp").mode("grp")
    ch = FakeContextManager(dialect="clickhouse")
    assert "stddevPop(" in ch.groupby("grp").std("x")
    assert "topK(1)(" in ch.groupby("grp").mode("grp")
    assert "event_rate" in ch.groupby("grp").event_rate("created_at")


def test_groupby_event_rate_sql():
    ctx = FakeContextManager()
    sql = ctx.groupby("grp").event_rate("created_at", unit="hour")
    assert 'AS "cnt"' in sql
    assert 'AS "event_rate"' in sql
    assert "3600" in sql
    assert 'WHERE "_src"."created_at" IS NOT NULL' in sql


def test_groupby_stats_validation():
    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="group-by"):
        ctx.agg(group_cols=[], agg_dict={"x": ["sum"]})
    with pytest.raises(OperationError, match="mapping"):
        ctx.agg(group_cols="grp", agg_dict="nope")
    with pytest.raises(OperationError, match="Unsupported group-by stat"):
        ctx.groupby("grp").agg({"x": ["nope"]})
    with pytest.raises(OperationError, match="non-empty mapping"):
        ctx.groupby("grp").agg({})
    with pytest.raises(OperationError, match="not found"):
        ctx.groupby("grp").mean("missing")
    with pytest.raises(OperationError, match="reserved"):
        ctx.groupby("_mf_idx").mean("x")
    with pytest.raises(OperationError, match="not found"):
        ctx.groupby("missing").mean("x")


def test_groupby_stats_use_metadata_only():
    ctx = FakeContextManager()
    ctx.groupby("grp").mean("x")
    ctx.groupby("grp").agg({"x": ["sum"]})
    assert all(call[0] == "get_column_types" for call in ctx._adapter.calls)
    assert len(ctx._adapter.calls) == 2
