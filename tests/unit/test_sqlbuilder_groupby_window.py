"""Grouped rolling/expanding/EWM operations compile to partitioned SQL."""

import pytest

from memframe.exceptions import OperationError
from tests.unit.sqlbuilder_helpers import FakeContextManager


def test_grouped_rolling_mean_and_expanding():
    ctx = FakeContextManager()
    sql = ctx.groupby("grp").rolling(2).mean("x")
    assert 'PARTITION BY "_src"."grp"' in sql
    assert 'ORDER BY "_src"."_mf_idx" ROWS BETWEEN 1 PRECEDING AND CURRENT ROW' in sql
    assert '"x_rolling_mean_w2_by_grp"' in sql
    assert 'AVG("_src"."x") OVER' in sql

    expanded = ctx.groupby("grp").expanding(1).sum("x")
    assert 'ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW' in expanded
    assert '"x_expanding_sum_by_grp"' in expanded


def test_grouped_rolling_multi_agg_and_custom_order():
    ctx = FakeContextManager()
    sql = ctx.groupby("grp").rolling(3, order_by="id").agg("x", ["sum", "mean"])
    assert 'PARTITION BY "_src"."grp"' in sql
    assert 'ORDER BY "_src"."id"' in sql
    assert '"x_rolling_sum_w3_by_grp"' in sql
    assert '"x_rolling_mean_w3_by_grp"' in sql


def test_grouped_window_special_functions_and_ewm():
    ctx = FakeContextManager()
    assert '"x_rolling_first_w2_by_grp"' in ctx.groupby("grp").rolling(2).first("x")
    assert '"x_rolling_rank_w2_by_grp"' in ctx.groupby("grp").rolling(2).rank("x")
    quantile = ctx.groupby("grp").rolling(3).quantile("x", q=0.5)
    assert "QUANTILE_CONT(" in quantile
    median = ctx.groupby("grp").rolling(3).median("x")
    assert "MEDIAN(" in median

    ewm = ctx.groupby("grp").ewm(span=2).mean("x")
    assert 'PARTITION BY "_ewm_src"."grp"' in ewm
    assert 'AS "x_ewm_mean_by_grp"' in ewm
    assert "POWER(" in ewm


def test_grouped_window_dialect_functions_and_validation():
    ch = FakeContextManager(dialect="clickhouse")
    assert "stddevSamp(`_src`.`x`)" in ch.groupby("grp").rolling(2).std("x")
    assert "stddevSamp(`_src`.`x`)" in ch.groupby("grp").expanding(1).std("x")

    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="positive integer"):
        ctx.groupby("grp").rolling(0).mean("x")
    with pytest.raises(OperationError, match="time-based"):
        ctx.groupby("grp").rolling("3D").mean("x")
    with pytest.raises(OperationError, match="not found"):
        ctx.groupby("grp").rolling(2).mean("missing")
    with pytest.raises(OperationError, match="min_periods"):
        ctx.groupby("grp").rolling(2, min_periods=3).mean("x")
    with pytest.raises(OperationError, match="ewm function"):
        ctx.groupby("grp").ewm(span=2).agg("x", ["median"])
    with pytest.raises(OperationError, match="Provide one of"):
        ctx.groupby("grp").ewm().mean("x")


def test_grouped_window_metadata_only():
    ctx = FakeContextManager()
    ctx.groupby("grp").rolling(2).mean("x")
    ctx.groupby("grp").ewm(span=2).mean("x")
    assert all(call[0] == "get_column_types" for call in ctx._adapter.calls)
    assert len(ctx._adapter.calls) == 2
