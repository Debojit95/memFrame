"""Window operations compile to standalone SQL projections."""

import pytest

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from tests.unit.sqlbuilder_helpers import FakeContextManager


def test_window_operations_registered():
    for name in ("rolling", "expanding", "ewm"):
        assert dispatch.is_registered(name)


def test_rolling_mean_sum_and_min_periods_sql():
    ctx = FakeContextManager()
    sql = ctx.rolling("x", 2, "mean")
    assert 'AVG("_src"."x") OVER (' in sql
    assert 'ROWS BETWEEN 1 PRECEDING AND CURRENT ROW' in sql
    assert 'CASE WHEN COUNT("_src"."x") OVER' in sql
    assert 'AS "x_rolling_mean_w2"' in sql

    multi = ctx.rolling("x", 3, ["sum", "mean"])
    assert '"x_rolling_sum_w3"' in multi
    assert '"x_rolling_mean_w3"' in multi
    assert 'SUM("_src"."x") OVER' in multi


def test_rolling_custom_order_center_and_closed():
    ctx = FakeContextManager()
    sql = ctx.rolling("x", 3, "mean", order_by="id", center=True, min_periods=1)
    assert 'ORDER BY "_src"."id"' in sql
    assert "ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING" in sql
    assert ">= 1" in sql
    left = ctx.rolling("x", 2, "mean", closed="left", min_periods=1)
    assert "ROWS BETWEEN 2 PRECEDING AND 1 PRECEDING" in left


def test_expanding_sql():
    ctx = FakeContextManager()
    sql = ctx.expanding("x", ["sum", "std"], order_by="id", min_periods=2)
    assert 'SUM("_src"."x") OVER (ORDER BY "_src"."id" ' in sql
    assert "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW" in sql
    assert "STDDEV_SAMP" in sql
    assert 'AS "x_expanding_sum"' in sql
    assert 'AS "x_expanding_std"' in sql


def test_ewm_sql_and_clickhouse_variants():
    ctx = FakeContextManager()
    sql = ctx.ewm("x", span=2, func="mean")
    assert 'ROW_NUMBER() OVER (ORDER BY "_src"."_mf_idx") AS "_mf_rn"' in sql
    assert "POWER(" in sql
    assert "SUM(" in sql
    assert 'AS "x_ewm_mean"' in sql
    with pytest.raises(OperationError, match="Provide one of"):
        ctx.ewm("x")

    ch = FakeContextManager(dialect="clickhouse")
    ch_sql = ch.rolling("x", 2, "std")
    assert "stddevSamp(`_src`.`x`)" in ch_sql


def test_window_validation():
    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="function"):
        ctx.rolling("x", 2)
    with pytest.raises(OperationError, match="positive integer"):
        ctx.rolling("x", 0, "mean")
    with pytest.raises(OperationError, match="time-based"):
        ctx.rolling("x", "3D", "mean")
    with pytest.raises(OperationError, match="Unsupported window function"):
        ctx.rolling("x", 2, "nope")
    with pytest.raises(OperationError, match="min_periods"):
        ctx.rolling("x", 2, "mean", min_periods=3)
    with pytest.raises(OperationError, match="win_type"):
        ctx.rolling("x", 2, "mean", win_type="gaussian")
    with pytest.raises(OperationError, match="not found"):
        ctx.rolling("missing", 2, "mean")
    with pytest.raises(OperationError, match="reserved"):
        ctx.rolling("_mf_idx", 2, "mean")
    with pytest.raises(OperationError, match="ewm function"):
        ctx.ewm("x", span=2, func="median")


def test_window_only_uses_metadata():
    ctx = FakeContextManager()
    ctx.rolling("x", 2, "mean")
    ctx.expanding("x", "sum")
    ctx.ewm("x", span=2)
    assert all(call[0] == "get_column_types" for call in ctx._adapter.calls)
    assert len(ctx._adapter.calls) == 3
