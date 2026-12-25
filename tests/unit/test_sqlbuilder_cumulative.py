"""Cumulative operations compile to window-function projections."""

import pytest

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from tests.unit.sqlbuilder_helpers import FakeContextManager

OPERATIONS = [
    "cumsum", "cumprod", "cummax", "cummin",
    "cummean", "cumcount", "cumstd", "cumvar",
]


def test_all_cumulative_operations_registered():
    assert not [name for name in OPERATIONS if not dispatch.is_registered(name)]


def test_cumsum_default_and_custom_order():
    ctx = FakeContextManager()
    sql = ctx.cumsum("x")
    assert sql.startswith(
        'SELECT "id", "grp", "x", "y", "created_at", "cum_x_sum" FROM ('
    )
    assert (
        'SUM("_src"."x") OVER (ORDER BY "_src"."_mf_idx" '
        'ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS "cum_x_sum"'
        in sql
    )
    assert "_mf_idx" not in sql.split(" FROM ", 1)[0]

    ordered = ctx.cumsum("x", order_col=["id", "x"])
    assert (
        'OVER (ORDER BY "_src"."id", "_src"."x" '
        'ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)'
        in ordered
    )


def test_cumulative_operation_specific_windows():
    ctx = FakeContextManager()
    assert "MAX(\"_src\".\"x\") OVER" in ctx.cummax("x")
    assert "MIN(\"_src\".\"x\") OVER" in ctx.cummin("x")
    assert "AVG(\"_src\".\"x\") OVER" in ctx.cummean("x")
    assert "COUNT(\"_src\".\"x\") OVER" in ctx.cumcount("x")
    assert "STDDEV_POP(\"_src\".\"x\") OVER" in ctx.cumstd("x")
    assert "VAR_POP(\"_src\".\"x\") OVER" in ctx.cumvar("x")
    assert (
        'EXP(SUM(LN(NULLIF("_src"."x", 0))) OVER '
        '(ORDER BY "_src"."_mf_idx" '
        'ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW))'
        in ctx.cumprod("x")
    )


def test_cumulative_clickhouse_dialect_functions():
    ch = FakeContextManager(dialect="clickhouse")
    assert "stddevPop(`_src`.`x`) OVER" in ch.cumstd("x")
    assert "varPop(`_src`.`x`) OVER" in ch.cumvar("x")
    sql = ch.cumsum("x")
    assert 'AS `cum_x_sum`' in sql
    assert "ORDER BY `_src`.`_mf_idx`" in sql


def test_cumulative_validation():
    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="not found"):
        ctx.cumsum("missing")
    with pytest.raises(OperationError, match="not found"):
        ctx.cumsum("x", order_col="missing")
    with pytest.raises(OperationError, match="at least one"):
        ctx.cumsum("x", order_col=[])
    with pytest.raises(OperationError, match="reserved"):
        ctx.cumsum("_mf_idx")
    with pytest.raises(OperationError, match="reserved"):
        ctx.cumsum("x", order_col="_mf_idx")


def test_cumulative_uses_metadata_only():
    ctx = FakeContextManager()
    ctx.cumsum("x")
    assert ctx._adapter.calls == [("get_column_types", "sales", "main")]
