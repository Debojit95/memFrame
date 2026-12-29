"""Group-by cumulative operations compile to partitioned window projections."""

import pytest

from memframe.exceptions import OperationError
from tests.unit.sqlbuilder_helpers import FakeContextManager

OPS = ["cumsum", "cumprod", "cummax", "cummin", "cummean", "cumcount", "cumstd", "cumvar"]


def test_all_groupby_cumulative_operations_compile():
    ctx = FakeContextManager()
    for op in OPS:
        sql = getattr(ctx.groupby("grp"), op)("x")
        assert '"cum_x_' in sql
        assert 'PARTITION BY "_src"."grp"' in sql
        assert "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW" in sql
        assert "x" in sql


def test_cumsum_default_order_and_custom_order():
    ctx = FakeContextManager()
    sql = ctx.groupby("grp").cumsum("x")
    assert 'SUM("_src"."x") OVER (' in sql
    assert 'PARTITION BY "_src"."grp" ORDER BY "_src"."_mf_idx"' in sql
    assert 'AS "cum_x_sum_by_grp"' in sql

    ordered = ctx.groupby("grp").cumsum("x", order_col="id")
    assert 'ORDER BY "_src"."id"' in ordered
    assert '"cum_x_sum_by_grp_order_by_id"' in ordered


def test_groupby_cumulative_dialect_functions():
    ch = FakeContextManager(dialect="clickhouse")
    assert "stddevPop(`_src`.`x`)" in ch.groupby("grp").cumstd("x")
    assert "varPop(`_src`.`x`)" in ch.groupby("grp").cumvar("x")
    assert "EXP(SUM(LN(NULLIF(`_src`.`x`, 0)))" in ch.groupby("grp").cumprod("x")


def test_groupby_cumulative_validation():
    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="not found"):
        ctx.groupby("grp").cumsum("missing")
    with pytest.raises(OperationError, match="not found"):
        ctx.groupby("missing").cumsum("x")
    with pytest.raises(OperationError, match="at least one"):
        ctx.groupby("grp").cumsum("x", order_col=[])
    with pytest.raises(OperationError, match="reserved"):
        ctx.groupby("grp").cumsum("_mf_idx")


def test_groupby_cumulative_metadata_only():
    ctx = FakeContextManager()
    ctx.groupby("grp").cumsum("x")
    assert ctx._adapter.calls == [("get_column_types", "sales", "main")]
