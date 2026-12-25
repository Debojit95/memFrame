"""Compile lazy chained operations into one SQL statement."""

import asyncio

import pytest

from memframe.exceptions import OperationError
from tests.unit.sqlbuilder_helpers import FakeContextManager


def _builder_ctx():
    return FakeContextManager()


def test_chain_to_sql_produces_cte_query():
    ctx = _builder_ctx()
    chain = ctx.chain().filter("x >= 30").head(2).mean("x")
    sql = chain.to_sql()
    assert sql.startswith('WITH "_mf_step_0" AS (')
    assert '" _mf_step_1"' not in sql
    assert "AVG(" in sql
    assert "LIMIT 2" in sql
    assert "_mf_idx" not in sql.split("SELECT", 1)[-1].split(" FROM ")[0]


def test_chain_run_returns_sql_in_builder_mode():
    ctx = _builder_ctx()
    chain = ctx.chain().filter("x >= 30").head(2).mean("x")
    assert chain.run() == chain.to_sql()
    assert asyncio.run(chain.arun()) == chain.to_sql()


def test_chain_to_sql_is_available_without_builder_mode():
    ctx = FakeContextManager(sql_builder=False)
    sql = ctx.chain().filter("x >= 30").head(2).to_sql()
    assert sql.startswith('WITH "_mf_step_0" AS (')
    assert "LIMIT 2" in sql


def test_chain_assign_renames_generated_column():
    ctx = _builder_ctx()
    sql = (
        ctx.chain()
        .assign("double", "mul", "id", 2)
        .filter("double >= 6")
        .head(2)
        .run()
    )
    assert '"id_mul__2" AS "double"' in sql
    assert '"double" >= 6.0' in sql


def test_chain_combines_sort_cumulative_and_comparison():
    ctx = _builder_ctx()
    sql = (
        ctx.chain()
        .sort_values("x", ascending=False)
        .head(2)
        .cumsum("x")
        .compare("x", "y", ">")
        .to_sql()
    )
    assert "ORDER BY" in sql
    assert "SUM(" in sql
    assert "cum_x_sum" in sql
    assert "cmp_x_gt_y" in sql


def test_chain_run_many_and_collect_in_builder_mode():
    ctx = _builder_ctx()
    base = ctx.chain().filter("x >= 30")
    sqls = base.run_many(base.head(1), base.head(2))
    assert len(sqls) == 3
    assert all(isinstance(sql, str) and "SELECT" in sql for sql in sqls)
    with pytest.raises(OperationError, match="collect"):
        base.collect()


def test_chain_validation_errors():
    ctx = _builder_ctx()
    with pytest.raises(OperationError, match="empty chain"):
        ctx.chain().to_sql()
    with pytest.raises(OperationError, match="sql_builder"):
        ctx.chain().merge("other").to_sql()
    with pytest.raises(AttributeError):
        ctx.chain().not_a_real_op
