"""Binning transforms compile to standalone SQL projections."""

import pytest

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from tests.unit.sqlbuilder_helpers import FakeContextManager


def test_binning_operations_registered():
    assert all(dispatch.is_registered(name) for name in ("bin", "cut", "qcut"))


def test_uniform_and_quantile_bin_sql():
    ctx = FakeContextManager()
    uniform = ctx.bin("x", bins=3)
    assert '"transformed_x_binned"' in uniform
    assert "MIN(" in uniform and "MAX(" in uniform
    assert "OVER ()" in uniform and "LEAST(3" in uniform
    assert "'missing'" in uniform

    cut = ctx.cut("x", bins=3)
    assert '"transformed_x_binned"' in cut

    quantile = ctx.qcut("x", bins=4)
    assert '"transformed_x_binned"' in quantile
    assert "ELSE 'missing'" in quantile
    assert quantile.count("bin_") >= 4
    assert quantile.count("QUANTILE_CONT(") >= 5


def test_binning_dialects_and_validation():
    pg = FakeContextManager(dialect="postgres")
    pg_sql = pg.bin("x", bins=2, strategy="quantile")
    assert "PERCENTILE_CONT(" in pg_sql
    assert "WITHIN GROUP" in pg_sql

    ch = FakeContextManager(dialect="clickhouse")
    ch_bin = ch.bin("x", bins=2)
    assert "toFloat64(" in ch_bin
    assert "concat('bin_', toString(toInt64(" in ch_bin
    ch_q = ch.qcut("x", bins=2)
    assert "quantile(" in ch_q

    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="bins"):
        ctx.bin("x", bins=1)
    with pytest.raises(OperationError, match="strategy"):
        ctx.bin("x", strategy="weird")
    with pytest.raises(OperationError, match="not found"):
        ctx.bin("missing")


def test_binning_metadata_only():
    ctx = FakeContextManager()
    ctx.bin("x")
    ctx.qcut("x", 4)
    assert all(call[0] == "get_column_types" for call in ctx._adapter.calls)
    assert len(ctx._adapter.calls) == 2
