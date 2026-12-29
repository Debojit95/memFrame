"""Scaling transforms compile to standalone SQL projections."""

import pytest

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from tests.unit.sqlbuilder_helpers import FakeContextManager

OPS = [
    "scale", "minmax", "robust_scale", "robust", "maxabs_scale",
    "maxabs", "normalize", "log_transform", "quantile_transform",
    "power_transform", "power",
]


def test_scaling_operations_registered():
    assert not [name for name in OPS if not dispatch.is_registered(name)]


def test_scale_minmax_maxabs_normalize_sql():
    ctx = FakeContextManager()
    scale = ctx.scale("x")
    assert '"transformed_x_standardized"' in scale
    assert "AVG(" in scale and "STDDEV_POP(" in scale
    assert "NULLIF(" in scale

    minmax = ctx.minmax("x")
    assert '"transformed_x_minmax"' in minmax
    assert "MIN(" in minmax and "MAX(" in minmax

    maxabs = ctx.maxabs_scale("x")
    assert '"transformed_x_maxabs"' in maxabs
    assert "MAX(ABS(" in maxabs

    norm = ctx.normalize("x")
    assert '"transformed_x_normalized"' in norm
    assert "NULLIF(ABS(" in norm


def test_robust_log_quantile_power_sql():
    ctx = FakeContextManager()
    robust = ctx.robust_scale("x")
    assert '"transformed_x_robust"' in robust
    assert "QUANTILE_CONT(" in robust

    log = ctx.log_transform("x")
    assert '"transformed_x_log"' in log
    assert "LN(" in log
    log10 = ctx.log_transform("x", base="10")
    assert "LOG10(" in log10
    log2 = ctx.log_transform("x", base="2")
    assert "LN(" in log2 and "/ LN(2)" in log2

    quantile = ctx.quantile_transform("x")
    assert '"transformed_x_quantile"' in quantile
    assert "RANK() OVER" in quantile

    power = ctx.power_transform("x")
    assert '"transformed_x_power"' in power
    assert "SIGN(" in power and "POWER(ABS(" in power
    boxcox = ctx.power_transform("x", method="box-cox")
    assert "POWER(" in boxcox and "0.5" in boxcox


def test_scaling_clickhouse_dialects():
    ch = FakeContextManager(dialect="clickhouse")
    assert "toFloat64(`_src`.`x`)" in ch.scale("x")
    assert "stddevPop(" in ch.scale("x")
    assert "log((" in ch.log_transform("x")


def test_scaling_validation():
    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="not found"):
        ctx.scale("missing")
    with pytest.raises(OperationError, match="reserved"):
        ctx.scale("_mf_idx")
    with pytest.raises(OperationError, match="Unsupported log base"):
        ctx.log_transform("x", base="weird")
    with pytest.raises(OperationError, match="epsilon"):
        ctx.log_transform("x", epsilon="bad")
    with pytest.raises(OperationError, match="uniform"):
        ctx.quantile_transform("x", output="normal")
    with pytest.raises(OperationError, match="power method"):
        ctx.power_transform("x", method="unknown")


def test_scaling_metadata_only():
    ctx = FakeContextManager()
    ctx.scale("x")
    ctx.minmax("x")
    ctx.robust_scale("x")
    assert all(call[0] == "get_column_types" for call in ctx._adapter.calls)
    assert len(ctx._adapter.calls) == 3
