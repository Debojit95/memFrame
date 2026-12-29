"""Encoding transforms compile to standalone SQL projections."""

import pytest

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from tests.unit.sqlbuilder_helpers import FakeContextManager


def test_encoding_operations_registered():
    ops = (
        "ordinal_encode", "ordinal", "label_encode", "frequency_encode",
        "target_encode", "binarize", "cyclical_encode", "onehot",
        "get_dummies",
    )
    assert all(dispatch.is_registered(name) for name in ops)


def test_ordinal_label_frequency_target_sql():
    ctx = FakeContextManager()

    ordinal = ctx.ordinal_encode("grp")
    assert '"transformed_grp_ordinal"' in ordinal
    assert "DENSE_RANK() OVER" in ordinal and "NULLS LAST" in ordinal
    assert ctx.ordinal("grp") == ordinal

    label = ctx.label_encode("grp")
    assert '"transformed_grp_label"' in label
    assert "LEFT JOIN" in label and "ORDER BY COUNT(*) DESC" in label

    freq = ctx.frequency_encode("grp")
    assert '"transformed_grp_freq"' in freq
    assert "COUNT(*) OVER (PARTITION BY" in freq
    assert "CAST(COUNT(*) OVER" in freq

    target = ctx.target_encode("grp", "x")
    assert '"transformed_grp_target"' in target
    assert "AVG(" in target and "PARTITION BY" in target
    assert "+ 10" in target


def test_binarize_and_cyclical_sql():
    ctx = FakeContextManager()
    by_value = ctx.binarize("grp", value="b")
    assert '"transformed_grp_is_b"' in by_value
    assert 'WHEN "_src"."grp" = \'b\' THEN 1 ELSE 0 END' in by_value
    assert "IS NOT NULL THEN 1 ELSE 0" in ctx.binarize("grp")

    conditioned = ctx.binarize("x", condition="> 2")
    assert "transformed_x___2" in conditioned
    assert 'WHEN "_src"."x" > 2 THEN 1 ELSE 0 END' in conditioned

    cyclical = ctx.cyclical_encode(
        "created_at", features=["month", "dow", "unknown"]
    )
    assert '"transformed_created_at_month_sin"' in cyclical
    assert '"transformed_created_at_month_cos"' in cyclical
    assert '"transformed_created_at_dow_sin"' in cyclical
    assert "unknown" not in cyclical
    assert "EXTRACT(MONTH FROM" in cyclical
    assert "EXTRACT(DOW FROM" in cyclical


def test_encoding_dialects_and_validation():
    ch = FakeContextManager(dialect="clickhouse")
    ordinal = ch.ordinal_encode("grp")
    assert "DENSE_RANK()" in ordinal
    freq = ch.frequency_encode("grp")
    assert "toFloat64(" in freq
    cyclical = ch.cyclical_encode("created_at", features=["hour"])
    assert "Nullable(DateTime64(6))" in cyclical
    assert "toHour(" in cyclical and "sin(" in cyclical

    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="onehot"):
        ctx.onehot("grp")
    with pytest.raises(OperationError, match="features"):
        ctx.cyclical_encode("created_at", features=[])
    with pytest.raises(OperationError, match="not found"):
        ctx.ordinal_encode("missing")
    with pytest.raises(OperationError, match="not found"):
        ctx.target_encode("grp", "missing")


def test_encoding_metadata_only():
    ctx = FakeContextManager()
    ctx.ordinal_encode("grp")
    ctx.label_encode("grp")
    ctx.frequency_encode("grp")
    ctx.target_encode("grp", "x")
    ctx.binarize("grp", value="b")
    ctx.cyclical_encode("created_at", features=["month"])
    assert all(call[0] == "get_column_types" for call in ctx._adapter.calls)
    assert len(ctx._adapter.calls) == 6
