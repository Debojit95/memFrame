"""Feature composition transforms compile to standalone SQL projections."""

import pytest

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from tests.unit.sqlbuilder_helpers import FakeContextManager


def test_composition_operations_registered():
    assert all(
        dispatch.is_registered(name)
        for name in ("poly", "interact", "map")
    )


def test_poly_and_interact_sql():
    ctx = FakeContextManager()
    poly = ctx.poly("x", degree=3)
    assert '"transformed_x_pow2"' in poly
    assert '"transformed_x_pow3"' in poly
    assert "POWER(" in poly and "IS NULL THEN NULL" in poly

    interact = ctx.interact("x", "y")
    assert '"transformed_x_y_interaction"' in interact
    assert (
        'CASE WHEN "_src"."x" IS NULL OR "_src"."y" IS NULL THEN NULL '
        'ELSE "_src"."x" * "_src"."y" END'
    ) in interact

    with pytest.raises(OperationError, match="degree"):
        ctx.poly("x", degree=1)
    with pytest.raises(OperationError, match="not found"):
        ctx.interact("x", "missing")


def test_map_sql_and_compatibility():
    ctx = FakeContextManager()
    mapped = ctx.map("x * 2", columns=["x"])
    assert '"mapped_x"' in mapped
    assert '"_src"."x" * 2' in mapped

    ignored = ctx.map("x * 2", na_action="ignore", columns=["x"])
    assert 'CASE WHEN "_src"."x" IS NULL THEN NULL' in ignored

    text = ctx.map("UPPER(x)", columns=["grp"])
    assert '"mapped_grp"' in text
    assert 'UPPER("_src"."grp")' in text

    with pytest.raises(OperationError, match="compatible"):
        ctx.map("x * 2", columns=["grp"])
    with pytest.raises(OperationError, match="compatible"):
        ctx.map("x * 2", columns=["missing"])
    with pytest.raises(OperationError, match="func"):
        ctx.map(123)
    with pytest.raises(OperationError, match="datetime_action"):
        ctx.map("x * 2", datetime_action="bad")

    epoch = ctx.map("x + 1", columns=["created_at"], datetime_action="extract_epoch")
    assert "EXTRACT(EPOCH FROM" in epoch
    skipped_ts = ctx.map("x * 2", columns=["x", "created_at"])
    assert '"mapped_created_at"' not in skipped_ts
    with pytest.raises(OperationError, match="Datetime column"):
        ctx.map("x * 2", columns=["created_at"], datetime_action="error")


def test_composition_dialects_and_metadata_only():
    ch = FakeContextManager(dialect="clickhouse")
    poly = ch.poly("x", degree=2)
    assert "pow(`_src`.`x`, 2)" in poly
    mapped = ch.map(
        "x + 1", columns=["created_at"], datetime_action="extract_epoch"
    )
    assert "toUnixTimestamp(" in mapped
    casted = ch.map(
        "UPPER(x)", columns=["created_at"], datetime_action="cast_string"
    )
    assert "toString(" in casted

    ctx = FakeContextManager()
    ctx.poly("x")
    ctx.interact("x", "y")
    ctx.map("x * 2", columns=["x"])
    assert all(call[0] == "get_column_types" for call in ctx._adapter.calls)
    assert len(ctx._adapter.calls) == 3
