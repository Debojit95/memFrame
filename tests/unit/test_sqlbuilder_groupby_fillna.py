"""Grouped fill-na operations compile to row-aligned SQL projections."""

import pytest

from memframe.exceptions import OperationError
from tests.unit.sqlbuilder_helpers import FakeContextManager


def test_groupby_fillna_mean_and_constant_sql():
    ctx = FakeContextManager()
    sql = ctx.groupby("grp").fillna("x", method="mean")
    assert 'COALESCE("_src"."x", AVG("_src"."x") OVER (PARTITION BY "_src"."grp"))' in sql
    assert '"cleaned_x_mean_filled"' in sql
    assert sql.startswith('SELECT "id", "grp", "x"')

    const = ctx.groupby("grp").fillna("x", value=0, method="constant")
    assert 'COALESCE("_src"."x", 0)' in const
    assert '"cleaned_x_constant_filled_0"' in const


def test_groupby_fillna_min_max_std_and_time():
    ctx = FakeContextManager()
    assert 'MIN("_src"."x") OVER (PARTITION BY "_src"."grp")' in (
        ctx.groupby("grp").fillna("x", method="min")
    )
    assert 'STDDEV_POP("_src"."x") OVER' in (
        ctx.groupby("grp").fillna("x", method="std")
    )
    now = ctx.groupby("grp").fillna("created_at", method="now")
    assert "CURRENT_TIMESTAMP" in now
    assert '"cleaned_created_at_now_filled"' in now


def test_groupby_fillna_ffill_bfill_sql():
    ctx = FakeContextManager()
    ffill = ctx.groupby("grp").fillna("x", method="ffill")
    assert 'LAST_VALUE("_src"."x" IGNORE NULLS) OVER' in ffill
    assert ffill.endswith('"cleaned_x_ffill_filled" FROM (SELECT "_mf_idx", "id", "grp", "x", "y", "created_at" FROM "main"."sales") AS "_src") AS "_src"')
    bfill = ctx.groupby("grp").fillna("x", method="bfill")
    assert 'FIRST_VALUE("_src"."x" IGNORE NULLS) OVER' in bfill
    assert "CURRENT ROW AND UNBOUNDED FOLLOWING" in bfill


def test_groupby_fillna_clickhouse_dialects_and_validation():
    ch = FakeContextManager(dialect="clickhouse")
    assert "avg(`_src`.`x`) OVER" in ch.groupby("grp").fillna("x", method="mean")
    assert "stddevPop(`_src`.`x`) OVER" in ch.groupby("grp").fillna("x", method="std")

    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="Value must be provided"):
        ctx.groupby("grp").fillna("x", method="constant")
    with pytest.raises(OperationError, match="Unsupported mode"):
        ctx.groupby("grp").fillna("x", method="nope")
    with pytest.raises(OperationError, match="not found"):
        ctx.groupby("grp").fillna("missing", method="mean")
    with pytest.raises(OperationError, match="reserved"):
        ctx.groupby("_mf_idx").fillna("x", method="mean")


def test_groupby_fillna_metadata_only():
    ctx = FakeContextManager()
    ctx.groupby("grp").fillna("x", method="mean")
    assert ctx._adapter.calls == [("get_column_types", "sales", "main")]
