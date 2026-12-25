"""Comparison operations compile to read-only projections."""

import pytest

from memframe.exceptions import OperationError
from memframe.utils.str_compare_parser import CompareParseError
from tests.unit.sqlbuilder_helpers import FakeContextManager


def test_compare_expression_and_three_arg_forms():
    ctx = FakeContextManager()
    sql = ctx.compare("x >= y")
    assert sql.startswith(
        'SELECT "id", "grp", "x", "y", "created_at", "cmp_x_ge_y" FROM ('
    )
    assert '("_src"."x" >= "_src"."y") AS "cmp_x_ge_y"' in sql
    assert "_mf_idx" not in sql.split(" FROM ", 1)[0]

    three = ctx.compare("x", "y", "==")
    assert '("_src"."x" = "_src"."y") AS "cmp_x_eq_y"' in three


def test_compare_resolves_case_insensitive_names():
    ctx = FakeContextManager()
    sql = ctx.compare("X", "Y", ">")
    assert 'AS "cmp_x_gt_y"' in sql
    assert '"_src"."x"' in sql
    assert '"_src"."y"' in sql


def test_compare_datetime_casts_per_dialect():
    columns = {"_mf_idx": "BIGINT", "d1": "TIMESTAMP", "d2": "TIMESTAMP"}
    duck = FakeContextManager(column_types=columns)
    sql = duck.compare("d1", "d2", "<")
    assert 'CAST("_src"."d1" AS TIMESTAMPTZ)' in sql
    assert 'CAST("_src"."d2" AS TIMESTAMPTZ)' in sql
    assert 'AS "cmp_d1_lt_d2"' in sql

    ch = FakeContextManager(column_types=columns, dialect="clickhouse")
    ch_sql = ch.compare("d1", "d2", "<")
    assert "CAST(`_src`.`d1` AS Nullable(DateTime64(6)))" in ch_sql
    assert "`_src`.`d2`" in ch_sql


def test_compare_validation_errors():
    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="Datatype mismatch"):
        ctx.compare("x", "grp", ">")
    with pytest.raises(OperationError, match="Invalid operator"):
        ctx.compare("x", "y", "!?")
    with pytest.raises(OperationError, match="expects either"):
        ctx.compare()
    with pytest.raises(OperationError, match="not found"):
        ctx.compare("x", "missing", ">")
    with pytest.raises(OperationError, match="reserved"):
        ctx.compare("_mf_idx", "x", ">")
    with pytest.raises(CompareParseError):
        ctx.compare("x >> y")


def test_compare_uses_metadata_only():
    ctx = FakeContextManager()
    ctx.compare("x", "y", ">")
    assert ctx._adapter.calls == [("get_column_types", "sales", "main")]
