"""Sorting operations compile to ordered standalone SELECT queries."""

import pytest

from memframe.exceptions import OperationError
from tests.unit.sqlbuilder_helpers import FakeContextManager


def test_sort_values_basic_and_stable_tie_breaker():
    ctx = FakeContextManager()
    sql = ctx.sort_values("x", ascending=False)
    assert sql == (
        'SELECT "id", "grp", "x", "y", "created_at" FROM '
        '(SELECT "_mf_idx", "id", "grp", "x", "y", "created_at" '
        'FROM "main"."sales") AS "_src" '
        'ORDER BY "_src"."x" DESC NULLS LAST, "_src"."_mf_idx" ASC'
    )


def test_sort_values_multiple_columns_directions_and_nulls():
    ctx = FakeContextManager()
    sql = ctx.sort_values(
        ["grp", "x"],
        ascending=[True, False],
        na_position="first",
        columns=["id"],
    )
    assert sql.split(" FROM ", 1)[0] == 'SELECT "id", "grp", "x"'
    assert (
        'ORDER BY "_src"."grp" ASC NULLS FIRST, '
        '"_src"."x" DESC NULLS FIRST, "_src"."_mf_idx" ASC'
        in sql
    )


def test_sort_values_clickhouse_null_ordering_and_quotes():
    ch = FakeContextManager(dialect="clickhouse")
    sql = ch.sort_values("x", ascending=True, na_position="last")
    assert sql.startswith("SELECT `id`, `grp`, `x`")
    assert "ORDER BY `_src`.`x` ASC, `_src`.`_mf_idx` ASC" in sql

    non_default = ch.sort_values("x", ascending=True, na_position="first")
    assert "ORDER BY (`_src`.`x` IS NULL) DESC, `_src`.`x` ASC" in non_default
    desc_non_default = ch.sort_values("x", ascending=False, na_position="last")
    assert "ORDER BY (`_src`.`x` IS NULL) ASC, `_src`.`x` DESC" in desc_non_default


def test_sort_values_output_columns_and_case_resolution():
    ctx = FakeContextManager()
    sql = ctx.sort_values("X", columns=["ID"])
    assert sql.startswith('SELECT "id", "x" FROM (')
    assert 'ORDER BY "_src"."x" ASC NULLS LAST' in sql


def test_sort_values_validation_and_unsupported_options():
    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="at least one column"):
        ctx.sort_values([])
    with pytest.raises(OperationError, match="Length"):
        ctx.sort_values(["x", "y"], ascending=[True])
    with pytest.raises(OperationError, match="booleans"):
        ctx.sort_values("x", ascending=[1])
    with pytest.raises(OperationError, match="na_position"):
        ctx.sort_values("x", na_position="middle")
    with pytest.raises(OperationError, match="reserved"):
        ctx.sort_values("_mf_idx")
    with pytest.raises(OperationError, match="not found"):
        ctx.sort_values("missing")
    with pytest.raises(OperationError, match="chunk_size"):
        ctx.sort_values("x", chunk_size=2)
    with pytest.raises(OperationError, match="return_ctx"):
        ctx.sort_values("x", return_ctx=True)


def test_sort_values_only_uses_metadata():
    ctx = FakeContextManager()
    ctx.sort_values("x")
    assert ctx._adapter.calls == [("get_column_types", "sales", "main")]
    assert len(ctx._context_calls) == 1
