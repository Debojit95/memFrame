"""Compile filter predicates to standalone, dialect-safe SELECT SQL."""

import pytest

from memframe.core.analytix.filter.filter_I import F
from memframe.exceptions import OperationError
from memframe.utils.str_filter_parser import ParseError
from tests.unit.sqlbuilder_helpers import FakeContextManager


def test_filter_string_compiles_standalone_sql():
    ctx = FakeContextManager()

    sql = ctx.filter("x >= 30")

    assert sql == (
        'SELECT "id", "grp", "x", "y", "created_at" '
        'FROM (SELECT "_mf_idx", "id", "grp", "x", "y", "created_at" '
        'FROM "main"."sales") AS "_src" '
        'WHERE ("x" >= 30.0) ORDER BY "_src"."_mf_idx" ASC'
    )
    assert sql.split(" FROM ", 1)[0].find("_mf_idx") == -1


def test_filter_columns_projection_and_order():
    ctx = FakeContextManager()
    sql = ctx.filter("x >= 30", columns=["x", "id", "x"])
    assert sql.startswith('SELECT "x", "id" FROM (')
    assert sql.endswith('WHERE ("x" >= 30.0) ORDER BY "_src"."_mf_idx" ASC')
    assert '"_mf_idx"' not in sql.split(" FROM ", 1)[0]


def test_filter_resolves_columns_case_insensitively():
    ctx = FakeContextManager()
    sql = ctx.filter(F.cat.eq("GRP", "a"), columns=["ID", "GRP"])
    assert sql.startswith('SELECT "id", "grp" FROM (')
    assert 'WHERE ("grp" = \'a\')' in sql


def test_filter_predicate_literals_are_inlined_and_escaped():
    ctx = FakeContextManager()
    sql = ctx.filter(
        F.cat.eq("grp", "O'Brien") & F.num.gt("x", 10),
        columns=["id"],
    )
    assert "WHERE ((\"grp\" = 'O''Brien') AND (\"x\" > 10))" in sql


def test_filter_in_clause_renders_all_literals():
    ctx = FakeContextManager()
    sql = ctx.filter(F.cat.in_("grp", ["a", "b"]), columns=["id"])
    assert 'WHERE ("grp" IN (\'a\', \'b\'))' in sql


def test_filter_datetime_predicate_uses_dialect_casts_and_literals():
    duck = FakeContextManager(dialect="duckdb")
    duck_sql = duck.filter(F.time.after("created_at", "2024-01-01"))
    assert 'CAST("created_at" AS TIMESTAMPTZ)' in duck_sql
    assert "TIMESTAMP '2024-01-01 00:00:00'" in duck_sql

    pg = FakeContextManager(dialect="postgres")
    pg_sql = pg.filter(F.time.after("created_at", "2024-01-01"))
    assert "CAST(" not in pg_sql
    assert "TIMESTAMP '2024-01-01 00:00:00'" in pg_sql


def test_filter_clickhouse_dialect_and_patterns():
    ctx = FakeContextManager(dialect="clickhouse")
    sql = ctx.filter(F.cat.contains("grp", "A%", case_sensitive=False))
    assert sql.startswith("SELECT `id`, `grp`, `x`, `y`, `created_at` FROM (")
    assert "`main`.`sales`" in sql
    assert "(lower(`grp`) LIKE lower('%A%%'))" in sql
    assert sql.endswith("ORDER BY `_src`.`_mf_idx` ASC")


def test_filter_postgres_ilike():
    ctx = FakeContextManager(dialect="postgres")
    sql = ctx.filter(F.cat.ilike("grp", "a%"))
    assert 'WHERE ("grp" ILIKE \'a%\')' in sql


def test_filter_rejects_mutating_and_streaming_options():
    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="create_flag"):
        ctx.filter("x > 0", create_flag=True)
    with pytest.raises(OperationError, match="chunk_size"):
        ctx.filter("x > 0", chunk_size=10)


def test_filter_validates_columns_and_predicates():
    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="not found"):
        ctx.filter("x > 0", columns=["missing"])
    with pytest.raises(OperationError, match="reserved"):
        ctx.filter("x > 0", columns=["_mf_idx"])
    with pytest.raises(OperationError, match="predicate"):
        ctx.filter(123)
    with pytest.raises(ParseError):
        ctx.filter("x ??? y")


def test_filter_only_uses_metadata_and_never_executes():
    ctx = FakeContextManager()
    ctx.filter("x > 0")
    assert ctx._adapter.calls == [("get_column_types", "sales", "main")]
    assert len(ctx._context_calls) == 1
