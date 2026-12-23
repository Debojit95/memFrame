"""Relation, selection, and CTE query primitives."""

import pytest

from memframe.exceptions import OperationError
from memframe.sqlbuilder.query import (
    CTEBuilder,
    Relation,
    filter_relation,
    from_sql,
    from_table,
    limit_relation,
    order_relation,
    render_relation,
    select_columns,
    select_expressions,
)


def test_relation_normalizes_columns_and_dialect():
    relation = Relation(
        "  SELECT 1;  ",
        ["a"],
        "PostgreSQL",
    )
    assert relation.sql == "SELECT 1"
    assert relation.columns == ("a",)
    assert relation.dialect == "postgres"


def test_from_table_selects_explicit_columns_and_hides_nothing_yet():
    relation = from_table(
        '"public"."sales"',
        ["_mf_idx", "id", "score"],
        "postgres",
    )
    assert relation.sql == (
        'SELECT "_mf_idx", "id", "score" FROM "public"."sales"'
    )
    assert relation.columns == ("_mf_idx", "id", "score")
    assert relation.visible_columns == ("id", "score")


def test_from_table_without_columns_uses_star():
    relation = from_table("`default`.`sales`", dialect="clickhouse")
    assert relation.sql == "SELECT * FROM `default`.`sales`"
    assert relation.columns == ()


def test_from_sql_wraps_existing_query():
    relation = from_sql("SELECT * FROM t;", columns=("id",), dialect="duckdb")
    assert relation.sql == "SELECT * FROM t"
    assert relation.columns == ("id",)


def test_subquery_and_qualified_column():
    relation = from_table('"main"."sales"', ["id"], "duckdb")
    assert relation.subquery("_src") == (
        '(SELECT "id" FROM "main"."sales") AS "_src"'
    )
    assert relation.subquery("a`b") == (
        '(SELECT "id" FROM "main"."sales") AS "a`b"'
    )
    assert relation.qualified_column("id", "_src") == '"_src"."id"'
    assert relation.qualified_column("id") == '"id"'


def test_select_columns_builds_filter_order_limit_offset_distinct():
    relation = from_table('"main"."sales"', ["id", "score", "grp"], "duckdb")
    selected = select_columns(
        relation,
        ["score", "id"],
        where="score > 10",
        order_by=["score DESC", "id ASC"],
        limit=5,
        offset=2,
        distinct=True,
        alias="q",
    )
    assert selected.columns == ("score", "id")
    assert selected.sql == (
        'SELECT DISTINCT "score", "id" '
        'FROM (SELECT "id", "score", "grp" FROM "main"."sales") AS "q" '
        'WHERE score > 10 ORDER BY score DESC, id ASC LIMIT 5 OFFSET 2'
    )


def test_select_columns_rejects_missing_and_empty_columns():
    relation = from_table('"main"."sales"', ["id", "score"], "duckdb")
    with pytest.raises(OperationError, match="No columns"):
        select_columns(relation, [])
    with pytest.raises(OperationError, match="not present"):
        select_columns(relation, ["missing"])


def test_select_expressions_projects_aliases():
    relation = from_table('"main"."sales"', ["id", "score"], "duckdb")
    selected = select_expressions(
        relation,
        ['"_src"."id"', '("score" * 2) AS "score_double"'],
        columns=["id", "score_double"],
    )
    assert selected.columns == ("id", "score_double")
    assert selected.sql == (
        'SELECT "_src"."id", ("score" * 2) AS "score_double" '
        'FROM (SELECT "id", "score" FROM "main"."sales") AS "_src"'
    )


def test_select_expressions_validates_items():
    relation = from_table('"main"."sales"', ["id"], "duckdb")
    with pytest.raises(ValueError, match="non-empty"):
        select_expressions(relation, [])


def test_filter_order_and_limit_preserve_columns():
    relation = from_table('"main"."sales"', ["id", "score"], "duckdb")
    filtered = filter_relation(relation, "score >= 30")
    ordered = order_relation(filtered, "score DESC", limit=2)
    limited = limit_relation(ordered, 1, offset=1)

    assert filtered.columns == ("id", "score")
    assert filtered.sql == (
        'SELECT * FROM (SELECT "id", "score" FROM "main"."sales") '
        'AS "_src" WHERE score >= 30'
    )
    assert ordered.sql == (
        'SELECT * FROM (SELECT * FROM (SELECT "id", "score" '
        'FROM "main"."sales") AS "_src" WHERE score >= 30) AS "_src" '
        "ORDER BY score DESC LIMIT 2"
    )
    assert limited.sql.endswith("LIMIT 1 OFFSET 1")


def test_limit_and_where_validation():
    relation = from_table("t", ["id"], "duckdb")
    with pytest.raises(ValueError, match="non-negative"):
        limit_relation(relation, -1)
    with pytest.raises(ValueError, match="non-negative"):
        limit_relation(relation, True)
    with pytest.raises(ValueError, match="requires limit"):
        select_columns(relation, ["id"], offset=1)
    with pytest.raises(ValueError, match="non-empty"):
        filter_relation(relation, "  ")
    with pytest.raises(ValueError, match="non-empty"):
        order_relation(relation, [])


def test_cte_builder_collects_unique_names_and_renders_with():
    builder = CTEBuilder("duckdb")
    base = from_table('"main"."sales"', ["id", "score"], "duckdb")
    first = builder.add(filter_relation(base, "score > 0"))
    second = builder.add(filter_relation(first, "score > 10"), name="clean")
    final = select_columns(second, ["id"], limit=2)

    assert first.columns == ("id", "score")
    assert second.columns == ("id", "score")
    assert builder.entries[0][0] == "_mf_step_0"
    assert builder.entries[1][0] == "clean"
    assert builder.render(final) == (
        'WITH "_mf_step_0" AS ('
        'SELECT * FROM (SELECT "id", "score" FROM "main"."sales") '
        'AS "_src" WHERE score > 0'
        '), "clean" AS ('
        'SELECT * FROM (SELECT * FROM "_mf_step_0") AS "_src" '
        'WHERE score > 10'
        ') SELECT "id" FROM (SELECT * FROM "clean") AS "_src" LIMIT 2'
    )


def test_cte_builder_without_entries_returns_final_sql():
    builder = CTEBuilder("postgres")
    assert builder.render('SELECT 1;') == "SELECT 1"


def test_cte_builder_rejects_duplicate_and_dialect_mismatch():
    builder = CTEBuilder("duckdb")
    builder.add("SELECT 1", name="step")
    with pytest.raises(ValueError, match="Duplicate"):
        builder.add("SELECT 2", name="step")
    with pytest.raises(ValueError, match="mismatch"):
        builder.render(from_sql("SELECT 1", dialect="postgres"))


def test_render_relation_strips_hidden_columns():
    relation = from_table(
        '"main"."sales"', ["_mf_idx", "id", "score"], "duckdb"
    )
    sql = render_relation(relation)
    assert sql.startswith('SELECT "id", "score" FROM (')
    assert '"id", "score" FROM (SELECT "_mf_idx", "id", "score"' in sql
    assert render_relation(relation, include_hidden=True) == relation.sql


def test_render_relation_leaves_visible_only_relation_unchanged():
    relation = from_table('"main"."sales"', ["id", "score"], "duckdb")
    assert render_relation(relation) == relation.sql


def test_render_relation_errors_when_only_hidden_columns():
    relation = from_table('"main"."sales"', ["_mf_idx"], "duckdb")
    with pytest.raises(OperationError, match="no visible columns"):
        render_relation(relation)
