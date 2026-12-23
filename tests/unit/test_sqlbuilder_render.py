"""Dialect-safe literal, identifier, and statement rendering."""

from datetime import date, datetime, time, timezone
from decimal import Decimal

import pytest

from memframe.db_manager.adapters.clickhouse import ClickHouseAdapter
from memframe.db_manager.adapters.duckdb import DuckDBAdapter
from memframe.db_manager.adapters.postgresql import PostgresAdapter
from memframe.exceptions import ConfigurationError
from memframe.sqlbuilder.render import (
    finalize_sql,
    normalize_dialect,
    qualified_table,
    quote_identifier,
    render_literal,
    render_value_list,
)


class _BackendStub:
    def __init__(self, backend):
        self.backend = backend


def test_normalize_dialect_accepts_names_backends_and_adapters():
    assert normalize_dialect("duckdb") == "duckdb"
    assert normalize_dialect("local") == "duckdb"
    assert normalize_dialect("PostgreSQL") == "postgres"
    assert normalize_dialect("pg") == "postgres"
    assert normalize_dialect("clickhouse") == "clickhouse"
    assert normalize_dialect(_BackendStub("postgres")) == "postgres"
    assert normalize_dialect(DuckDBAdapter) == "duckdb"
    assert normalize_dialect(PostgresAdapter) == "postgres"
    assert normalize_dialect(ClickHouseAdapter) == "clickhouse"


def test_normalize_dialect_rejects_unknown():
    with pytest.raises(ConfigurationError, match="Unsupported SQL dialect"):
        normalize_dialect("oracle")
    with pytest.raises(ConfigurationError, match="dialect is required"):
        normalize_dialect(None)


def test_quote_identifier_escapes_dialect_delimiter():
    assert quote_identifier('a"b', "duckdb") == '"a""b"'
    assert quote_identifier('a"b', "postgres") == '"a""b"'
    assert quote_identifier("a`b", "clickhouse") == "`a``b`"


def test_quote_identifier_rejects_empty_and_nul():
    with pytest.raises(ConfigurationError, match="empty"):
        quote_identifier("", "duckdb")
    with pytest.raises(ConfigurationError, match="None"):
        quote_identifier(None, "duckdb")
    with pytest.raises(ConfigurationError, match="NUL"):
        quote_identifier("bad\x00name", "duckdb")


def test_qualified_table_quotes_schema_and_table():
    assert qualified_table("sales", "main", "duckdb") == '"main"."sales"'
    assert qualified_table("sales", "public", "postgres") == '"public"."sales"'
    assert qualified_table("sales", "default", "clickhouse") == "`default`.`sales`"
    assert qualified_table("sales", None, "duckdb") == '"sales"'
    assert qualified_table("sales", "", "duckdb") == '"sales"'


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "NULL"),
        (True, "TRUE"),
        (False, "FALSE"),
        (12, "12"),
        (1.25, "1.25"),
        (Decimal("3.50"), "3.50"),
        ("o'brien", "'o''brien'"),
        (date(2024, 1, 2), "DATE '2024-01-02'"),
        (time(3, 4, 5), "TIME '03:04:05'"),
        (datetime(2024, 1, 2, 3, 4, 5), "TIMESTAMP '2024-01-02 03:04:05'"),
    ],
)
def test_standard_literals_for_duckdb_and_postgres(value, expected):
    assert render_literal(value, "duckdb") == expected
    assert render_literal(value, "postgres") == expected


def test_timezone_aware_datetime_uses_timestamptz():
    value = datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    assert render_literal(value, "duckdb") == (
        "TIMESTAMPTZ '2024-01-02 03:04:05+00:00'"
    )
    assert render_literal(value, "postgres") == (
        "TIMESTAMPTZ '2024-01-02 03:04:05+00:00'"
    )


def test_non_finite_float_literals_are_dialect_safe():
    assert render_literal(float("nan"), "duckdb") == "CAST('nan' AS DOUBLE)"
    assert render_literal(float("inf"), "duckdb") == "CAST('inf' AS DOUBLE)"
    assert render_literal(float("-inf"), "duckdb") == "CAST('-inf' AS DOUBLE)"
    assert render_literal(float("nan"), "postgres") == "'NaN'::double precision"
    assert render_literal(float("inf"), "postgres") == (
        "'Infinity'::double precision"
    )
    assert render_literal(float("-inf"), "postgres") == (
        "'-Infinity'::double precision"
    )
    assert render_literal(float("nan"), "clickhouse") == "CAST('nan' AS Float64)"


def test_non_finite_decimal_is_rejected():
    with pytest.raises(ConfigurationError, match="Non-finite Decimal"):
        render_literal(Decimal("NaN"), "duckdb")
    with pytest.raises(ConfigurationError, match="Non-finite Decimal"):
        render_literal(Decimal("Infinity"), "postgres")


def test_bytes_and_array_literals_are_dialect_specific():
    assert render_literal(b"\xab\xcd", "duckdb") == "from_hex('abcd')"
    assert render_literal(b"\xab\xcd", "postgres") == "decode('abcd', 'hex')"
    assert render_literal(b"\xab\xcd", "clickhouse") == "unhex('abcd')"

    assert render_literal([1, 2], "duckdb") == "[1, 2]"
    assert render_literal([1, 2], "postgres") == "ARRAY[1, 2]"
    assert render_literal([1, 2], "clickhouse") == "[1, 2]"


def test_strings_with_nul_are_rejected():
    with pytest.raises(ConfigurationError, match="NUL"):
        render_literal("bad\x00", "duckdb")


def test_unsupported_literal_type_raises():
    with pytest.raises(ConfigurationError, match="Unsupported SQL literal"):
        render_literal(object(), "duckdb")


def test_render_value_list():
    assert render_value_list(["a", "b"], "duckdb") == "('a', 'b')"
    assert render_value_list([1, 2], "postgres") == "(1, 2)"
    assert render_value_list(["x"], "clickhouse") == "('x')"


def test_finalize_sql_trims_and_strips_trailing_semicolons():
    assert finalize_sql("  SELECT 1;  ") == "SELECT 1"
    assert finalize_sql("SELECT ';'") == "SELECT ';'"


def test_finalize_sql_rejects_empty_and_multiple_statements():
    with pytest.raises(ConfigurationError, match="non-empty"):
        finalize_sql("   ")
    with pytest.raises(ConfigurationError, match="Only one SQL statement"):
        finalize_sql("SELECT 1; SELECT 2")
