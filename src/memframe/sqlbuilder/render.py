"""Dialect-safe rendering helpers for standalone compiled SQL."""

from __future__ import annotations

import math
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any, Iterable

from memframe.core.analytix.sql.base import assert_single_statement
from memframe.exceptions import ConfigurationError

_DIALECTS = ("duckdb", "postgres", "clickhouse")


def normalize_dialect(dialect: Any) -> str:
    """Resolve a dialect name, backend, or adapter to a canonical name."""
    if dialect is None:
        raise ConfigurationError("SQL dialect is required")
    if isinstance(dialect, str):
        raw = dialect
    elif isinstance(dialect, type):
        raw = dialect.__name__
    else:
        raw = getattr(dialect, "backend", None)
        if raw is None:
            raw = type(dialect).__name__
    text = str(raw).strip().lower()
    if "duckdb" in text or text == "local":
        return "duckdb"
    if "postgres" in text or text == "pg":
        return "postgres"
    if "clickhouse" in text or text == "ch":
        return "clickhouse"
    raise ConfigurationError(f"Unsupported SQL dialect: {dialect!r}")


def quote_identifier(name: Any, dialect: Any) -> str:
    """Quote one identifier for ``dialect``, escaping embedded delimiters."""
    resolved = normalize_dialect(dialect)
    if name is None:
        raise ConfigurationError("Identifier cannot be None")
    text = str(name)
    if not text:
        raise ConfigurationError("Identifier cannot be empty")
    if "\x00" in text:
        raise ConfigurationError("Identifier contains a NUL byte")
    delimiter = "`" if resolved == "clickhouse" else '"'
    return delimiter + text.replace(delimiter, delimiter * 2) + delimiter


def qualified_table(table: str, schema: str | None, dialect: Any) -> str:
    """Return a quoted table reference, optionally schema-qualified."""
    resolved = normalize_dialect(dialect)
    quoted_table = quote_identifier(table, resolved)
    if schema:
        return f"{quote_identifier(schema, resolved)}.{quoted_table}"
    return quoted_table


def _quote_string(value: str) -> str:
    if "\x00" in value:
        raise ConfigurationError("SQL string literal contains a NUL byte")
    return "'" + value.replace("'", "''") + "'"


def _render_standard_literal(value: Any, dialect: str) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return (
                "CAST('nan' AS DOUBLE)"
                if dialect == "duckdb"
                else "'NaN'::double precision"
            )
        if math.isinf(value):
            text = "inf" if value > 0 else "-inf"
            if dialect == "duckdb":
                return f"CAST('{text}' AS DOUBLE)"
            return f"'{'Infinity' if value > 0 else '-Infinity'}'::double precision"
        return repr(value)
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ConfigurationError(
                f"Non-finite Decimal cannot be rendered as a SQL literal: {value!r}"
            )
        return str(value)
    if isinstance(value, str):
        return _quote_string(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        payload = bytes(value).hex()
        if dialect == "duckdb":
            return f"from_hex('{payload}')"
        return f"decode('{payload}', 'hex')"
    if isinstance(value, datetime):
        text = value.isoformat(sep=" ")
        if value.tzinfo is not None:
            return f"TIMESTAMPTZ '{text}'"
        return f"TIMESTAMP '{text}'"
    if isinstance(value, date):
        return f"DATE '{value.isoformat()}'"
    if isinstance(value, time):
        return f"TIME '{value.isoformat()}'"
    if isinstance(value, (list, tuple)):
        items = ", ".join(
            _render_standard_literal(item, dialect) for item in value
        )
        if dialect == "postgres":
            return f"ARRAY[{items}]"
        return f"[{items}]"
    raise ConfigurationError(
        f"Unsupported SQL literal type: {type(value).__name__}"
    )


def render_literal(value: Any, dialect: Any) -> str:
    """Render a Python value as a standalone literal for ``dialect``."""
    resolved = normalize_dialect(dialect)
    if resolved == "clickhouse":
        if isinstance(value, (bytes, bytearray, memoryview)):
            return f"unhex('{bytes(value).hex()}')"
        from memframe.db_manager.adapters.clickhouse import (
            _to_clickhouse_literal,
        )

        return _to_clickhouse_literal(value)
    return _render_standard_literal(value, resolved)


def render_value_list(values: Iterable[Any], dialect: Any) -> str:
    """Render an iterable as a parenthesized SQL value list."""
    resolved = normalize_dialect(dialect)
    items = [render_literal(value, resolved) for value in values]
    return "(" + ", ".join(items) + ")"


def finalize_sql(sql: str) -> str:
    """Validate a single standalone statement and strip trailing semicolons."""
    if not isinstance(sql, str) or not sql.strip():
        raise ConfigurationError("Compiled SQL must be a non-empty string")
    text = sql.strip()
    error = assert_single_statement(text)
    if error:
        raise ConfigurationError(error)
    while text.endswith(";"):
        text = text[:-1].rstrip()
    if not text:
        raise ConfigurationError("Compiled SQL must be a non-empty string")
    return text
