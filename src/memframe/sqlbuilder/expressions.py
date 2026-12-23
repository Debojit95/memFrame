"""Shared expression helpers for SQL compiler modules."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any, List, Mapping, Optional

from memframe.exceptions import OperationError
from memframe.sqlbuilder.render import (
    normalize_dialect,
    quote_identifier,
    render_literal,
)
from memframe.utils.helper import SQLIdentifierSanitizer


def sanitize_identifier(name: Any, *, allow_qualified: bool = False) -> str:
    """Normalize a SQL identifier using memFrame's standard sanitizer."""
    return SQLIdentifierSanitizer.sanitize(
        name, allow_qualified=allow_qualified
    )


def is_numeric_literal(value: Any) -> bool:
    """Return whether ``value`` is a numeric scalar (including numeric text)."""
    if isinstance(value, (bool, int, float, Decimal)):
        return True
    if isinstance(value, str):
        try:
            float(value)
        except ValueError:
            return False
        return True
    return False


def operand_kind(value: Any) -> str:
    """Classify an arithmetic operand as ``column`` or ``scalar``."""
    if isinstance(value, str):
        try:
            float(value)
        except ValueError:
            return "column"
        return "scalar"
    if isinstance(value, (bool, int, float, Decimal)):
        return "scalar"
    raise OperationError(f"Unsupported operand type: {type(value).__name__}")


def involved_columns(*values: Any) -> List[str]:
    """Return operand column names, excluding numeric literal strings."""
    columns: List[str] = []
    for value in values:
        if operand_kind(value) == "column":
            columns.append(str(value))
    return columns


def is_textual_dtype(dtype: Optional[str]) -> bool:
    """Return whether a SQL type string denotes a textual column."""
    if not dtype:
        return False
    normalized = str(dtype).lower()
    return any(
        token in normalized
        for token in ("char", "varchar", "string", "text")
    )


def numeric_text_cast(quoted_column: str, dialect: Any) -> str:
    """Cast a possibly-textual SQL expression to double using dialect rules."""
    resolved = normalize_dialect(dialect)
    if resolved == "duckdb":
        return f"TRY_CAST({quoted_column} AS DOUBLE)"
    if resolved == "clickhouse":
        return f"toFloat64OrNull(TRIM({quoted_column}))"
    return (
        "CAST(CASE WHEN TRIM(("
        + quoted_column
        + ")::TEXT) ~ "
        "'^[+-]?([0-9]+(\\.[0-9]*)?|\\.[0-9]+)([eE][+-]?[0-9]+)?$' "
        "THEN TRIM(("
        + quoted_column
        + ")::TEXT) END AS DOUBLE PRECISION)"
    )


def column_expression(
    name: str,
    dialect: Any,
    *,
    alias: Optional[str] = None,
    column_types: Optional[Mapping[str, str]] = None,
    numeric_cast: bool = False,
) -> str:
    """Render a quoted column reference, optionally aliased and cast."""
    resolved = normalize_dialect(dialect)
    safe = sanitize_identifier(name, allow_qualified=False)
    quoted = quote_identifier(safe, resolved)
    if alias is not None:
        quoted = (
            f"{quote_identifier(alias, resolved)}.{quoted}"
        )
    if numeric_cast and is_textual_dtype((column_types or {}).get(safe)):
        return numeric_text_cast(quoted, resolved)
    return quoted


def _scalar_expression(value: Any, dialect: str) -> str:
    if isinstance(value, str):
        text = value.strip()
        try:
            decimal_value = Decimal(text)
        except InvalidOperation:
            decimal_value = None
        if decimal_value is not None and decimal_value.is_finite():
            return str(decimal_value)
        return render_literal(float(text), dialect)
    return render_literal(value, dialect)


def operand_expression(
    value: Any,
    dialect: Any,
    *,
    alias: Optional[str] = None,
    column_types: Optional[Mapping[str, str]] = None,
    numeric_cast: bool = False,
    parenthesize_scalar: bool = True,
) -> str:
    """Render a column or scalar operand as a SQL expression."""
    resolved = normalize_dialect(dialect)
    if operand_kind(value) == "column":
        return column_expression(
            value,
            resolved,
            alias=alias,
            column_types=column_types,
            numeric_cast=numeric_cast,
        )
    literal = _scalar_expression(value, resolved)
    return f"({literal})" if parenthesize_scalar else literal


def numeric_operand_expression(
    value: Any,
    dialect: Any,
    *,
    alias: Optional[str] = None,
    column_types: Optional[Mapping[str, str]] = None,
) -> str:
    """Render an arithmetic operand, casting textual columns to double."""
    return operand_expression(
        value,
        dialect,
        alias=alias,
        column_types=column_types,
        numeric_cast=True,
    )


def binary_expression(
    left: Any,
    right: Any,
    operator: str,
    *,
    dialect: Any,
    alias: Optional[str] = None,
    column_types: Optional[Mapping[str, str]] = None,
    divisor_nullif: bool = False,
) -> str:
    """Build a binary SQL expression and reject scalar-scalar operands."""
    if not isinstance(operator, str) or not operator.strip():
        raise ValueError("operator must be a non-empty SQL operator")
    if operand_kind(left) == "scalar" and operand_kind(right) == "scalar":
        raise OperationError(
            "scalar-scalar arithmetic is not supported; provide at least one column"
        )
    left_sql = numeric_operand_expression(
        left, dialect, alias=alias, column_types=column_types
    )
    right_sql = numeric_operand_expression(
        right, dialect, alias=alias, column_types=column_types
    )
    if divisor_nullif:
        right_sql = f"NULLIF({right_sql}, 0)"
    return f"{left_sql} {operator.strip()} {right_sql}"


def _clean_name_part(value: Any) -> str:
    if operand_kind(value) == "column":
        text = str(value).strip().strip('"').strip("`")
        text = text.replace('"', "").replace("`", "").replace(" ", "_")
        return sanitize_identifier(text, allow_qualified=False)
    if isinstance(value, str):
        text = value.strip()
    else:
        text = str(value)
    candidate = f"_{text}".replace(".", "_")
    return sanitize_identifier(candidate, allow_qualified=False)


def generated_column_name(
    col1: Any, operation: str = "", col2: Any = None
) -> str:
    """Build memFrame's readable generated-column name for an operation."""
    parts = [_clean_name_part(col1)]
    if operation:
        parts.append(str(operation))
    if col2 is not None:
        parts.append(_clean_name_part(col2))
    return sanitize_identifier("_".join(parts), allow_qualified=False)
