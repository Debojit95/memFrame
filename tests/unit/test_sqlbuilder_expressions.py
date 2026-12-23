"""Shared expression helpers: operand classification, casts, generated names."""

from decimal import Decimal

import pytest

from memframe.exceptions import ConfigurationError, OperationError
from memframe.sqlbuilder.expressions import (
    binary_expression,
    column_expression,
    generated_column_name,
    involved_columns,
    is_numeric_literal,
    is_textual_dtype,
    numeric_operand_expression,
    numeric_text_cast,
    operand_expression,
    operand_kind,
    sanitize_identifier,
)


@pytest.mark.parametrize(
    "value",
    [True, False, 1, 2.5, Decimal("1.5"), "3", "2.5", " 4 "],
)
def test_numeric_literals(value):
    assert is_numeric_literal(value) is True
    assert operand_kind(value) == "scalar"


@pytest.mark.parametrize("value", ["x", "my col", "score_1", ""])
def test_column_operands(value):
    assert is_numeric_literal(value) is False
    assert operand_kind(value) == "column"


def test_operand_kind_rejects_unsupported_values():
    with pytest.raises(OperationError, match="Unsupported operand"):
        operand_kind(None)


def test_involved_columns_excludes_scalars_and_numeric_strings():
    assert involved_columns("x", 2, "3.5", "y", True) == ["x", "y"]


def test_is_textual_dtype():
    assert is_textual_dtype("varchar(20)") is True
    assert is_textual_dtype("TEXT") is True
    assert is_textual_dtype("Nullable(String)") is True
    assert is_textual_dtype("DOUBLE PRECISION") is False
    assert is_textual_dtype(None) is False


def test_numeric_text_cast_by_dialect():
    assert numeric_text_cast('"x"', "duckdb") == (
        'TRY_CAST("x" AS DOUBLE)'
    )
    assert numeric_text_cast("`x`", "clickhouse") == (
        "toFloat64OrNull(TRIM(`x`))"
    )
    pg = numeric_text_cast('"x"', "postgres")
    assert pg.startswith('CAST(CASE WHEN TRIM(("x")::TEXT) ~ ')
    assert "AS DOUBLE PRECISION)" in pg


def test_column_expression_quotes_aliases_and_casts():
    assert column_expression("score", "duckdb") == '"score"'
    assert column_expression("a_b", "clickhouse", alias="src") == (
        "`src`.`a_b`"
    )
    assert column_expression(
        "score",
        "postgres",
        alias="_s",
    ) == '"_s"."score"'
    assert column_expression(
        "code",
        "duckdb",
        column_types={"code": "VARCHAR"},
        numeric_cast=True,
    ) == 'TRY_CAST("code" AS DOUBLE)'
    assert column_expression(
        "score",
        "duckdb",
        column_types={"score": "DOUBLE"},
        numeric_cast=True,
    ) == '"score"'


def test_sanitize_identifier_matches_package_rules():
    assert sanitize_identifier("  my col  ") == "my col"
    assert sanitize_identifier("bad;name") == "bad_name"
    with pytest.raises(ConfigurationError):
        sanitize_identifier("")


def test_operand_expression_scalars_and_columns():
    assert operand_expression(2, "duckdb") == "(2)"
    assert operand_expression(2.5, "duckdb") == "(2.5)"
    assert operand_expression("3", "duckdb") == "(3)"
    assert operand_expression("2.50", "duckdb") == "(2.50)"
    assert operand_expression(True, "postgres") == "(TRUE)"
    assert operand_expression(
        "x", "postgres", alias="s"
    ) == '"s"."x"'
    assert operand_expression(
        "x", "duckdb", parenthesize_scalar=False, numeric_cast=False
    ) == '"x"'


def test_numeric_operand_expression_casts_text_columns():
    types = {"code": "TEXT", "score": "DOUBLE PRECISION"}
    assert numeric_operand_expression(
        "code", "duckdb", column_types=types
    ) == 'TRY_CAST("code" AS DOUBLE)'
    assert numeric_operand_expression(
        "score", "duckdb", column_types=types
    ) == '"score"'
    assert numeric_operand_expression(
        "score", "postgres", column_types=types, alias="s"
    ) == '"s"."score"'


def test_binary_expression_and_nullif_guard():
    types = {"x": "DOUBLE", "y": "DOUBLE"}
    assert binary_expression(
        "x", 2, "+", dialect="duckdb", alias="s", column_types=types
    ) == '"s"."x" + (2)'
    assert binary_expression(
        "x", "y", "/", dialect="duckdb", column_types=types,
        divisor_nullif=True,
    ) == '"x" / NULLIF("y", 0)'


def test_binary_expression_rejects_scalar_scalar_and_empty_op():
    with pytest.raises(OperationError, match="scalar-scalar"):
        binary_expression(1, 2, "+", dialect="duckdb")
    with pytest.raises(ValueError, match="operator"):
        binary_expression("x", 2, " ", dialect="duckdb")


def test_generated_column_name_matches_memframe_conventions():
    assert generated_column_name("salary", "add", 100) == "salary_add__100"
    assert generated_column_name("salary", "mul", 2.5) == (
        "salary_mul__2_5"
    )
    assert generated_column_name(2, "add", "x") == "_2_add_x"
    assert generated_column_name("my col", "sub", "other col") == (
        "my_col_sub_other_col"
    )
    assert generated_column_name('"quoted"', "pow", 2) == (
        "quoted_pow__2"
    )
    assert generated_column_name("x", "") == "x"
