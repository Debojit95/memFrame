"""Compile arithmetic operations as read-only projection queries."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import math
from typing import Any, Callable, Dict, List, Mapping

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.expressions import (
    binary_expression,
    generated_column_name,
    numeric_operand_expression,
    operand_kind,
)
from memframe.sqlbuilder.query import Relation, select_expressions
from memframe.sqlbuilder.render import quote_identifier, render_literal
from memframe.core.indexing import assert_user_column
from memframe.sqlbuilder.expressions import sanitize_identifier


def _lookup(relation: Relation) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for column in relation.columns:
        safe = sanitize_identifier(column, allow_qualified=False)
        lookup[safe.lower()] = str(column)
    return lookup


def _resolve_value(relation: Relation, value: Any) -> Any:
    if operand_kind(value) != "column":
        return value
    safe = sanitize_identifier(value, allow_qualified=False)
    try:
        assert_user_column(safe)
    except ValueError as exc:
        raise OperationError(str(exc)) from exc
    actual = _lookup(relation).get(safe.lower())
    if actual is None:
        raise OperationError(f"Column '{value}' not found in relation")
    return actual


def _numeric_weight(value: Any, dialect: str, name: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, str)):
        raise OperationError(f"{name} must be numeric")
    if isinstance(value, str):
        try:
            parsed = Decimal(value)
        except InvalidOperation as exc:
            raise OperationError(f"{name} must be numeric") from exc
        if not parsed.is_finite():
            raise OperationError(f"{name} must be finite")
        return str(parsed)
    if isinstance(value, Decimal) and not value.is_finite():
        raise OperationError(f"{name} must be finite")
    if isinstance(value, float) and not math.isfinite(value):
        raise OperationError(f"{name} must be finite")
    return render_literal(value, dialect)


def _fn_name(name: str, dialect: str) -> str:
    if dialect == "clickhouse":
        return {
            "MOD": "modulo",
            "POWER": "pow",
            "LN": "log",
        }.get(name, name.lower())
    if dialect == "postgres":
        return {"LOG10": "LOG"}.get(name, name)
    return name


def _round_expr(col: str, digits: int, dialect: str) -> str:
    if dialect == "postgres":
        return f"ROUND(CAST({col} AS NUMERIC), {digits})"
    return f"ROUND({col}, {digits})"


def _trunc_expr(col: str, digits: int, dialect: str) -> str:
    if dialect == "clickhouse":
        return f"truncate({col}, {digits})"
    if dialect == "postgres":
        return f"TRUNC(CAST({col} AS NUMERIC), {digits})"
    return f"TRUNC({col}, {digits})"


def _validate_digits(digits: Any) -> int:
    if isinstance(digits, bool) or not isinstance(digits, int):
        raise OperationError("digits must be an integer")
    return digits


def _project_generated(
    state: dispatch.CompileState,
    expression: str,
    target: str,
) -> Relation:
    relation = state.relation
    dialect = relation.dialect
    alias = quote_identifier("_src", dialect)
    q = lambda name: quote_identifier(name, dialect)  # noqa: E731
    try:
        assert_user_column(target)
    except ValueError as exc:
        raise OperationError(str(exc)) from exc
    items: List[str] = []
    output: List[str] = []
    replaced = False
    for column in relation.columns:
        if str(column) == target:
            items.append(f"{expression} AS {q(target)}")
            output.append(str(column))
            replaced = True
        else:
            items.append(f"{alias}.{q(column)}")
            output.append(str(column))
    if not replaced:
        items.append(f"{expression} AS {q(target)}")
        output.append(target)
    return select_expressions(relation, items, columns=output)


async def _column_types(state: dispatch.CompileState) -> Mapping[str, str]:
    metadata = await state.context.source_metadata()
    return metadata.column_types


def _wrap_error(exc: Exception) -> OperationError:
    return OperationError(str(exc))


async def _compile_binary(
    state: dispatch.CompileState,
    col1: Any,
    col2: Any,
    *,
    operator: str,
    generated_op: str,
    divisor_nullif: bool = False,
) -> Relation:
    try:
        relation = state.relation
        left = _resolve_value(relation, col1)
        right = _resolve_value(relation, col2)
        expression = binary_expression(
            left,
            right,
            operator,
            dialect=relation.dialect,
            alias="_src",
            column_types=await _column_types(state),
            divisor_nullif=divisor_nullif,
        )
        target = generated_column_name(left, generated_op, right)
        return _project_generated(state, expression, target)
    except Exception as exc:
        raise _wrap_error(exc) from exc


@dispatch.register_operation("add")
async def compile_add(state, col1, col2) -> Relation:
    return await _compile_binary(
        state, col1, col2, operator="+", generated_op="add"
    )


@dispatch.register_operation("subtract", "sub")
async def compile_subtract(state, col1, col2) -> Relation:
    return await _compile_binary(
        state, col1, col2, operator="-", generated_op="sub"
    )


@dispatch.register_operation("mul")
async def compile_multiply(state, col1, col2) -> Relation:
    return await _compile_binary(
        state, col1, col2, operator="*", generated_op="mul"
    )


@dispatch.register_operation("div")
async def compile_divide(state, col1, col2) -> Relation:
    return await _compile_binary(
        state,
        col1,
        col2,
        operator="/",
        generated_op="div",
        divisor_nullif=True,
    )


@dispatch.register_operation("mod")
async def compile_modulo(state, col1, col2) -> Relation:
    try:
        relation = state.relation
        left = _resolve_value(relation, col1)
        right = _resolve_value(relation, col2)
        types = await _column_types(state)
        dialect = relation.dialect
        left_sql = numeric_operand_expression(
            left, dialect, alias="_src", column_types=types
        )
        right_sql = numeric_operand_expression(
            right, dialect, alias="_src", column_types=types
        )
        expression = f"{_fn_name('MOD', dialect)}({left_sql}, {right_sql})"
        target = generated_column_name(left, "mod", right)
        return _project_generated(state, expression, target)
    except Exception as exc:
        raise _wrap_error(exc) from exc


@dispatch.register_operation("pow")
async def compile_power(state, col1, col2) -> Relation:
    try:
        relation = state.relation
        left = _resolve_value(relation, col1)
        right = _resolve_value(relation, col2)
        types = await _column_types(state)
        dialect = relation.dialect
        left_sql = numeric_operand_expression(
            left, dialect, alias="_src", column_types=types
        )
        right_sql = numeric_operand_expression(
            right, dialect, alias="_src", column_types=types
        )
        expression = f"{_fn_name('POWER', dialect)}({left_sql}, {right_sql})"
        target = generated_column_name(left, "pow", right)
        return _project_generated(state, expression, target)
    except Exception as exc:
        raise _wrap_error(exc) from exc


async def _compile_unary(
    state: dispatch.CompileState,
    column: Any,
    *,
    generated_op: str,
    build: Callable[[str, str, str], str],
) -> Relation:
    try:
        relation = state.relation
        operand = _resolve_value(relation, column)
        types = await _column_types(state)
        dialect = relation.dialect
        col_sql = numeric_operand_expression(
            operand, dialect, alias="_src", column_types=types
        )
        expression = build(col_sql, dialect, "_src")
        target = generated_column_name(operand, generated_op)
        return _project_generated(state, expression, target)
    except Exception as exc:
        raise _wrap_error(exc) from exc


@dispatch.register_operation("abs")
async def compile_abs(state, column) -> Relation:
    return await _compile_unary(
        state,
        column,
        generated_op="abs",
        build=lambda col, dialect, alias: f"{_fn_name('ABS', dialect)}({col})",
    )


@dispatch.register_operation("negate")
async def compile_negate(state, column) -> Relation:
    return await _compile_unary(
        state,
        column,
        generated_op="neg",
        build=lambda col, dialect, alias: f"-({col})",
    )


@dispatch.register_operation("round")
async def compile_round(state, column, digits: int = 0) -> Relation:
    digits = _validate_digits(digits)
    return await _compile_unary(
        state,
        column,
        generated_op=f"round{digits}",
        build=lambda col, dialect, alias: _round_expr(col, digits, dialect),
    )


@dispatch.register_operation("ceil")
async def compile_ceil(state, column) -> Relation:
    return await _compile_unary(
        state,
        column,
        generated_op="ceil",
        build=lambda col, dialect, alias: f"{_fn_name('CEIL', dialect)}({col})",
    )


@dispatch.register_operation("floor")
async def compile_floor(state, column) -> Relation:
    return await _compile_unary(
        state,
        column,
        generated_op="floor",
        build=lambda col, dialect, alias: f"{_fn_name('FLOOR', dialect)}({col})",
    )


@dispatch.register_operation("truncate")
async def compile_truncate(state, column, digits: int = 0) -> Relation:
    digits = _validate_digits(digits)
    return await _compile_unary(
        state,
        column,
        generated_op=f"trunc{digits}",
        build=lambda col, dialect, alias: _trunc_expr(col, digits, dialect),
    )


@dispatch.register_operation("exp")
async def compile_exp(state, column) -> Relation:
    return await _compile_unary(
        state,
        column,
        generated_op="exp",
        build=lambda col, dialect, alias: f"{_fn_name('EXP', dialect)}({col})",
    )


@dispatch.register_operation("log")
async def compile_log(state, column) -> Relation:
    return await _compile_unary(
        state,
        column,
        generated_op="ln",
        build=lambda col, dialect, alias: (
            f"CASE WHEN {col} > 0 THEN {_fn_name('LN', dialect)}({col}) ELSE NULL END"
        ),
    )


@dispatch.register_operation("log10")
async def compile_log10(state, column) -> Relation:
    return await _compile_unary(
        state,
        column,
        generated_op="log10",
        build=lambda col, dialect, alias: (
            f"CASE WHEN {col} > 0 THEN {_fn_name('LOG10', dialect)}({col}) ELSE NULL END"
        ),
    )


@dispatch.register_operation("sqrt")
async def compile_sqrt(state, column) -> Relation:
    return await _compile_unary(
        state,
        column,
        generated_op="sqrt",
        build=lambda col, dialect, alias: (
            f"CASE WHEN {col} >= 0 THEN {_fn_name('SQRT', dialect)}({col}) ELSE NULL END"
        ),
    )


def _trig(op: str):
    async def compiler(state, column):
        return await _compile_unary(
            state,
            column,
            generated_op=op.lower(),
            build=lambda col, dialect, alias: f"{_fn_name(op, dialect)}({col})",
        )

    return compiler


dispatch.register_operation("sin")(_trig("SIN"))
dispatch.register_operation("cos")(_trig("COS"))
dispatch.register_operation("tan")(_trig("TAN"))
dispatch.register_operation("asin")(_trig("ASIN"))
dispatch.register_operation("acos")(_trig("ACOS"))
dispatch.register_operation("atan")(_trig("ATAN"))


@dispatch.register_operation("atan2")
async def compile_atan2(state, col1, col2) -> Relation:
    try:
        relation = state.relation
        left = _resolve_value(relation, col1)
        right = _resolve_value(relation, col2)
        types = await _column_types(state)
        dialect = relation.dialect
        left_sql = numeric_operand_expression(
            left, dialect, alias="_src", column_types=types
        )
        right_sql = numeric_operand_expression(
            right, dialect, alias="_src", column_types=types
        )
        expression = f"{_fn_name('ATAN2', dialect)}({left_sql}, {right_sql})"
        target = generated_column_name(left, "atan2", right)
        return _project_generated(state, expression, target)
    except Exception as exc:
        raise _wrap_error(exc) from exc


@dispatch.register_operation("weighted_sum")
async def compile_weighted_sum(
    state,
    col1,
    col2,
    weight1: Any = 1,
    weight2: Any = 1,
) -> Relation:
    try:
        relation = state.relation
        left = _resolve_value(relation, col1)
        right = _resolve_value(relation, col2)
        types = await _column_types(state)
        dialect = relation.dialect
        left_sql = numeric_operand_expression(
            left, dialect, alias="_src", column_types=types
        )
        right_sql = numeric_operand_expression(
            right, dialect, alias="_src", column_types=types
        )
        w1 = _numeric_weight(weight1, dialect, "weight1")
        w2 = _numeric_weight(weight2, dialect, "weight2")
        expression = (
            f"(({left_sql} * {w1}) + ({right_sql} * {w2})) / "
            f"NULLIF(({w1} + {w2}), 0)"
        )
        target = generated_column_name(left, "wavg", right)
        return _project_generated(state, expression, target)
    except Exception as exc:
        raise _wrap_error(exc) from exc


@dispatch.register_operation("percentage_change")
async def compile_percentage_change(state, old_col, new_col) -> Relation:
    try:
        relation = state.relation
        old = _resolve_value(relation, old_col)
        new = _resolve_value(relation, new_col)
        types = await _column_types(state)
        dialect = relation.dialect
        old_sql = numeric_operand_expression(
            old, dialect, alias="_src", column_types=types
        )
        new_sql = numeric_operand_expression(
            new, dialect, alias="_src", column_types=types
        )
        expression = (
            f"((1.0 * {new_sql} - 1.0 * {old_sql}) / "
            f"NULLIF(ABS(1.0 * {old_sql}), 0)) * 100"
        )
        target = generated_column_name(new, "pctch", old)
        return _project_generated(state, expression, target)
    except Exception as exc:
        raise _wrap_error(exc) from exc


@dispatch.register_operation("normalize_range")
async def compile_normalize_range(state, column) -> Relation:
    try:
        relation = state.relation
        operand = _resolve_value(relation, column)
        types = await _column_types(state)
        dialect = relation.dialect
        col_sql = numeric_operand_expression(
            operand, dialect, alias="_src", column_types=types
        )
        min_sql = f"MIN({col_sql}) OVER ()"
        max_sql = f"MAX({col_sql}) OVER ()"
        expression = (
            f"(1.0 * {col_sql} - {min_sql}) / "
            f"NULLIF(({max_sql} - {min_sql}), 0)"
        )
        target = generated_column_name(operand, "norm")
        return _project_generated(state, expression, target)
    except Exception as exc:
        raise _wrap_error(exc) from exc
