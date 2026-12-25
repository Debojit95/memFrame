"""Compile element-wise column comparisons as read-only projections."""

from __future__ import annotations

from typing import Any

from memframe.core.indexing import assert_user_column
from memframe.exceptions import ConfigurationError, OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.expressions import sanitize_identifier
from memframe.sqlbuilder.query import Relation, with_generated_column
from memframe.sqlbuilder.render import quote_identifier
from memframe.utils.str_compare_parser import parse_compare_expression

_VALID_OPS = {"==", "!=", ">", "<", ">=", "<="}
_OP_NAMES = {
    "==": "eq",
    "=": "eq",
    "!=": "ne",
    ">": "gt",
    "<": "lt",
    ">=": "ge",
    "<=": "le",
}


def _resolve_column(relation: Relation, name: Any) -> str:
    if not isinstance(name, str) or not name:
        raise OperationError("Column name must be a non-empty string")
    try:
        safe = sanitize_identifier(name, allow_qualified=False)
    except ConfigurationError as exc:
        raise OperationError(str(exc)) from exc
    try:
        assert_user_column(safe)
    except ValueError as exc:
        raise OperationError(str(exc)) from exc
    lowered = safe.lower()
    for column in relation.columns:
        if sanitize_identifier(column, allow_qualified=False).lower() == lowered:
            return str(column)
    raise OperationError(f"Column '{name}' not found in relation")


def _family(sql_type: Any) -> str:
    if not sql_type:
        return "categorical"
    base = str(sql_type).upper().strip().split("(", 1)[0].strip()
    if "TIMESTAMP" in base or base in {"DATE", "DATETIME", "TIMESTAMPTZ"}:
        return "datetime"
    if base in {
        "INTEGER", "INT", "BIGINT", "SMALLINT", "TINYINT",
        "FLOAT", "DOUBLE", "DOUBLE PRECISION", "REAL", "NUMERIC", "DECIMAL",
        "INT8", "INT16", "INT32", "INT64", "UINT8", "UINT16", "UINT32",
        "UINT64", "FLOAT32", "FLOAT64",
    }:
        return "numeric"
    return "categorical"


@dispatch.register_operation("compare")
async def compile_compare(state: dispatch.CompileState, *args: Any, **kwargs: Any) -> Relation:
    if len(args) == 1 and not kwargs:
        if not isinstance(args[0], str):
            raise OperationError("compare expression must be a string")
        col1, operator, col2 = parse_compare_expression(args[0])
    elif len(args) == 3 and not kwargs:
        col1, col2, operator = args
    else:
        raise OperationError(
            "compare() expects either one expression string or "
            "three arguments: col1, col2, operator"
        )
    if not all(isinstance(item, str) for item in (col1, col2, operator)):
        raise OperationError("compare columns and operator must be strings")
    op = operator.strip()
    if op not in _VALID_OPS:
        raise OperationError(
            f"Invalid operator '{operator}'. Must be one of {sorted(_VALID_OPS)}"
        )

    relation = state.relation
    left_col = _resolve_column(relation, col1)
    right_col = _resolve_column(relation, col2)
    metadata = await state.context.source_metadata()
    family_left = _family(metadata.column_types.get(left_col))
    family_right = _family(metadata.column_types.get(right_col))
    if family_left != family_right:
        raise OperationError(
            f"Datatype mismatch: '{left_col}' is {family_left}, "
            f"but '{right_col}' is {family_right}"
        )

    dialect = relation.dialect
    alias = quote_identifier("_src", dialect)
    left_sql = f"{alias}.{quote_identifier(left_col, dialect)}"
    right_sql = f"{alias}.{quote_identifier(right_col, dialect)}"
    if family_left == "datetime":
        cast_type = (
            "Nullable(DateTime64(6))"
            if dialect == "clickhouse"
            else "TIMESTAMPTZ"
        )
        left_sql = f"CAST({left_sql} AS {cast_type})"
        right_sql = f"CAST({right_sql} AS {cast_type})"

    sql_operator = "=" if op == "==" else op
    target = sanitize_identifier(
        f"cmp_{left_col}_{_OP_NAMES.get(op, op)}_{right_col}",
        allow_qualified=False,
    )
    expression = f"({left_sql} {sql_operator} {right_sql})"
    return with_generated_column(relation, expression, target)
