"""Compile read-only schema, cast, assignment, and update projections."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from memframe.core.indexing import MF_IDX, assert_user_column
from memframe.exceptions import ConfigurationError, OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.cleaning.base import q, resolve_column
from memframe.sqlbuilder.expressions import sanitize_identifier
from memframe.sqlbuilder.query import (
    Relation,
    select_expressions,
    with_generated_column,
)
from memframe.sqlbuilder.render import render_literal

_DTYPE_MAP: Dict[str, Dict[str, str]] = {
    "duckdb": {
        "int": "INTEGER", "int8": "INTEGER", "int16": "INTEGER",
        "int32": "INTEGER", "int64": "BIGINT", "float": "FLOAT",
        "float32": "FLOAT", "float64": "DOUBLE", "double": "DOUBLE",
        "str": "TEXT", "string": "TEXT", "text": "TEXT",
    },
    "postgres": {
        "int": "INTEGER", "int8": "INTEGER", "int16": "INTEGER",
        "int32": "INTEGER", "int64": "BIGINT", "float": "REAL",
        "float32": "REAL", "float64": "DOUBLE PRECISION",
        "double": "DOUBLE PRECISION", "str": "TEXT", "string": "TEXT",
        "text": "TEXT",
    },
    "clickhouse": {
        "int": "Int64", "int8": "Int8", "int16": "Int16",
        "int32": "Int32", "int64": "Int64", "float": "Float64",
        "float32": "Float32", "float64": "Float64", "double": "Float64",
        "str": "String", "string": "String", "text": "String",
    },
}
_CH_STRING_CAST = {
    "int": "toInt64OrNull", "int8": "toInt8OrNull",
    "int16": "toInt16OrNull", "int32": "toInt32OrNull",
    "int64": "toInt64OrNull", "float": "toFloat64OrNull",
    "float32": "toFloat32OrNull", "float64": "toFloat64OrNull",
    "double": "toFloat64OrNull",
}


def _safe_new_column(value: Any, name: str = "column name") -> str:
    if not isinstance(value, str) or not value.strip():
        raise OperationError(f"{name} must be a non-empty string")
    try:
        safe = sanitize_identifier(value, allow_qualified=False)
        assert_user_column(safe)
    except (ConfigurationError, ValueError) as exc:
        raise OperationError(str(exc)) from exc
    return safe


@dispatch.register_operation("rename")
async def compile_rename(
    state,
    columns: Dict[str, str],
) -> Relation:
    relation = state.relation
    if not isinstance(columns, dict):
        raise OperationError("columns must be a mapping of old names to new names")
    mapping: Dict[str, str] = {}
    for old, new in columns.items():
        resolved = resolve_column(relation, old)
        mapping[resolved] = _safe_new_column(new)
    dialect = relation.dialect
    alias = q(dialect, "_src")
    items = []
    output = []
    used = set()
    for column in relation.columns:
        name = str(column)
        renamed = mapping.get(name, name)
        key = renamed.lower()
        if key in used:
            raise OperationError(
                f"Duplicate column name '{renamed}' after rename"
            )
        used.add(key)
        output.append(renamed)
        if renamed == name:
            items.append(f"{alias}.{q(dialect, name)}")
        else:
            items.append(
                f"{alias}.{q(dialect, name)} AS {q(dialect, renamed)}"
            )
    return select_expressions(relation, items, columns=output)


def _cast_expression(
    raw: str,
    key: str,
    requested: str,
    source_type: str,
    dialect: str,
) -> str:
    target = _DTYPE_MAP[dialect].get(key)
    if target is None:
        raise OperationError(f"Unsupported dtype '{requested}'")
    if dialect == "clickhouse":
        if target == "String":
            return f"toString({raw})"
        source_is_string = any(
            token in source_type
            for token in ("string", "text", "varchar", "char")
        )
        if source_is_string and key in _CH_STRING_CAST:
            return f"{_CH_STRING_CAST[key]}({raw})"
        return f"CAST({raw} AS Nullable({target}))"
    return f"CAST({raw} AS {target})"


@dispatch.register_operation("astype")
async def compile_astype(
    state,
    columns: Optional[List[str]] = None,
    dtypes: Optional[List[str]] = None,
    dtype_map: Optional[Dict[str, str]] = None,
) -> Relation:
    if dtype_map is None:
        if columns is None or dtypes is None:
            raise OperationError(
                "Provide either dtype_map OR (columns + dtypes)"
            )
        column_list = [columns] if isinstance(columns, str) else list(columns)
        dtype_list = [dtypes] if isinstance(dtypes, str) else list(dtypes)
        if len(column_list) != len(dtype_list):
            raise OperationError("columns and dtypes length mismatch")
        dtype_map = dict(zip(column_list, dtype_list))
    if not isinstance(dtype_map, dict) or not dtype_map:
        raise OperationError("dtype_map cannot be empty")

    relation = state.relation
    dialect = relation.dialect
    metadata = await state.context.source_metadata()
    alias = q(dialect, "_src")
    items = []
    output: List[str] = []
    for column_name, requested in dtype_map.items():
        resolved = resolve_column(relation, column_name)
        if not isinstance(requested, str):
            raise OperationError(f"Unsupported dtype '{requested}'")
        key = requested.strip().lower()
        if key not in _DTYPE_MAP[dialect]:
            raise OperationError(f"Unsupported dtype '{requested}'")
        raw = f"{alias}.{q(dialect, resolved)}"
        source_type = str(
            metadata.column_types.get(resolved, "")
        ).lower()
        expression = _cast_expression(
            raw, key, requested, source_type, dialect
        )
        items.append(f"{expression} AS {q(dialect, resolved)}")
        output.append(resolved)
    return select_expressions(relation, items, columns=output)


def _assignment_values(
    value: Any,
) -> Tuple[Optional[List[Any]], bool]:
    if isinstance(value, set):
        raise OperationError(
            "Sets are unordered; pass a list, tuple, or pandas Series"
        )
    if isinstance(value, dict):
        raise OperationError(
            "Unsupported value type: dict. Pass a scalar, list, tuple, or pandas Series"
        )
    if isinstance(value, (list, tuple)):
        return list(value), False
    if (
        not isinstance(value, (str, bytes))
        and hasattr(value, "tolist")
        and callable(value.tolist)
    ):
        return list(value.tolist()), False
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        return None, True
    try:
        return list(value), False
    except TypeError as exc:
        raise OperationError(
            f"Unsupported value type: {type(value).__name__}"
        ) from exc


@dispatch.register_operation("insert")
async def compile_insert(
    state,
    column: str,
    value: Any,
) -> Relation:
    relation = state.relation
    dialect = relation.dialect
    safe_column = _safe_new_column(column)
    existing = next(
        (
            str(col) for col in relation.columns
            if str(col).lower() == safe_column.lower()
        ),
        safe_column,
    )
    values, is_scalar = _assignment_values(value)
    if is_scalar:
        if (
            not isinstance(value, (str, bytes))
            and hasattr(value, "item")
            and callable(value.item)
        ):
            try:
                value = value.item()
            except Exception:
                pass
        expression = render_literal(value, dialect)
    else:
        if not values:
            raise OperationError("value sequence cannot be empty")
        if MF_IDX not in relation.columns:
            raise OperationError(
                "insert with a sequence requires an _mf_idx row index in "
                "sql_builder mode"
            )
        index_sql = f"{q(dialect, '_src')}.{q(dialect, MF_IDX)}"
        arms = " ".join(
            f"WHEN {index_sql} = {ordinal} THEN "
            f"{render_literal(item, dialect)}"
            for ordinal, item in enumerate(values)
        )
        expression = f"CASE {arms} ELSE NULL END"
    return with_generated_column(relation, expression, existing)


@dispatch.register_operation("update")
async def compile_update(
    state,
    on: str,
    other_table: str,
    other_schema: str = "memframe_upload",
    overwrite: bool = True,
    errors: str = "ignore",
) -> Relation:
    if errors not in ("ignore", "raise"):
        raise OperationError("errors must be 'ignore' or 'raise'")
    if errors == "raise":
        raise OperationError(
            "update(errors='raise') requires a data scan and is not supported "
            "in sql_builder mode"
        )
    if not isinstance(overwrite, bool):
        raise OperationError("overwrite must be a boolean")
    relation = state.relation
    dialect = relation.dialect
    left_key = resolve_column(relation, on)
    schema = (
        state.context.source_schema
        if other_schema in (None, "memframe_upload")
        else str(other_schema)
    )
    right_meta = await state.context.table_metadata(
        str(other_table), schema
    )
    right_key = right_meta.resolve_column(left_key)
    right_by_lower = {
        str(col).lower(): str(col) for col in right_meta.visible_columns
    }
    left_visible = [str(col) for col in relation.visible_columns]
    common = [
        col for col in left_visible
        if col.lower() in right_by_lower and col != left_key
    ]
    left_alias = q(dialect, "l")
    right_alias = q(dialect, "r")
    output = [str(col) for col in relation.columns]
    if not common:
        items = [
            f"{left_alias}.{q(dialect, col)}" for col in relation.columns
        ]
        sql = (
            f"SELECT {', '.join(items)} FROM ({relation.sql}) AS {left_alias}"
        )
        return Relation(sql=sql, columns=output, dialect=dialect)

    items = []
    common_set = set(common)
    for column in relation.columns:
        name = str(column)
        left_ref = f"{left_alias}.{q(dialect, name)}"
        if name not in common_set:
            items.append(f"{left_ref} AS {q(dialect, name)}")
            continue
        right_name = right_by_lower[name.lower()]
        right_ref = f"{right_alias}.{q(dialect, right_name)}"
        if overwrite:
            expression = (
                f"CASE WHEN {right_ref} IS NOT NULL THEN {right_ref} "
                f"ELSE {left_ref} END"
            )
        else:
            expression = (
                f"CASE WHEN {left_ref} IS NULL AND {right_ref} IS NOT NULL "
                f"THEN {right_ref} ELSE {left_ref} END"
            )
        items.append(f"{expression} AS {q(dialect, name)}")
    sql = (
        f"SELECT {', '.join(items)} "
        f"FROM ({relation.sql}) AS {left_alias} "
        f"LEFT JOIN {right_meta.qualified_name} AS {right_alias} "
        f"ON {left_alias}.{q(dialect, left_key)} = "
        f"{right_alias}.{q(dialect, right_key)}"
    )
    return Relation(sql=sql, columns=output, dialect=dialect)
