"""Compile categorical cleaning operations."""

from __future__ import annotations

from typing import Any, Dict, List

from memframe.core.indexing import visible_columns
from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.cleaning.base import (
    cleaned_name,
    col_ref,
    resolve_column,
)
from memframe.sqlbuilder.query import Relation, with_generated_column
from memframe.sqlbuilder.render import render_literal


@dispatch.register_operation("map_values")
async def compile_map_values(
    state,
    column: str,
    mapping: Dict[Any, Any],
) -> Relation:
    if not isinstance(mapping, dict) or not mapping:
        raise OperationError("No mapping provided")
    relation = state.relation
    resolved = resolve_column(relation, column)
    dialect = relation.dialect
    expr = col_ref(relation, resolved)
    arms = []
    for old, new in mapping.items():
        arms.append(
            f"WHEN {expr} = {render_literal(old, dialect)} "
            f"THEN {render_literal(new, dialect)}"
        )
    expression = f"CASE {' '.join(arms)} ELSE {expr} END"
    suffix = "mapped_" + "_".join(str(key) for key in mapping.keys())
    target = cleaned_name(resolved, suffix)
    return with_generated_column(relation, expression, target)


@dispatch.register_operation("filter_valid")
async def compile_filter_valid(
    state,
    column: str,
    valid_values: List[str],
) -> Relation:
    if not valid_values:
        raise OperationError("No valid_values provided")
    relation = state.relation
    resolved = resolve_column(relation, column)
    dialect = relation.dialect
    expr = col_ref(relation, resolved)
    values = ", ".join(
        render_literal(value, dialect) for value in valid_values
    )
    expression = (
        f"CASE WHEN {expr} IN ({values}) THEN {expr} ELSE NULL END"
    )
    suffix = "valid_values_" + "_".join(str(value) for value in valid_values)
    target = cleaned_name(resolved, suffix)
    return with_generated_column(relation, expression, target)


@dispatch.register_operation("compress_rare")
async def compile_compress_rare(
    state,
    column: str,
    min_count: int = 10,
    other_label: str = "other",
) -> Relation:
    if isinstance(min_count, bool) or not isinstance(min_count, int) or min_count < 1:
        raise OperationError("min_count must be a positive integer")
    relation = state.relation
    resolved = resolve_column(relation, column)
    dialect = relation.dialect
    expr = col_ref(relation, resolved)
    expression = (
        f"CASE WHEN {expr} IS NULL THEN NULL "
        f"WHEN COUNT(*) OVER (PARTITION BY {expr}) < {min_count} "
        f"THEN {render_literal(other_label, dialect)} ELSE {expr} END"
    )
    target = cleaned_name(
        resolved, f"compressed_{min_count}_{other_label}"
    )
    return with_generated_column(relation, expression, target)


def _normalize_replace_rules(
    relation: Relation,
    column: Any,
    to_replace: Any,
    value: Any,
    regex: Any,
) -> Dict[str, Any]:
    columns = (
        [str(col) for col in visible_columns(relation.columns)]
        if column is None
        else ([column] if isinstance(column, str) else list(column))
    )
    if not columns:
        raise OperationError("columns must name at least one column")
    targets = [resolve_column(relation, col) for col in columns]
    if regex:
        if not isinstance(to_replace, str):
            raise OperationError("regex replace requires a string pattern")
        return {target: ("regex", to_replace, value) for target in targets}
    if isinstance(to_replace, dict):
        # Nested column -> mapping form.
        if any(isinstance(item, dict) for item in to_replace.values()):
            rules: Dict[str, Any] = {}
            for col_name, mapping in to_replace.items():
                if not isinstance(mapping, dict):
                    raise OperationError(
                        "Nested replace mappings must be dictionaries"
                    )
                target = resolve_column(relation, col_name)
                rules[target] = ("mapping", mapping)
            return rules
        return {target: ("mapping", dict(to_replace)) for target in targets}
    if isinstance(to_replace, (list, tuple)):
        if isinstance(value, (list, tuple)):
            if len(value) != len(to_replace):
                raise OperationError(
                    "to_replace and value lists must have equal length"
                )
            mapping = dict(zip(to_replace, value))
        else:
            mapping = {old: value for old in to_replace}
        return {target: ("mapping", mapping) for target in targets}
    if to_replace is None:
        raise OperationError("to_replace must not be None")
    return {target: ("mapping", {to_replace: value}) for target in targets}


@dispatch.register_operation("replace")
async def compile_replace(
    state,
    column: Any = None,
    to_replace: Any = None,
    value: Any = None,
    regex: Any = False,
) -> Relation:
    relation = state.relation
    dialect = relation.dialect
    rules = _normalize_replace_rules(
        relation, column, to_replace, value, regex
    )
    if not rules:
        raise OperationError("Nothing to replace — rules are empty")
    result = relation
    for target_col, rule in rules.items():
        expr = col_ref(result, target_col)
        kind = rule[0]
        if kind == "regex":
            pattern, replacement = rule[1], rule[2]
            if dialect == "clickhouse":
                expression = (
                    f"replaceRegexpAll(toString({expr}), "
                    f"{render_literal(pattern, dialect)}, "
                    f"{render_literal('' if replacement is None else replacement, dialect)})"
                )
            else:
                expression = (
                    f"REGEXP_REPLACE(CAST({expr} AS VARCHAR), "
                    f"{render_literal(pattern, dialect)}, "
                    f"{render_literal('' if replacement is None else replacement, dialect)}, 'g')"
                )
        else:
            mapping = rule[1]
            if not mapping:
                raise OperationError("Nothing to replace — rules are empty")
            arms = []
            for old, new in mapping.items():
                new_sql = render_literal(new, dialect) if new is not None else "NULL"
                arms.append(
                    f"WHEN {expr} = {render_literal(old, dialect)} THEN {new_sql}"
                )
            expression = f"CASE {' '.join(arms)} ELSE {expr} END"
        new_name = cleaned_name(target_col, "replaced")
        # Re-resolve column against current projected relation.
        result = with_generated_column(result, expression, new_name)
    return result
