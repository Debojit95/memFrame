"""Compile inspection summaries and full-table projections to SQL."""

from __future__ import annotations

from typing import Any, List, Optional

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.cleaning.base import q
from memframe.sqlbuilder.query import Relation, select_columns
from memframe.sqlbuilder.render import render_literal
from memframe.sqlbuilder.stats import (
    _classify,
    _double_cast,
    _median,
    _quantile,
    _resolve_column,
)


def _src(dialect: str, column: str) -> str:
    return f'{q(dialect, "_src")}.{q(dialect, column)}'


def _std_expr(dialect: str, expr: str) -> str:
    fn = "stddevSamp" if dialect == "clickhouse" else "STDDEV_SAMP"
    return f"{fn}({expr})"


def _normalize_requested(
    relation: Relation,
    columns: Any,
    *,
    non_empty: bool = True,
) -> List[str]:
    if columns is None or columns == "*" or columns == ["*"]:
        return [str(col) for col in relation.visible_columns]
    if isinstance(columns, str):
        names = [columns]
    else:
        try:
            names = [str(item) for item in columns]
        except TypeError as exc:
            raise OperationError(
                "columns must be a list of column names or '*'"
            ) from exc
    resolved: List[str] = []
    for name in names:
        if name in ("*",):
            return [str(col) for col in relation.visible_columns]
        try:
            actual = _resolve_column(relation, name)
        except OperationError:
            continue
        if actual not in resolved:
            resolved.append(actual)
    if non_empty and not resolved:
        raise OperationError("No valid columns found")
    return resolved


def _numeric_summary_branch(
    relation: Relation,
    column: str,
    *,
    extra_select: str = "",
) -> str:
    dialect = relation.dialect
    expr = _src(dialect, column)
    parts = []
    if extra_select:
        parts.append(extra_select)
    parts.extend(
        [
            f"{render_literal(column, dialect)} AS {q(dialect, 'column_name')}",
            f"{_double_cast(dialect, f'COUNT({expr})')} AS {q(dialect, 'count')}",
            f"{_double_cast(dialect, f'AVG({expr})')} AS {q(dialect, 'mean')}",
            f"{_double_cast(dialect, _std_expr(dialect, expr))} AS {q(dialect, 'std')}",
            f"{_double_cast(dialect, f'MIN({expr})')} AS {q(dialect, 'min')}",
            f"{_double_cast(dialect, _quantile(dialect, expr, 0.25))} AS {q(dialect, '25%')}",
            f"{_double_cast(dialect, _median(dialect, expr))} AS {q(dialect, '50%')}",
            f"{_double_cast(dialect, _quantile(dialect, expr, 0.75))} AS {q(dialect, '75%')}",
            f"{_double_cast(dialect, f'MAX({expr})')} AS {q(dialect, 'max')}",
            f"{_double_cast(dialect, f'COUNT(*) - COUNT({expr})')} AS {q(dialect, 'nulls')}",
        ]
    )
    return (
        f"SELECT {', '.join(parts)} FROM ({relation.sql}) AS {q(dialect, '_src')}"
    )


@dispatch.register_operation("describe")
async def compile_describe(
    state,
    columns: Optional[List[str]] = None,
) -> Relation:
    relation = state.relation
    dialect = relation.dialect
    metadata = await state.context.source_metadata()
    if columns is None or columns == "*" or columns == ["*"]:
        selected = [
            str(col)
            for col in relation.visible_columns
            if _classify(metadata.column_types.get(str(col))) == "numeric"
        ]
        if not selected:
            raise OperationError(
                "No numeric columns found for descriptive statistics"
            )
    else:
        selected = _normalize_requested(relation, columns)
        if not selected:
            raise OperationError(
                "No numeric columns found for descriptive statistics"
            )

    stat_exprs = {
        "count": lambda expr: f"COUNT({expr})",
        "mean": lambda expr: f"AVG({expr})",
        "std": lambda expr: _std_expr(dialect, expr),
        "min": lambda expr: f"MIN({expr})",
        "25%": lambda expr: _quantile(dialect, expr, 0.25),
        "50%": lambda expr: _median(dialect, expr),
        "75%": lambda expr: _quantile(dialect, expr, 0.75),
        "max": lambda expr: f"MAX({expr})",
    }
    branches = []
    for stat, builder in stat_exprs.items():
        columns_sql = ", ".join(
            f"{_double_cast(dialect, builder(_src(dialect, col)))} "
            f"AS {q(dialect, col)}"
            for col in selected
        )
        branches.append(
            f"SELECT {render_literal(stat, dialect)} AS "
            f"{q(dialect, 'statistic')}, {columns_sql} "
            f"FROM ({relation.sql}) AS {q(dialect, '_src')}"
        )
    return Relation(
        sql=" UNION ALL ".join(branches),
        columns=["statistic", *selected],
        dialect=dialect,
    )


@dispatch.register_operation("info")
async def compile_info(state) -> Relation:
    relation = state.relation
    dialect = relation.dialect
    metadata = await state.context.source_metadata()
    columns = [str(col) for col in relation.visible_columns]
    if not columns:
        raise OperationError("No columns found in table")
    branches = []
    for column in columns:
        expr = _src(dialect, column)
        data_type = metadata.column_types.get(column, "UNKNOWN")
        null_count = f"SUM(CASE WHEN {expr} IS NULL THEN 1 ELSE 0 END)"
        branch = (
            f"SELECT {render_literal(column, dialect)} AS {q(dialect, 'column_name')}, "
            f"{render_literal(data_type, dialect)} AS {q(dialect, 'data_type')}, "
            f"{null_count} AS {q(dialect, 'null_count')}, "
            f"COUNT({expr}) AS {q(dialect, 'non_null_count')}, "
            f"CASE WHEN COUNT(*) = 0 THEN 0.0 ELSE "
            f"{_double_cast(dialect, null_count)} * 100 / "
            f"{_double_cast(dialect, 'COUNT(*)')} END AS {q(dialect, 'null_percentage')}, "
            f"COUNT(DISTINCT {expr}) AS {q(dialect, 'distinct_count')} "
            f"FROM ({relation.sql}) AS {q(dialect, '_src')}"
        )
        branches.append(branch)
    return Relation(
        sql=" UNION ALL ".join(branches),
        columns=[
            "column_name", "data_type", "null_count",
            "non_null_count", "null_percentage", "distinct_count",
        ],
        dialect=dialect,
    )


@dispatch.register_operation("null_analysis")
async def compile_null_analysis(
    state,
    columns: Optional[List[str]] = None,
) -> Relation:
    relation = state.relation
    dialect = relation.dialect
    selected = _normalize_requested(relation, columns)
    if not selected:
        raise OperationError("No valid columns found")
    branches = []
    for column in selected:
        expr = _src(dialect, column)
        branch = (
            f"SELECT {render_literal(column, dialect)} AS {q(dialect, 'column_name')}, "
            f"COUNT(*) > COUNT({expr}) AS {q(dialect, 'contains_null')}, "
            f"CASE WHEN COUNT(*) = 0 THEN 0.0 ELSE "
            f"{_double_cast(dialect, f'COUNT(*) - COUNT({expr})')} * 100 / "
            f"{_double_cast(dialect, 'COUNT(*)')} END AS {q(dialect, 'percent_missing')} "
            f"FROM ({relation.sql}) AS {q(dialect, '_src')}"
        )
        branches.append(branch)
    return Relation(
        sql=" UNION ALL ".join(branches),
        columns=["column_name", "contains_null", "percent_missing"],
        dialect=dialect,
    )


@dispatch.register_operation("data_quality_missing_values")
async def compile_data_quality_missing_values(
    state,
    columns: List[str],
) -> Relation:
    relation = state.relation
    dialect = relation.dialect
    selected = _normalize_requested(relation, columns)
    if not selected:
        raise OperationError("No valid columns found")
    branches = []
    for column in selected:
        expr = _src(dialect, column)
        branch = (
            f"SELECT {render_literal(column, dialect)} AS {q(dialect, 'column_name')}, "
            f"COUNT(*) AS {q(dialect, 'total')}, "
            f"COUNT({expr}) AS {q(dialect, 'non_null')}, "
            f"COUNT(*) - COUNT({expr}) AS {q(dialect, 'missing')}, "
            f"CASE WHEN COUNT(*) = 0 THEN 0.0 ELSE "
            f"{_double_cast(dialect, f'COUNT(*) - COUNT({expr})')} * 100 / "
            f"{_double_cast(dialect, 'COUNT(*)')} END AS {q(dialect, 'missing_pct')} "
            f"FROM ({relation.sql}) AS {q(dialect, '_src')}"
        )
        branches.append(branch)
    return Relation(
        sql=" UNION ALL ".join(branches),
        columns=["column_name", "total", "non_null", "missing", "missing_pct"],
        dialect=dialect,
    )


@dispatch.register_operation("data_quality_completeness_score")
async def compile_data_quality_completeness_score(
    state,
    columns: List[str],
) -> Relation:
    relation = state.relation
    dialect = relation.dialect
    selected = _normalize_requested(relation, columns)
    if not selected:
        raise OperationError("No valid columns found")
    branches = []
    for column in selected:
        expr = _src(dialect, column)
        branch = (
            f"SELECT {render_literal(column, dialect)} AS {q(dialect, 'column_name')}, "
            f"CASE WHEN COUNT(*) = 0 THEN 0.0 ELSE "
            f"{_double_cast(dialect, f'COUNT({expr})')} * 100 / "
            f"{_double_cast(dialect, 'COUNT(*)')} END AS {q(dialect, 'completeness')} "
            f"FROM ({relation.sql}) AS {q(dialect, '_src')}"
        )
        branches.append(branch)
    return Relation(
        sql=" UNION ALL ".join(branches),
        columns=["column_name", "completeness"],
        dialect=dialect,
    )


@dispatch.register_operation("comprehensive_numeric_summary")
async def compile_comprehensive_numeric_summary(
    state,
    columns: List[str],
) -> Relation:
    relation = state.relation
    selected = _normalize_requested(relation, columns)[:20]
    if not selected:
        raise OperationError("No valid columns found")
    branches = [
        _numeric_summary_branch(relation, column) for column in selected
    ]
    return Relation(
        sql=" UNION ALL ".join(branches),
        columns=[
            "column_name", "count", "mean", "std", "min",
            "25%", "50%", "75%", "max", "nulls",
        ],
        dialect=relation.dialect,
    )


@dispatch.register_operation("statistical_profile_report")
async def compile_statistical_profile_report(
    state,
    columns: List[str],
) -> Relation:
    relation = state.relation
    dialect = relation.dialect
    selected = _normalize_requested(relation, columns)[:20]
    if not selected:
        raise OperationError("No valid columns found")
    branches = []
    for column in selected:
        expr = _src(dialect, column)
        completeness = (
            f"CASE WHEN COUNT(*) = 0 THEN 0.0 ELSE "
            f"{_double_cast(dialect, f'COUNT({expr})')} * 100 / "
            f"{_double_cast(dialect, 'COUNT(*)')} END"
        )
        branch = (
            f"SELECT {render_literal(column, dialect)} AS {q(dialect, 'column_name')}, "
            f"{completeness} AS {q(dialect, 'completeness')}, "
            f"{_double_cast(dialect, f'COUNT({expr})')} AS {q(dialect, 'count')}, "
            f"{_double_cast(dialect, f'AVG({expr})')} AS {q(dialect, 'mean')}, "
            f"{_double_cast(dialect, _std_expr(dialect, expr))} AS {q(dialect, 'std')}, "
            f"{_double_cast(dialect, f'MIN({expr})')} AS {q(dialect, 'min')}, "
            f"{_double_cast(dialect, _quantile(dialect, expr, 0.25))} AS {q(dialect, '25%')}, "
            f"{_double_cast(dialect, _median(dialect, expr))} AS {q(dialect, '50%')}, "
            f"{_double_cast(dialect, _quantile(dialect, expr, 0.75))} AS {q(dialect, '75%')}, "
            f"{_double_cast(dialect, f'MAX({expr})')} AS {q(dialect, 'max')}, "
            f"{_double_cast(dialect, f'COUNT(*) - COUNT({expr})')} AS {q(dialect, 'nulls')} "
            f"FROM ({relation.sql}) AS {q(dialect, '_src')}"
        )
        branches.append(branch)
    return Relation(
        sql=" UNION ALL ".join(branches),
        columns=[
            "column_name", "completeness", "count", "mean", "std",
            "min", "25%", "50%", "75%", "max", "nulls",
        ],
        dialect=dialect,
    )


def _full_table_columns(relation: Relation, columns: Any) -> List[str]:
    visible = [str(col) for col in relation.visible_columns]
    if columns is None or columns == "*" or columns == ["*"]:
        selected = visible
    else:
        names = [columns] if isinstance(columns, str) else list(columns)
        selected = []
        for name in names:
            try:
                actual = _resolve_column(relation, str(name))
            except OperationError:
                continue
            if actual in visible and actual not in selected:
                selected.append(actual)
        if not selected:
            selected = visible
    if not selected:
        raise OperationError("No columns selected")
    return selected


@dispatch.register_operation("full_table")
async def compile_full_table(
    state,
    columns: Optional[List[str]] = None,
    chunk_size: Optional[int] = None,
) -> Relation:
    if chunk_size is not None:
        raise OperationError(
            "chunk_size streaming is not supported in sql_builder mode"
        )
    relation = state.relation
    selected = _full_table_columns(relation, columns)
    return select_columns(relation, selected)


@dispatch.register_operation("values")
async def compile_values(state) -> Relation:
    relation = state.relation
    selected = [str(col) for col in relation.visible_columns]
    if not selected:
        raise OperationError("No columns selected")
    return select_columns(relation, selected)
