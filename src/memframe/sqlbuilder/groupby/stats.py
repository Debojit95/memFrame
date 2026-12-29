"""Compile grouped aggregate operations to standalone SQL."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.groupby.base import (
    col_ref,
    project_many,
    q,
    resolve_column,
    resolve_group_cols,
)
from memframe.sqlbuilder.query import Relation
from memframe.sqlbuilder.render import finalize_sql


def _agg_sql(stat: str, col_sql: str, dialect: str) -> str:
    if stat == "count":
        return f"COUNT({col_sql})"
    if stat == "sum":
        return f"SUM({col_sql})"
    if stat == "min":
        return f"MIN({col_sql})"
    if stat == "max":
        return f"MAX({col_sql})"
    if stat in ("mean", "avg"):
        return f"AVG({col_sql})"
    if stat == "nunique":
        return f"COUNT(DISTINCT {col_sql})"
    if stat == "range":
        return f"MAX({col_sql}) - MIN({col_sql})"
    if stat == "std":
        return (
            f"stddevPop({col_sql})"
            if dialect == "clickhouse"
            else f"STDDEV_POP({col_sql})"
        )
    if stat in ("var", "variance"):
        return (
            f"varPop({col_sql})"
            if dialect == "clickhouse"
            else f"VAR_POP({col_sql})"
        )
    if stat == "sem":
        if dialect == "clickhouse":
            return f"stddevPop({col_sql}) / sqrt(count({col_sql}))"
        return f"STDDEV_POP({col_sql}) / SQRT(COUNT({col_sql}))"
    if stat == "product":
        if dialect == "clickhouse":
            return f"exp(sum(ln(nullIf({col_sql}, 0))))"
        return f"EXP(SUM(LN(NULLIF({col_sql}, 0))))"
    if stat == "median":
        if dialect == "postgres":
            return f"PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY {col_sql})"
        if dialect == "clickhouse":
            return f"median({col_sql})"
        return f"MEDIAN({col_sql})"
    if stat == "mode":
        if dialect == "postgres":
            return f"MODE() WITHIN GROUP (ORDER BY {col_sql})"
        if dialect == "clickhouse":
            return f"topK(1)({col_sql})[1]"
        return f"MODE({col_sql})"
    raise OperationError(f"Unsupported group-by stat: {stat}")


def _build_specs(
    relation: Relation,
    state: dispatch.CompileState,
    agg_dict: Dict[str, Sequence[str]],
) -> List[Tuple[str, str]]:
    if not isinstance(agg_dict, dict) or not agg_dict:
        raise OperationError("agg_dict must be a non-empty mapping")
    dialect = relation.dialect
    specs: List[Tuple[str, str]] = []
    for col_name, stats in agg_dict.items():
        resolved = resolve_column(relation, col_name)
        stat_list = [stats] if isinstance(stats, str) else list(stats)
        if not stat_list:
            continue
        for stat in stat_list:
            stat_key = str(stat).strip().lower()
            expr = _agg_sql(stat_key, col_ref(relation, resolved), dialect)
            specs.append((f"{resolved}_{stat_key}", expr))
    if not specs:
        raise OperationError("No valid aggregate expressions generated")
    return specs


async def _compile_group_agg(
    state: dispatch.CompileState,
    agg_dict: Dict[str, Sequence[str]],
    map_feature: bool = False,
    **kwargs: Any,
) -> Relation:
    relation = state.relation
    groups = resolve_group_cols(relation, state.group_cols)
    specs = _build_specs(relation, state, agg_dict)
    dialect = relation.dialect
    if map_feature:
        targets = []
        for name, expr in specs:
            window_expr = f"{expr} OVER (PARTITION BY " + ", ".join(
                col_ref(relation, group) for group in groups
            ) + ")"
            targets.append((name, window_expr))
        return project_many(relation, targets)
    group_select = ", ".join(col_ref(relation, group) for group in groups)
    spec_select = ", ".join(
        f"{expr} AS {q(dialect, name)}" for name, expr in specs
    )
    group_by = ", ".join(col_ref(relation, group) for group in groups)
    sql = (
        f'SELECT {group_select}, {spec_select} FROM ({relation.sql}) AS "_src" '
        f"GROUP BY {group_by} ORDER BY {group_by}"
    )
    output_cols = tuple(groups) + tuple(name for name, _ in specs)
    return Relation(finalize_sql(sql), columns=output_cols, dialect=dialect)


@dispatch.register_operation("agg", namespace="groupby")
async def compile_group_agg(
    state,
    agg_dict: Any,
    new_table: Optional[str] = None,
    map_feature: bool = False,
    **kwargs: Any,
) -> Relation:
    if state.window is not None:
        from memframe.sqlbuilder.groupby.window import compile_grouped_window_agg
        funcs = kwargs.pop("funcs", None)
        if funcs is None and isinstance(new_table, (list, tuple)):
            funcs = new_table
        if funcs is None:
            raise OperationError("agg requires a list of window functions")
        return await compile_grouped_window_agg(
            state, "agg", agg_dict, funcs=funcs, **kwargs
        )
    if not isinstance(agg_dict, dict):
        raise OperationError("agg_dict must be a mapping")
    return await _compile_group_agg(
        state, agg_dict, map_feature=map_feature
    )


@dispatch.register_operation("agg")
async def compile_direct_agg(
    state: dispatch.CompileState,
    group_cols: Any,
    agg_dict: Any,
    new_table: Optional[str] = None,
    map_feature: bool = False,
) -> Relation:
    """Compile the direct ``ctx.agg(group_cols, agg_dict)`` entry point."""
    if isinstance(group_cols, str):
        columns = [group_cols]
    else:
        try:
            columns = [str(col) for col in group_cols]
        except TypeError as exc:
            raise OperationError(
                "group_cols must be a column name or list of column names"
            ) from exc
    if not columns:
        raise OperationError("At least one group-by column is required")
    if not isinstance(agg_dict, dict):
        raise OperationError("agg_dict must be a mapping")
    grouped_state = dispatch.CompileState(
        state.context,
        state.relation,
        namespace="groupby",
        group_cols=tuple(columns),
    )
    return await _compile_group_agg(
        grouped_state, agg_dict, map_feature=map_feature
    )


async def _simple_group_stat(
    state: dispatch.CompileState,
    op: str,
    column: Any,
    map_feature: bool = False,
    **kwargs: Any,
) -> Relation:
    if state.window is not None:
        from memframe.sqlbuilder.groupby.window import compile_grouped_window_agg
        return await compile_grouped_window_agg(
            state, op, column, map_feature=map_feature, **kwargs
        )
    if not isinstance(column, str):
        raise OperationError(f"{op} expects a column name")
    return await _compile_group_agg(
        state, {column: [op]}, map_feature=map_feature
    )


def _register_stat(op: str):
    async def compiler(
        state,
        column: str,
        map_feature: bool = False,
        **kwargs: Any,
    ) -> Relation:
        return await _simple_group_stat(
            state, op, column, map_feature=map_feature, **kwargs
        )

    compiler.__name__ = f"compile_groupby_{op}"
    return compiler


for _op in (
    "sum", "mean", "min", "max", "count", "median", "mode",
    "std", "var", "sem", "nunique", "range", "product",
):
    dispatch.register_operation(_op, namespace="groupby")(_register_stat(_op))


@dispatch.register_operation("event_rate", namespace="groupby")
async def compile_group_event_rate(
    state,
    datetime_col: str,
    unit: str = "day",
    new_table: Optional[str] = None,
) -> Relation:
    if state.window is not None:
        from memframe.sqlbuilder.groupby.window import compile_grouped_window_agg
        return await compile_grouped_window_agg(state, "event_rate", datetime_col)
    relation = state.relation
    groups = resolve_group_cols(relation, state.group_cols)
    resolved = resolve_column(relation, datetime_col)
    dialect = relation.dialect
    expr = col_ref(relation, resolved)
    units = {"second": 1, "minute": 60, "hour": 3600, "day": 86400, "week": 604800}
    secs = units.get(str(unit).lower(), 86400)
    if dialect == "clickhouse":
        elapsed = f"(toUnixTimestamp(MAX({expr})) - toUnixTimestamp(MIN({expr})))"
        count_expr = "count()"
    elif dialect == "postgres":
        elapsed = f"EXTRACT(EPOCH FROM (MAX({expr}) - MIN({expr})))"
        count_expr = "COUNT(*)"
    else:
        elapsed = f"(epoch(CAST(MAX({expr}) AS TIMESTAMP)) - epoch(CAST(MIN({expr}) AS TIMESTAMP)))"
        count_expr = "COUNT(*)"
    group_select = ", ".join(col_ref(relation, group) for group in groups)
    group_by = group_select
    sql = (
        f'SELECT {group_select}, {count_expr} AS {q(dialect, "cnt")}, '
        f'CASE WHEN MAX({expr}) = MIN({expr}) THEN 0.0 '
        f"ELSE {count_expr} / (({elapsed}) / {secs}) END AS {q(dialect, 'event_rate')} "
        f'FROM ({relation.sql}) AS "_src" WHERE {expr} IS NOT NULL '
        f"GROUP BY {group_by} ORDER BY {group_by}"
    )
    return Relation(
        finalize_sql(sql),
        columns=tuple(groups) + ("cnt", "event_rate"),
        dialect=dialect,
    )
