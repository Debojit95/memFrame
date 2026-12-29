"""Compile row-level cleaning operations to standalone SQL."""

from __future__ import annotations

from typing import Any, List, Optional, Union

from memframe.core.indexing import MF_IDX, visible_columns
from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.cleaning.base import (
    col_ref,
    q,
    resolve_column,
    row_order,
)
from memframe.sqlbuilder.query import (
    Relation,
    filter_relation,
    select_columns,
    select_expressions,
    with_generated_column,
)
from memframe.sqlbuilder.render import finalize_sql


def _visible(relation: Relation) -> List[str]:
    return [str(c) for c in visible_columns(relation.columns)]


def _row_filter(state: dispatch.CompileState, where: str) -> Relation:
    relation = state.relation
    return filter_relation(
        relation, where, order_by=row_order(relation)
    )


@dispatch.register_operation("dropna")
async def compile_dropna(
    state,
    axis: Union[int, str] = 0,
    how: str = "any",
    thresh: Optional[int] = None,
) -> Relation:
    relation = state.relation
    if axis in (1, "columns"):
        raise OperationError(
            "dropna(axis=1) is not supported in sql_builder mode yet"
        )
    if axis not in (0, "index"):
        raise OperationError(f"Invalid axis: {axis!r}")
    columns = _visible(relation)
    if not columns:
        raise OperationError("No visible columns available")
    exprs = []
    for column in columns:
        ref = col_ref(relation, column)
        exprs.append(f"({ref} IS NOT NULL AND {ref} = {ref})")
    if thresh is not None:
        if isinstance(thresh, bool) or not isinstance(thresh, int) or thresh < 1:
            raise OperationError(
                "thresh must be a positive integer in sql_builder mode"
            )
        count_expr = " + ".join(
            f"CASE WHEN {expr} THEN 1 ELSE 0 END" for expr in exprs
        )
        where = f"({count_expr}) >= {thresh}"
    else:
        how_key = str(how).lower()
        if how_key == "any":
            where = " AND ".join(exprs)
        elif how_key == "all":
            where = " OR ".join(exprs)
        else:
            raise OperationError("Invalid 'how'; use 'any' or 'all'")
    return _row_filter(state, where)


@dispatch.register_operation("drop")
async def compile_drop(
    state,
    axis: Union[int, str] = 0,
    index: Optional[List[int]] = None,
    columns: Optional[List[str]] = None,
) -> Relation:
    relation = state.relation
    dialect = relation.dialect
    if axis in (1, "columns"):
        if not columns:
            raise OperationError("columns must be provided when axis=1")
        drop_set = {resolve_column(relation, c) for c in columns}
        remaining = [c for c in _visible(relation) if c not in drop_set]
        if not remaining:
            raise OperationError("Cannot drop all columns")
        return select_columns(relation, remaining, order_by=row_order(relation))
    if axis not in (0, "index"):
        raise OperationError("Invalid axis; use 0 or 1")
    if not index:
        raise OperationError("index must be provided when axis=0")
    positions = []
    for item in index:
        if isinstance(item, bool) or not isinstance(item, int):
            raise OperationError("index positions must be integers")
        positions.append(str(item))
    cols = _visible(relation)
    if not cols:
        raise OperationError("No visible columns available")
    select = ", ".join(
        f"{q(dialect, '_drop')}.{q(dialect, c)}" for c in cols
    )
    source_cols = ", ".join(
        f"{col_ref(relation, c)} AS {q(dialect, c)}" for c in relation.columns
    )
    inner = (
        f"SELECT {source_cols}, ROW_NUMBER() OVER () - 1 AS \"_drop_rn\" "
        f"FROM ({relation.sql}) AS {q(dialect, '_src')}"
    )
    sql = (
        f"SELECT {select} FROM ({inner}) AS {q(dialect, '_drop')} "
        f"WHERE \"_drop_rn\" NOT IN ({', '.join(positions)})"
    )
    return Relation(finalize_sql(sql), columns=tuple(cols), dialect=dialect)


@dispatch.register_operation("isna")
async def compile_isna(state) -> Relation:
    relation = state.relation
    cols = _visible(relation)
    if not cols:
        raise OperationError("No visible columns available")
    dialect = relation.dialect
    items = [
        f"{col_ref(relation, col)} IS NULL AS {q(dialect, col)}"
        for col in cols
    ]
    return select_expressions(
        relation, items, columns=cols, order_by=row_order(relation)
    )


@dispatch.register_operation("notna")
async def compile_notna(state) -> Relation:
    relation = state.relation
    cols = _visible(relation)
    if not cols:
        raise OperationError("No visible columns available")
    dialect = relation.dialect
    items = [
        f"{col_ref(relation, col)} IS NOT NULL AS {q(dialect, col)}"
        for col in cols
    ]
    return select_expressions(
        relation, items, columns=cols, order_by=row_order(relation)
    )


def _keep_mode(keep: Any) -> str:
    if keep is False:
        return "none"
    if keep in ("first", "last"):
        return str(keep)
    raise OperationError("Invalid 'keep'; use 'first', 'last', or False")


def _subset_columns(relation: Relation, subset: Any) -> List[str]:
    if subset is None or subset == []:
        return _visible(relation)
    requested = [subset] if isinstance(subset, str) else list(subset)
    if not requested:
        return _visible(relation)
    return [resolve_column(relation, c) for c in requested]


@dispatch.register_operation("drop_duplicates")
async def compile_drop_duplicates(
    state,
    subset: Optional[List[str]] = None,
    keep: Union[str, bool] = "first",
) -> Relation:
    relation = state.relation
    dialect = relation.dialect
    cols = _visible(relation)
    if not cols:
        raise OperationError("No visible columns available")
    partition_cols = _subset_columns(relation, subset)
    keep_key = _keep_mode(keep)
    order = col_ref(relation, MF_IDX) if MF_IDX in relation.columns else None
    partition = ", ".join(q(dialect, c) for c in partition_cols)
    order_sql = f" ORDER BY {order} " if order else ""
    if keep_key == "first":
        ranking = f"ROW_NUMBER() OVER (PARTITION BY {partition}{order_sql}ASC)"
    elif keep_key == "last":
        ranking = f"ROW_NUMBER() OVER (PARTITION BY {partition}{order_sql}DESC)"
    else:
        ranking = f"COUNT(*) OVER (PARTITION BY {partition})"
    inner_select = ", ".join(
        f"{col_ref(relation, c)} AS {q(dialect, c)}" for c in relation.columns
    )
    inner = (
        f"SELECT {inner_select}, {ranking} AS \"_dup_rn\" "
        f"FROM ({relation.sql}) AS {q(dialect, '_src')}"
    )
    select = ", ".join(f"{q(dialect, '_d')}.{q(dialect, c)}" for c in cols)
    condition = (
        '"_dup_rn" = 1'
        if keep_key != "none"
        else '"_dup_rn" = 1'
    )
    sql = (
        f"SELECT {select} FROM ({inner}) AS {q(dialect, '_d')} "
        f"WHERE {condition}"
    )
    return Relation(finalize_sql(sql), columns=tuple(cols), dialect=dialect)


@dispatch.register_operation("duplicated")
async def compile_duplicated(
    state,
    subset: Any = None,
    keep: Union[str, bool] = "first",
) -> Relation:
    relation = state.relation
    dialect = relation.dialect
    partition_cols = _subset_columns(relation, subset)
    keep_key = _keep_mode(keep)
    order = col_ref(relation, MF_IDX) if MF_IDX in relation.columns else None
    partition = ", ".join(q(dialect, c) for c in partition_cols)
    if keep_key == "none":
        mask = f"(COUNT(*) OVER (PARTITION BY {partition}) > 1)"
    else:
        direction = "ASC" if keep_key == "first" else "DESC"
        order_sql = f" ORDER BY {order} {direction}" if order else f" ORDER BY 1 {direction}"
        mask = (
            f"(ROW_NUMBER() OVER (PARTITION BY {partition}{order_sql}) > 1)"
        )
    return with_generated_column(relation, mask, "duplicated")
