"""Relation and CTE query primitives for SQL compilation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Sequence, Tuple, Union

from memframe.core.indexing import assert_user_column, visible_columns
from memframe.exceptions import OperationError
from memframe.sqlbuilder.render import (
    finalize_sql,
    normalize_dialect,
    quote_identifier,
)

ColumnsArg = Union[str, Iterable[str]]
OrderArg = Union[str, Sequence[str]]


def _normalize_columns(columns: Optional[ColumnsArg]) -> Tuple[str, ...]:
    if columns is None:
        return ()
    if isinstance(columns, str):
        return (columns,)
    return tuple(str(column) for column in columns)


def _normalize_order(order_by: Optional[OrderArg]) -> Optional[str]:
    if order_by is None:
        return None
    if isinstance(order_by, str):
        items = [order_by]
    else:
        items = [str(item) for item in order_by]
    if not items or any(not item.strip() for item in items):
        raise ValueError("order_by must contain non-empty SQL expressions")
    return ", ".join(items)


def _validate_non_negative(value: Any, name: str) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a non-negative integer")
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


@dataclass(frozen=True)
class Relation:
    """A complete SELECT statement with known output columns and dialect."""

    sql: str
    columns: Tuple[str, ...] = ()
    dialect: str = "duckdb"

    def __post_init__(self) -> None:
        object.__setattr__(self, "sql", finalize_sql(self.sql))
        object.__setattr__(
            self, "columns", tuple(str(column) for column in self.columns)
        )
        object.__setattr__(self, "dialect", normalize_dialect(self.dialect))

    @property
    def visible_columns(self) -> Tuple[str, ...]:
        return tuple(visible_columns(self.columns))

    def subquery(self, alias: str = "_src") -> str:
        if not isinstance(alias, str) or not alias:
            raise ValueError("Subquery alias must be a non-empty string")
        return (
            f"({self.sql}) AS "
            f"{quote_identifier(alias, self.dialect)}"
        )

    def qualified_column(
        self, column: str, alias: Optional[str] = None
    ) -> str:
        quoted = quote_identifier(column, self.dialect)
        if alias is None:
            return quoted
        return f"{quote_identifier(alias, self.dialect)}.{quoted}"


def from_table(
    qualified_table: str,
    columns: Optional[ColumnsArg] = None,
    dialect: Any = "duckdb",
) -> Relation:
    """Build a base relation selecting known columns from a table."""
    resolved = normalize_dialect(dialect)
    column_tuple = _normalize_columns(columns)
    if column_tuple:
        select_list = ", ".join(
            quote_identifier(column, resolved) for column in column_tuple
        )
    else:
        select_list = "*"
    sql = f"SELECT {select_list} FROM {qualified_table}"
    return Relation(sql=sql, columns=column_tuple, dialect=resolved)


def from_sql(
    sql: str,
    columns: Optional[ColumnsArg] = None,
    dialect: Any = "duckdb",
) -> Relation:
    """Wrap an existing SELECT statement as a relation."""
    return Relation(
        sql=sql,
        columns=_normalize_columns(columns),
        dialect=normalize_dialect(dialect),
    )


def _select_from_relation(
    relation: Relation,
    select_sql: str,
    columns: Tuple[str, ...],
    *,
    where: Optional[str] = None,
    order_by: Optional[OrderArg] = None,
    limit: Optional[int] = None,
    offset: Optional[int] = None,
    distinct: bool = False,
    alias: str = "_src",
) -> Relation:
    normalized_limit = _validate_non_negative(limit, "limit")
    normalized_offset = _validate_non_negative(offset, "offset")
    if normalized_offset is not None and normalized_limit is None:
        raise ValueError("offset requires limit")

    parts = ["SELECT"]
    if distinct:
        parts.append("DISTINCT")
    parts.append(select_sql)
    parts.append("FROM")
    parts.append(relation.subquery(alias))

    if where is not None:
        if not isinstance(where, str) or not where.strip():
            raise ValueError("where must be a non-empty SQL condition")
        parts.extend(["WHERE", where.strip()])

    rendered_order = _normalize_order(order_by)
    if rendered_order:
        parts.extend(["ORDER BY", rendered_order])
    if normalized_limit is not None:
        parts.extend(["LIMIT", str(normalized_limit)])
    if normalized_offset is not None:
        parts.extend(["OFFSET", str(normalized_offset)])

    sql = finalize_sql(" ".join(parts))
    return Relation(sql=sql, columns=columns, dialect=relation.dialect)


def select_columns(
    relation: Relation,
    columns: ColumnsArg,
    *,
    where: Optional[str] = None,
    order_by: Optional[OrderArg] = None,
    limit: Optional[int] = None,
    offset: Optional[int] = None,
    distinct: bool = False,
    alias: str = "_src",
) -> Relation:
    """Project named columns from a relation."""
    selected = _normalize_columns(columns)
    if not selected:
        raise OperationError("No columns selected")
    if relation.columns:
        missing = [
            column for column in selected if column not in relation.columns
        ]
        if missing:
            raise OperationError(
                f"Column(s) not present in relation: {', '.join(missing)}"
            )
    select_sql = ", ".join(
        quote_identifier(column, relation.dialect) for column in selected
    )
    return _select_from_relation(
        relation,
        select_sql,
        selected,
        where=where,
        order_by=order_by,
        limit=limit,
        offset=offset,
        distinct=distinct,
        alias=alias,
    )


def select_expressions(
    relation: Relation,
    expressions: Union[str, Sequence[str]],
    *,
    columns: Optional[ColumnsArg] = None,
    where: Optional[str] = None,
    order_by: Optional[OrderArg] = None,
    limit: Optional[int] = None,
    offset: Optional[int] = None,
    distinct: bool = False,
    alias: str = "_src",
) -> Relation:
    """Project raw SQL expressions (including aliases) from a relation."""
    if isinstance(expressions, str):
        items = [expressions]
    else:
        items = [str(expression) for expression in expressions]
    if not items or any(not item.strip() for item in items):
        raise ValueError("expressions must contain non-empty SQL items")
    return _select_from_relation(
        relation,
        ", ".join(items),
        _normalize_columns(columns),
        where=where,
        order_by=order_by,
        limit=limit,
        offset=offset,
        distinct=distinct,
        alias=alias,
    )


def filter_relation(
    relation: Relation,
    where: str,
    *,
    order_by: Optional[OrderArg] = None,
    limit: Optional[int] = None,
    offset: Optional[int] = None,
    alias: str = "_src",
) -> Relation:
    """Apply a WHERE condition while keeping the relation's columns."""
    return _select_from_relation(
        relation,
        "*",
        relation.columns,
        where=where,
        order_by=order_by,
        limit=limit,
        offset=offset,
        alias=alias,
    )


def order_relation(
    relation: Relation,
    order_by: OrderArg,
    *,
    limit: Optional[int] = None,
    offset: Optional[int] = None,
    alias: str = "_src",
) -> Relation:
    return _select_from_relation(
        relation,
        "*",
        relation.columns,
        order_by=order_by,
        limit=limit,
        offset=offset,
        alias=alias,
    )


def limit_relation(
    relation: Relation,
    limit: int,
    *,
    offset: Optional[int] = None,
    alias: str = "_src",
) -> Relation:
    return _select_from_relation(
        relation,
        "*",
        relation.columns,
        limit=limit,
        offset=offset,
        alias=alias,
    )


class CTEBuilder:
    """Collect named CTEs and render one WITH ... SELECT statement."""

    def __init__(self, dialect: Any = "duckdb", prefix: str = "_mf_step"):
        if not isinstance(prefix, str) or not prefix:
            raise ValueError("CTE prefix must be a non-empty string")
        self.dialect = normalize_dialect(dialect)
        self.prefix = prefix
        self._entries: List[Tuple[str, str]] = []
        self._used = set()
        self._counter = 0

    @property
    def entries(self) -> Tuple[Tuple[str, str], ...]:
        return tuple(self._entries)

    def _next_name(self) -> str:
        while True:
            candidate = f"{self.prefix}_{self._counter}"
            self._counter += 1
            if candidate not in self._used:
                return candidate

    def add(
        self,
        relation: Union[Relation, str],
        *,
        name: Optional[str] = None,
        columns: Optional[ColumnsArg] = None,
    ) -> Relation:
        """Register a CTE and return a relation reading from that CTE."""
        if isinstance(relation, Relation):
            if relation.dialect != self.dialect:
                raise ValueError(
                    f"CTE dialect mismatch: {relation.dialect!r} != {self.dialect!r}"
                )
            sql = relation.sql
            rel_columns = (
                _normalize_columns(columns)
                if columns is not None
                else relation.columns
            )
        elif isinstance(relation, str):
            sql = finalize_sql(relation)
            rel_columns = _normalize_columns(columns)
        else:
            raise TypeError("CTE source must be a Relation or SQL string")

        if name is None:
            actual_name = self._next_name()
        else:
            if not isinstance(name, str) or not name:
                raise ValueError("CTE name must be a non-empty string")
            if name in self._used:
                raise ValueError(f"Duplicate CTE name: {name!r}")
            actual_name = name
        self._used.add(actual_name)
        self._entries.append((actual_name, sql))
        quoted = quote_identifier(actual_name, self.dialect)
        return Relation(
            sql=f"SELECT * FROM {quoted}",
            columns=rel_columns,
            dialect=self.dialect,
        )

    def render(self, final: Union[Relation, str]) -> str:
        """Render registered CTEs followed by the final query."""
        if isinstance(final, Relation):
            if final.dialect != self.dialect:
                raise ValueError(
                    f"Final query dialect mismatch: "
                    f"{final.dialect!r} != {self.dialect!r}"
                )
            final_sql = final.sql
        elif isinstance(final, str):
            final_sql = finalize_sql(final)
        else:
            raise TypeError("Final query must be a Relation or SQL string")
        if not self._entries:
            return final_sql
        cte_list = ", ".join(
            f"{quote_identifier(name, self.dialect)} AS ({sql})"
            for name, sql in self._entries
        )
        return finalize_sql(f"WITH {cte_list} {final_sql}")


def with_generated_column(
    relation: Relation,
    expression: str,
    name: str,
) -> Relation:
    """Project a relation with a computed column appended or replaced."""
    try:
        assert_user_column(name)
    except ValueError as exc:
        raise OperationError(str(exc)) from exc
    alias = quote_identifier("_src", relation.dialect)
    quoted_name = quote_identifier(name, relation.dialect)
    items: List[str] = []
    output: List[str] = []
    replaced = False
    for column in relation.columns:
        if str(column) == name:
            items.append(f"{expression} AS {quoted_name}")
            output.append(str(column))
            replaced = True
        else:
            items.append(
                f"{alias}.{quote_identifier(column, relation.dialect)}"
            )
            output.append(str(column))
    if not replaced:
        items.append(f"{expression} AS {quoted_name}")
        output.append(name)
    return select_expressions(relation, items, columns=output)


def render_relation(relation: Relation, *, include_hidden: bool = False) -> str:
    """Render final SQL, projecting away hidden columns by default."""
    if include_hidden or not relation.columns:
        return finalize_sql(relation.sql)
    if tuple(relation.columns) == tuple(relation.visible_columns):
        return finalize_sql(relation.sql)
    visible = relation.visible_columns
    if not visible:
        raise OperationError("Relation has no visible columns")
    return finalize_sql(select_columns(relation, visible).sql)
