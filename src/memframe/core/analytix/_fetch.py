"""Shared result-table fetch helper (renderer-neutral, no pandas)."""

from __future__ import annotations

from typing import Any

from memframe.core.table import TableData


async def fetch_table(db, sql: str, *args) -> TableData:
    """Fetch rows as a renderer-neutral TableData."""
    method = getattr(db, "fetch_table", None)
    if method is not None:
        return await method(sql, *args)
    rows = await db.fetch(sql, *args)
    if not rows:
        return TableData.empty_table([])
    if isinstance(rows[0], dict):
        return TableData.from_records(rows, columns=list(rows[0].keys()))
    return TableData.from_records(rows)


async def fetch_df(db, sql: str, *args):
    """Compatibility helper returning a pandas DataFrame; avoid in inline paths."""
    return (await fetch_table(db, sql, *args)).to_pandas()


def sample_column_values(table, column: Any = None) -> list[Any]:
    """Column values for dtype detection, mapping empty strings to missing."""
    if column is not None and str(column) in table.columns:
        values = table.column(column)
    elif table.column_count:
        values = table.column(0)
    else:
        values = []
    return [None if value == "" else value for value in values]
