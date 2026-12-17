"""User-facing table rendering for the public operation boundary.

Only the top-level ``result`` of an operation is affected: table values become
the configured renderer's form, while scalars, lists, dicts, Series and figures
are returned untouched.

Table rendering is renderer-neutral: ``TableData`` (or transitional pandas /
polars tables) goes in, and the selected adapter produces either a plain-text
preview table (``inline``), a pandas DataFrame, or a polars DataFrame.
"""

from __future__ import annotations

import html
import inspect
import math
import numbers
from typing import Any, Optional

import pandas as pd

from memframe.core.table import TableData
from memframe.exceptions import ConfigurationError

RENDERERS = ("inline", "pandas", "polars")

# Match pandas' default display caps. Rendering caps only affect the preview;
# cached/stored data remains untouched.
DEFAULT_MAX_ROWS = 60
DEFAULT_MAX_COLS = 20
DEFAULT_MAX_COLWIDTH = 50


def validate_renderer(name: str) -> str:
    """Return a normalized renderer name or raise ``ConfigurationError``."""
    value = str(name).lower()
    if value not in RENDERERS:
        raise ConfigurationError(
            "renderer must be one of "
            + ", ".join(repr(r) for r in RENDERERS)
            + f"; got {name!r}"
        )
    return value


class InlineTable(str):
    """Plain-text preview table for terminal and Jupyter display.

    The value is the table text itself (a ``str``); it is intentionally not
    DataFrame-compatible. Terminal ``repr``/``str`` print the table directly,
    and ``_repr_html_`` wraps it in a monospace ``<pre>`` for Jupyter.
    """

    def __repr__(self) -> str:
        return str.__str__(self)

    def __str__(self) -> str:
        return str.__str__(self)

    def _repr_html_(self) -> str:
        return (
            '<pre style="font-family: ui-monospace, SFMono-Regular, Menlo, '
            'Consolas, monospace; white-space: pre; margin: 0;">'
            f"{html.escape(str.__str__(self))}</pre>"
        )

    def _repr_pretty_(self, printer: Any, cycle: bool) -> None:
        printer.text(str.__str__(self))


def _is_polars_table(value: Any) -> bool:
    return (
        not isinstance(value, pd.DataFrame)
        and hasattr(value, "to_arrow")
        and hasattr(value, "schema")
    )


def _as_table(value: Any) -> TableData:
    """Return a canonical TableData for supported table inputs."""
    if isinstance(value, TableData):
        return value
    if isinstance(value, pd.DataFrame):
        return TableData.from_pandas(value)
    if _is_polars_table(value):
        return TableData.from_arrow(value.to_arrow())
    raise TypeError(f"unsupported table value: {type(value)!r}")


def _is_numeric_column(values: list[Any]) -> bool:
    seen = False
    for value in values:
        if value is None:
            continue
        seen = True
        if isinstance(value, bool) or not isinstance(value, numbers.Number):
            return False
    return seen


def _format_cell(value: Any, max_colwidth: Optional[int]) -> str:
    if value is None:
        text = ""
    elif isinstance(value, float):
        if math.isnan(value):
            text = "NaN"
        elif math.isinf(value):
            text = "inf" if value > 0 else "-inf"
        else:
            text = str(value)
    else:
        try:
            if value != value:  # numpy/pandas NaN scalars
                text = "NaN"
            else:
                text = str(value)
        except Exception:
            text = str(value)
    text = str(text).replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")
    if max_colwidth and max_colwidth > 0 and len(text) > max_colwidth:
        if max_colwidth <= 3:
            text = text[:max_colwidth]
        else:
            text = text[: max_colwidth - 3] + "..."
    return text


def _display_indexes(
    total: int,
    cap: Optional[int],
) -> tuple[Optional[int], list[Optional[int]]]:
    """Return (ellipsis_position, selected positions) for capped display."""
    if not cap or cap <= 0 or total <= cap:
        return None, list(range(total))
    if cap <= 2:
        return None, list(range(cap))
    left = (cap - 1) // 2
    right = cap - 1 - left
    positions: list[Optional[int]] = list(range(left))
    ellipsis_at = len(positions)
    positions.append(None)
    positions.extend(range(total - right, total))
    return ellipsis_at, positions


def format_text_table(
    value: Any,
    *,
    max_rows: Optional[int] = DEFAULT_MAX_ROWS,
    max_cols: Optional[int] = DEFAULT_MAX_COLS,
    max_colwidth: Optional[int] = DEFAULT_MAX_COLWIDTH,
) -> str:
    """Format a table as an ASCII keyboard-symbol preview table."""
    table = _as_table(value)
    data_headers = [str(c) for c in table.columns]
    data_columns = [table.column(c) for c in table.columns]

    _, data_positions = _display_indexes(len(data_headers), max_cols)
    display_headers: list[str] = []
    display_columns: list[Optional[list[Any]]] = []
    display_numeric: list[bool] = []

    if table.index is not None:
        for level, name in enumerate(table.index_names):
            display_headers.append("" if name is None else str(name))
            display_columns.append([row[level] for row in table.index])
            display_numeric.append(False)

    for position in data_positions:
        if position is None:
            display_headers.append("...")
            display_columns.append(None)
            display_numeric.append(False)
        else:
            display_headers.append(data_headers[position])
            values = data_columns[position]
            display_columns.append(values)
            display_numeric.append(_is_numeric_column(values))

    if not display_headers:
        return "(empty table)"

    _, row_positions = _display_indexes(table.row_count, max_rows)
    display_rows: list[list[str]] = []
    for pos in row_positions:
        if pos is None:
            display_rows.append(["..." for _ in display_headers])
            continue
        row = []
        for column in display_columns:
            row.append("..." if column is None else _format_cell(column[pos], max_colwidth))
        display_rows.append(row)

    # Build display rows, using ellipsis only for selected rows and for
    # omitted rows/columns. Widths account for headers and visible cells.
    widths = []
    for col_idx, header in enumerate(display_headers):
        cells = [header]
        for row in display_rows:
            cells.append(row[col_idx])
        if display_columns[col_idx] is None:
            cells.append("...")
        widths.append(max(len(cell) for cell in cells))

    def _align(text: str, width: int, numeric: bool) -> str:
        return text.rjust(width) if numeric else text.ljust(width)

    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

    def _line(cells: list[str]) -> str:
        padded = [
            " " + _align(cell, widths[i], display_numeric[i]) + " "
            for i, cell in enumerate(cells)
        ]
        return "|" + "|".join(padded) + "|"

    lines = [border, _line(display_headers), border]
    lines.extend(_line(row) for row in display_rows)
    lines.append(border)
    return "\n".join(lines)


def to_polars(value: Any) -> Any:
    """Convert a table value to a polars DataFrame."""
    import polars as pl

    if isinstance(value, TableData):
        return value.to_polars()
    if _is_polars_table(value):
        return value
    if value is None or (
        isinstance(value, pd.DataFrame)
        and (value.empty and len(value.columns) == 0)
    ):
        return pl.DataFrame()
    return pl.from_pandas(value)


def to_pandas(value: Any) -> Any:
    """Convert a table value to a pandas DataFrame."""
    if isinstance(value, pd.DataFrame):
        return value
    return _as_table(value).to_pandas()


def render_table(value: Any, renderer: str) -> Any:
    """Render one table value; non-table values pass through unchanged."""
    is_table = (
        isinstance(value, (TableData, pd.DataFrame)) or _is_polars_table(value)
    )
    if not is_table:
        return value
    if renderer == "inline":
        return InlineTable(format_text_table(value))
    if renderer == "pandas":
        return to_pandas(value)
    if renderer == "polars":
        return to_polars(value)
    return value


def render_iterator(iterator: Any, renderer: str) -> Any:
    """Render each chunk of a sync/async iterator; non-iterators pass through."""
    if inspect.isasyncgen(iterator):
        async def _converted():
            async for chunk in iterator:
                yield render_table(chunk, renderer)

        return _converted()
    if inspect.isgenerator(iterator):
        def _converted_sync():
            for chunk in iterator:
                yield render_table(chunk, renderer)

        return _converted_sync()
    return iterator
