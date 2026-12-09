"""User-facing table rendering for the public operation boundary.

Only the top-level ``result`` of an operation is affected: pandas tables become
the configured renderer's form, while scalars, lists, dicts, Series and figures
are returned untouched.
"""

from __future__ import annotations

import inspect
from typing import Any

import pandas as pd

from memframe.exceptions import ConfigurationError

RENDERERS = ("inline", "pandas", "polars")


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


def require_polars() -> None:
    """Fail fast when ``renderer='polars'`` is requested without polars."""
    _import_polars()


def _import_polars():
    try:
        import polars as pl
    except ImportError as exc:
        raise ConfigurationError(
            "renderer='polars' requires the optional polars dependency; "
            "install it with: pip install 'memframe[polars]'"
        ) from exc
    return pl


def to_polars(df: pd.DataFrame) -> Any:
    """Convert a pandas DataFrame to a polars DataFrame."""
    pl = _import_polars()
    if df is None or (df.empty and len(df.columns) == 0):
        return pl.DataFrame()
    return pl.from_pandas(df)


def render_table(value: Any, renderer: str) -> Any:
    """Render one table value; non-table values pass through unchanged."""
    if renderer != "polars" or not isinstance(value, pd.DataFrame):
        return value
    return to_polars(value)


def render_iterator(iterator: Any, renderer: str) -> Any:
    """Render each chunk of a sync/async iterator; non-iterators pass through."""
    if renderer != "polars":
        return iterator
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
