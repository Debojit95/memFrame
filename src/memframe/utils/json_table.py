"""Normalize JSON-like table payloads into pandas DataFrames.

Accepted shapes mirror common JSON export formats:

- column mapping ``{name: [values...]}``
- row-labelled columns ``{name: {row: value}}``
- records ``[{name: value, ...}, ...]``
- split table ``{"columns": [...], "data": [[...], ...]}``

``OrderedDict`` is supported because it is a ``Mapping``. pandas DataFrames
(and polars DataFrames, from a polars-rendered context snapshot) pass through
to pandas.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from memframe.exceptions import ConfigurationError

_SPLIT_KEYS = {"columns", "data"}


def normalize_json_table(
    data: Any,
    *,
    columns: Any = None,
    dtype: Any = None,
    copy: Any = None,
) -> pd.DataFrame:
    """Build a DataFrame from a JSON-like payload or raise ConfigurationError."""
    try:
        if isinstance(data, pd.DataFrame):
            df = data
        elif _is_polars_table(data):
            df = data.to_pandas()
        elif isinstance(data, Mapping):
            if _is_split_table(data):
                df = _from_split_table(data)
            else:
                df = pd.DataFrame(dict(data))
        elif isinstance(data, (list, tuple)):
            if not data or not all(isinstance(row, Mapping) for row in data):
                raise ConfigurationError(
                    "upload_json list input must be a non-empty list of record dicts"
                )
            df = pd.DataFrame([dict(row) for row in data])
        else:
            raise ConfigurationError(
                "upload_json expects a dict, an OrderedDict, or a list of record "
                f"dicts; got {type(data).__name__}"
            )
    except ConfigurationError:
        raise
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"upload_json could not build a table: {exc}") from exc
    return apply_table_options(df, columns=columns, dtype=dtype, copy=copy)


def apply_table_options(
    df: pd.DataFrame,
    *,
    columns: Any = None,
    dtype: Any = None,
    copy: Any = None,
) -> pd.DataFrame:
    """Apply the pandas-constructor options used by ``MemFrame.DataFrame``."""
    try:
        if columns is not None:
            df = df.reindex(columns=list(columns))
        if dtype is not None:
            df = df.astype(dtype)
        if copy:
            df = df.copy()
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"upload_json could not build a table: {exc}") from exc
    if df.empty or len(df.columns) == 0:
        raise ConfigurationError("upload_json needs non-empty tabular data")
    return df


def _is_split_table(data: Mapping) -> bool:
    if set(data.keys()) != _SPLIT_KEYS:
        return False
    columns, rows = data["columns"], data["data"]
    if not isinstance(columns, (list, tuple)) or not isinstance(rows, (list, tuple)):
        return False
    if not all(isinstance(col, str) for col in columns):
        return False
    return all(isinstance(row, (list, tuple)) for row in rows)


def _from_split_table(data: Mapping) -> pd.DataFrame:
    columns = list(data["columns"])
    rows = list(data["data"])
    for index, row in enumerate(rows):
        if len(row) != len(columns):
            raise ConfigurationError(
                f"upload_json split row {index} has {len(row)} values; "
                f"expected {len(columns)}"
            )
    return pd.DataFrame([list(row) for row in rows], columns=columns)


def _is_polars_table(value: Any) -> bool:
    return (
        not isinstance(value, pd.DataFrame)
        and hasattr(value, "to_pandas")
        and hasattr(value, "schema")
    )
