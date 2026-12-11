"""Normalize JSON-like table payloads directly to Arrow tables.

Accepted shapes mirror common JSON export formats:

- column mapping ``{name: [values...]}``
- row-labelled columns ``{name: {row: value}}``
- records ``[{name: value, ...}, ...]``
- split table ``{"columns": [...], "data": [[...], ...]}``

No pandas: values become Arrow arrays directly, matching the existing bulk
insert path shared by DuckDB, PostgreSQL, and ClickHouse.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import pyarrow as pa

from memframe.exceptions import ConfigurationError

_SPLIT_KEYS = {"columns", "data"}


def json_to_arrow(data: Any, *, columns: Any = None) -> pa.Table:
    """Build an Arrow table from a JSON-like payload or raise ConfigurationError."""
    names, values = _columnar(data)
    names, values = _select_columns(names, values, columns)
    arrays = [_to_array(column) for column in values]
    return pa.Table.from_arrays(arrays, names=names)


def select_arrow_columns(table: pa.Table, columns: Any) -> pa.Table:
    """Select/order Arrow columns, padding missing names with null arrays."""
    requested = _requested_columns(columns)
    index = {name: i for i, name in enumerate(table.column_names)}
    arrays = []
    for name in requested:
        if name in index:
            arrays.append(table.column(index[name]))
        else:
            arrays.append(pa.nulls(table.num_rows))
    return pa.Table.from_arrays(arrays, names=requested)


def _columnar(data: Any):
    if isinstance(data, Mapping):
        if _is_split_table(data):
            return _from_split_table(data)
        return _from_column_mapping(data)
    if isinstance(data, (list, tuple)):
        return _from_records(data)
    raise ConfigurationError(
        "upload_json expects a dict, an OrderedDict, or a list of record "
        f"dicts; got {type(data).__name__}"
    )


def _from_column_mapping(data: Mapping):
    names = [str(name) for name in data.keys()]
    values = list(data.values())
    if not values:
        raise ConfigurationError("upload_json needs non-empty tabular data")

    if all(isinstance(value, Mapping) for value in values):
        keys = []
        seen = set()
        for value in values:
            for key in value.keys():
                if key not in seen:
                    seen.add(key)
                    keys.append(key)
        columns = [[value.get(key) for key in keys] for value in values]
    elif all(isinstance(value, (list, tuple)) for value in values):
        lengths = {len(value) for value in values}
        if len(lengths) != 1:
            raise ConfigurationError(
                "upload_json columns must all have the same number of values"
            )
        columns = [list(value) for value in values]
    else:
        raise ConfigurationError(
            "upload_json column values must be lists/tuples or {row: value} mappings"
        )

    if not columns[0]:
        raise ConfigurationError("upload_json needs non-empty tabular data")
    return names, columns


def _from_records(data):
    if not data or not all(isinstance(row, Mapping) for row in data):
        raise ConfigurationError(
            "upload_json list input must be a non-empty list of record dicts"
        )
    keys = []
    seen = set()
    for row in data:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                keys.append(key)
    names = [str(key) for key in keys]
    columns = [[row.get(key) for row in data] for key in keys]
    return names, columns


def _from_split_table(data: Mapping):
    names = [str(col) for col in data["columns"]]
    rows = list(data["data"])
    if not names or not rows:
        raise ConfigurationError("upload_json needs non-empty tabular data")
    for index, row in enumerate(rows):
        if not isinstance(row, (list, tuple)):
            raise ConfigurationError(
                f"upload_json split row {index} must be a list or tuple"
            )
        if len(row) != len(names):
            raise ConfigurationError(
                f"upload_json split row {index} has {len(row)} values; "
                f"expected {len(names)}"
            )
    columns = [[row[index] for row in rows] for index in range(len(names))]
    return names, columns


def _is_split_table(data: Mapping) -> bool:
    if set(data.keys()) != _SPLIT_KEYS:
        return False
    columns, rows = data["columns"], data["data"]
    if not isinstance(columns, (list, tuple)) or not isinstance(rows, (list, tuple)):
        return False
    if not all(isinstance(col, str) for col in columns):
        return False
    return all(isinstance(row, (list, tuple)) for row in rows)


def _select_columns(names, values, columns):
    if columns is None:
        return names, values
    requested = _requested_columns(columns)
    index = {name: i for i, name in enumerate(names)}
    row_count = len(values[0]) if values else 0
    out_names = []
    out_values = []
    for name in requested:
        out_names.append(name)
        if name in index:
            out_values.append(values[index[name]])
        else:
            out_values.append([None] * row_count)
    return out_names, out_values


def _requested_columns(columns) -> list[str]:
    requested = list(dict.fromkeys(str(name) for name in columns))
    if not requested:
        raise ConfigurationError("upload_json needs at least one column")
    return requested


def _to_array(values: list[Any]) -> pa.Array:
    cleaned = [_json_cell(value) for value in values]
    try:
        return pa.array(cleaned)
    except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError, ValueError):
        # Mirror the pandas path's mixed-type fallback: store as text, then let
        # the post-insert sample re-infer real types.
        return pa.array(
            [None if value is None else str(value) for value in values],
            type=pa.string(),
        )


def _json_cell(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple, set)):
        return json.dumps(value, default=str)
    return value
