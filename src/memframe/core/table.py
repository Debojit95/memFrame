"""Renderer-neutral table payload shared by operations and cache.

`TableData` is the canonical in-memory table form. It wraps an Arrow table plus
optional index metadata so renderers and cache layers can work without assuming
pandas objects. Conversion to pandas/polars happens only in the renderer
adapter layer.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import json
from typing import Any, Optional

import pyarrow as pa


def _array(values: list[Any]) -> pa.Array:
    try:
        return pa.array(values)
    except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError, ValueError):
        return pa.array(
            [None if value is None else str(value) for value in values],
            type=pa.string(),
        )


def _normalize_index(
    index: Optional[Iterable[Any]],
    index_names: Optional[Iterable[Optional[str]]],
    *,
    row_count: int,
) -> tuple[Optional[tuple[tuple[Any, ...], ...]], tuple[Optional[str], ...]]:
    if index is None:
        return None, ()
    rows = []
    for item in index:
        if isinstance(item, tuple):
            rows.append(item)
        else:
            rows.append((item,))
    if not rows:
        return (), ()
    if row_count and len(rows) != row_count:
        raise ValueError(
            f"index has {len(rows)} rows; expected {row_count}"
        )
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("index rows must all have the same number of levels")
    names = tuple(index_names) if index_names is not None else ()
    if names and len(names) != width:
        raise ValueError(
            f"index_names has {len(names)} names; expected {width}"
        )
    if not names:
        names = tuple(None for _ in range(width))
    return tuple(rows), names


class TableData:
    """Canonical renderer-neutral table (Arrow columns + optional index)."""

    __slots__ = ("_arrow", "_index", "_index_names")

    def __init__(
        self,
        arrow: pa.Table,
        *,
        index: Optional[Iterable[Any]] = None,
        index_names: Optional[Iterable[Optional[str]]] = None,
    ):
        if not isinstance(arrow, pa.Table):
            raise TypeError(f"arrow must be a pyarrow.Table; got {type(arrow)!r}")
        index_rows, names = _normalize_index(
            index, index_names, row_count=arrow.num_rows
        )
        self._arrow = arrow
        self._index = index_rows
        self._index_names = names

    @classmethod
    def empty_table(cls, columns: Sequence[Any]) -> "TableData":
        names = [str(c) for c in columns]
        arrays = [pa.nulls(0) for _ in names]
        return cls(pa.Table.from_arrays(arrays, names=names))

    @classmethod
    def from_arrow(
        cls,
        table: pa.Table,
        *,
        index: Optional[Iterable[Any]] = None,
        index_names: Optional[Iterable[Optional[str]]] = None,
    ) -> "TableData":
        return cls(table, index=index, index_names=index_names)

    @classmethod
    def from_columns(
        cls,
        columns: Any,
        data: Optional[Any] = None,
        *,
        index: Optional[Iterable[Any]] = None,
        index_names: Optional[Iterable[Optional[str]]] = None,
    ) -> "TableData":
        if data is None and isinstance(columns, Mapping):
            names = [str(name) for name in columns.keys()]
            values = list(columns.values())
        elif data is None:
            raise TypeError("from_columns expects a mapping or (columns, data)")
        elif isinstance(data, Mapping):
            names = [str(name) for name in columns]
            values = []
            for name in columns:
                if name in data:
                    values.append(data[name])
                elif str(name) in data:
                    values.append(data[str(name)])
                else:
                    raise KeyError(name)
        else:
            names = [str(name) for name in columns]
            values = list(data)
            if len(values) != len(names):
                raise ValueError(
                    f"from_columns got {len(values)} data columns; "
                    f"expected {len(names)}"
                )
        arrays = [_array(list(values[i])) for i in range(len(values))]
        if not arrays:
            table = pa.table({})
        else:
            lengths = {len(array) for array in arrays}
            if len(lengths) > 1:
                raise ValueError("all columns must have the same number of rows")
            table = pa.Table.from_arrays(arrays, names=names)
        return cls(table, index=index, index_names=index_names)

    @classmethod
    def from_records(
        cls,
        records: Iterable[Any],
        columns: Optional[Sequence[Any]] = None,
        *,
        index: Optional[Iterable[Any]] = None,
        index_names: Optional[Iterable[Optional[str]]] = None,
    ) -> "TableData":
        rows = list(records)
        if columns is None:
            if not rows:
                columns = []
            elif isinstance(rows[0], Mapping):
                names = []
                seen = set()
                for row in rows:
                    if isinstance(row, Mapping):
                        for key in row.keys():
                            if key not in seen:
                                seen.add(key)
                                names.append(key)
                columns = names
            else:
                raise TypeError("columns is required for non-mapping records")
        names = [str(c) for c in columns]
        if not rows:
            return cls.empty_table(names)
        values: list[list[Any]] = [[] for _ in names]
        for row in rows:
            if isinstance(row, Mapping):
                for i, original in enumerate(columns):
                    values[i].append(row.get(original))
            else:
                row_values = list(row)
                if len(row_values) != len(names):
                    raise ValueError(
                        f"record has {len(row_values)} values; expected {len(names)}"
                    )
                for i, value in enumerate(row_values):
                    values[i].append(value)
        arrays = [_array(column_values) for column_values in values]
        table = pa.Table.from_arrays(arrays, names=names)
        return cls(table, index=index, index_names=index_names)

    @classmethod
    def from_pandas(cls, frame: Any) -> "TableData":
        """Build a neutral table from a pandas DataFrame (transition adapter)."""
        import pandas as pd

        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"expected pandas.DataFrame; got {type(frame)!r}")
        names = [str(c) for c in frame.columns]
        values = [frame.iloc[:, i].tolist() for i in range(len(names))]
        index_rows = None
        index_names: tuple[Optional[str], ...] = ()
        if isinstance(frame.index, pd.MultiIndex):
            index_rows = [tuple(row) for row in frame.index.tolist()]
            index_names = tuple(
                None if name is None else str(name) for name in frame.index.names
            )
        else:
            index_rows = [(value,) for value in frame.index.tolist()]
            index_names = (
                None if frame.index.name is None else str(frame.index.name),
            )
        table = pa.Table.from_arrays(
            [_array(column_values) for column_values in values], names=names
        )
        return cls(table, index=index_rows, index_names=index_names)

    @property
    def arrow(self) -> pa.Table:
        return self._arrow

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(self._arrow.column_names)

    @property
    def index(self) -> Optional[tuple[tuple[Any, ...], ...]]:
        return self._index

    @property
    def index_names(self) -> tuple[Optional[str], ...]:
        return self._index_names

    @property
    def row_count(self) -> int:
        return self._arrow.num_rows

    @property
    def column_count(self) -> int:
        return self._arrow.num_columns

    @property
    def shape(self) -> tuple[int, int]:
        return (self.row_count, self.column_count)

    @property
    def schema(self) -> pa.Schema:
        return self._arrow.schema

    @property
    def empty(self) -> bool:
        return self.row_count == 0 or self.column_count == 0

    def __len__(self) -> int:
        return self.row_count

    @property
    def rows(self) -> tuple[tuple[Any, ...], ...]:
        if not self.column_count:
            return ()
        columns = [
            self._arrow.column(i).to_pylist()
            for i in range(self.column_count)
        ]
        return tuple(zip(*columns))

    def column(self, name: Any) -> list[Any]:
        if isinstance(name, int):
            return self._arrow.column(name).to_pylist()
        return self._arrow.column(str(name)).to_pylist()

    def __getitem__(self, name: Any) -> list[Any]:
        return self.column(name)

    def with_column(self, name: Any, values: Iterable[Any]) -> "TableData":
        values_list = list(values)
        if len(values_list) != self.row_count:
            raise ValueError(
                f"column has {len(values_list)} values; expected {self.row_count}"
            )
        column_name = str(name)
        array = _array(values_list)
        if column_name in self.columns:
            idx = self.columns.index(column_name)
            table = self._arrow.set_column(idx, column_name, array)
        else:
            table = self._arrow.append_column(column_name, array)
        return TableData(
            table,
            index=self._index,
            index_names=self._index_names or None,
        )

    def head(self, n: int = 5) -> "TableData":
        return self.slice(0, max(0, int(n)))

    def tail(self, n: int = 5) -> "TableData":
        n = max(0, int(n))
        return self.slice(max(0, self.row_count - n), self.row_count)

    def slice(self, start: int, stop: int) -> "TableData":
        index = self._index[start:stop] if self._index is not None else None
        return TableData(
            self._arrow.slice(start, max(0, stop - start)),
            index=index,
            index_names=self._index_names or None,
        )

    def select(self, columns: Sequence[Any]) -> "TableData":
        names = [str(c) for c in columns]
        return TableData(
            self._arrow.select(names),
            index=self._index,
            index_names=self._index_names or None,
        )

    def set_index(self, column: Any) -> "TableData":
        name = str(column)
        if name not in self.columns:
            raise KeyError(name)
        values = self.column(name)
        table = self.drop_columns([name]).arrow
        return TableData(
            table,
            index=[(value,) for value in values],
            index_names=(name,),
        )

    def drop_columns(self, columns: Iterable[Any]) -> "TableData":
        drop = {str(c) for c in columns}
        keep = [
            index
            for index, name in enumerate(self.columns)
            if name not in drop
        ]
        if len(keep) == len(self.columns):
            return self
        return TableData(
            self._arrow.select(keep),
            index=self._index,
            index_names=self._index_names or None,
        )

    def take(self, indices: Sequence[int]) -> "TableData":
        positions = [int(i) for i in indices]
        table = self._arrow.take(pa.array(positions, type=pa.int64()))
        index = (
            tuple(self._index[p] for p in positions)
            if self._index is not None
            else None
        )
        return TableData(
            table,
            index=index,
            index_names=self._index_names or None,
        )

    def sort_by(self, column: Any, *, reverse: bool = False) -> "TableData":
        name = str(column)
        if name not in self.columns:
            raise KeyError(name)
        values = self.column(name)
        positions = sorted(
            range(len(values)),
            key=lambda i: (values[i] is None, values[i]),
            reverse=reverse,
        )
        return self.take(positions)

    def rename_columns(self, mapping: Mapping[Any, Any]) -> "TableData":
        names = [str(mapping.get(name, name)) for name in self.columns]
        return TableData(
            self._arrow.rename_columns(names),
            index=self._index,
            index_names=self._index_names or None,
        )

    def to_records(
        self,
        *,
        limit: Optional[int] = None,
        max_cols: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        table = self._arrow
        if limit is not None:
            table = table.slice(0, max(0, int(limit)))
        if max_cols is not None and table.num_columns > max_cols:
            table = table.select(list(range(max(0, int(max_cols)))))
        return table.to_pylist()

    def to_pydict(self) -> dict[str, list[Any]]:
        return {
            name: self._arrow.column(index).to_pylist()
            for index, name in enumerate(self.columns)
        }

    def to_arrow(self) -> pa.Table:
        return self._arrow

    def to_bytes(self) -> bytes:
        """Serialize to Arrow IPC bytes, embedding index metadata if present."""
        table = self._arrow
        if self._index is not None:
            existing = set(table.column_names)
            index_columns: list[str] = []
            for level, level_values in enumerate(zip(*self._index)):
                name = f"__mf_index_{level}__"
                while name in existing or name in index_columns:
                    name = f"_{name}"
                index_columns.append(name)
                table = table.append_column(name, _array(list(level_values)))
            metadata = {
                "columns": index_columns,
                "names": list(self._index_names),
            }
            schema_metadata = dict(table.schema.metadata or {})
            schema_metadata[b"memframe.index"] = json.dumps(metadata).encode()
            table = table.replace_schema_metadata(schema_metadata)
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
        return sink.getvalue().to_pybytes()

    @classmethod
    def from_bytes(cls, data: bytes) -> "TableData":
        """Restore a TableData serialized with :meth:`to_bytes`."""
        reader = pa.ipc.open_stream(pa.py_buffer(bytes(data)))
        table = reader.read_all()
        metadata = table.schema.metadata or {}
        raw_index = metadata.get(b"memframe.index")
        if raw_index is None:
            return cls(table)
        info = json.loads(raw_index.decode())
        index_columns = list(info.get("columns") or [])
        index_names = tuple(info.get("names") or ())
        data_columns = [c for c in table.column_names if c not in index_columns]
        data_table = table.select(data_columns)
        schema_metadata = dict(data_table.schema.metadata or {})
        schema_metadata.pop(b"memframe.index", None)
        data_table = data_table.replace_schema_metadata(schema_metadata or None)
        if not index_columns:
            return cls(data_table, index_names=index_names)
        arrays = [table.column(name).to_pylist() for name in index_columns]
        index_rows = tuple(zip(*arrays))
        return cls(
            data_table,
            index=index_rows,
            index_names=index_names or None,
        )

    def to_pandas(self) -> Any:
        import pandas as pd

        frame = self._arrow.to_pandas()
        for col in frame.columns:
            try:
                if not pd.api.types.is_datetime64_any_dtype(frame[col]):
                    continue
                series = frame[col]
                if getattr(series.dt, "tz", None) is not None:
                    series = series.dt.tz_convert("UTC").dt.tz_localize(None)
                frame[col] = series.astype("datetime64[ns]")
            except Exception:
                pass
        if self._index is not None:
            if len(self._index_names) > 1:
                frame.index = pd.MultiIndex.from_tuples(
                    list(self._index), names=list(self._index_names)
                )
            else:
                name = self._index_names[0] if self._index_names else None
                frame.index = pd.Index([row[0] for row in self._index], name=name)
        return frame

    def to_polars(self) -> Any:
        import polars as pl

        return pl.from_arrow(self._arrow)
