import asyncio
import base64
import datetime as _dt
import decimal
import hashlib
import inspect
import io
import json
import logging
import math
import time
from contextlib import asynccontextmanager
from functools import wraps
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from memframe.core.indexing import MF_IDX, strip_hidden
from memframe.core.table import TableData
from memframe.core.ingestion.datatype_detector import Backend
from memframe.core.analytix.sql import SQL_CACHE_SCOPE
from memframe.core.analytix._cache_flags import (
    deep_cache_scope,
    force_deep_cache_active,
)
from memframe.exceptions import OperationError

logger = logging.getLogger("memFrame.cache")

# Deep-cache actual payloads must fit into one registry parameter (base64 for
# ClickHouse); beyond this we skip caching instead of buffering huge results.
MAX_ACTUAL_PAYLOAD_BYTES = 64 * 1024 * 1024


class _ActualPayloadTooLarge(Exception):
    """Encoded actual result exceeds the deep-cache payload limit."""


@asynccontextmanager
async def _no_lock():
    yield


class CacheManager:
    """Two-level method-call cache backed by the cache registry.

    Level 1 (default, deep_cache=False): records arg/kwarg signatures only —
    an audit/lineage log; repeat calls re-execute (no table to replay).
    Level 2 (deep, deep_cache=True): persists result DataFrames as typed
    cache tables; repeat calls load the table and skip execution.
    Resolution order: decorator arg -> MemFrame.deep_cache -> False.

    The instance itself is the ``record_call`` decorator:
        @record_call
        @record_call()
        @record_call(deep_cache=True)
    """

    # ── cache key (signature) ──────────────────────────────────────
    @staticmethod
    def _content_hash(o: Any) -> Optional[str]:
        """Full content hash so same-shape frames never collide in signatures.

        Works on table-like objects (pandas DataFrame/Series, NumPy arrays)
        without importing pandas, keeping the cache module renderer-neutral.
        """
        try:
            meta: list[Any] = [type(o).__module__, type(o).__name__]
            if hasattr(o, "columns"):
                meta.append([str(c) for c in o.columns])
            if hasattr(o, "index"):
                meta.append([str(i) for i in o.index])
            if hasattr(o, "name"):
                meta.append(str(o.name))
            if hasattr(o, "tolist"):
                values = o.tolist()
            elif hasattr(o, "to_numpy"):
                values = o.to_numpy().tolist()
            else:
                values = o
            raw = json.dumps([meta, values], default=str, sort_keys=True).encode("utf-8")
            return hashlib.sha256(raw).hexdigest()
        except Exception:
            return None  # ponytail: exotic dtypes fall back to shape-only

    @staticmethod
    def _self_key(instance: Any) -> Any:
        """Opt-in result-affecting instance state (e.g. groupby columns).

        Call arguments omit ``self``; a builder whose state changes the result
        (``GroupBy.group_cols``) implements ``cache_key()`` so two builders
        can't share one entry. Classes without it keep their existing key.
        """
        cache_key = getattr(instance, "cache_key", None)
        if not callable(cache_key):
            return None
        try:
            return cache_key()
        except Exception:
            return None

    @staticmethod
    def _json_default(o: Any) -> Any:
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, TableData):
            return {
                "__table__": list(o.shape),
                "columns": list(o.columns),
                "hash": hashlib.sha256(o.to_bytes()).hexdigest(),
            }
        module = getattr(type(o), "__module__", "")
        if module.startswith("pandas") and type(o).__name__ == "DataFrame":
            return {
                "__dataframe__": list(getattr(o, "shape", ())),
                "columns": [str(c) for c in getattr(o, "columns", [])],
                "hash": CacheManager._content_hash(o),
            }
        if module.startswith("pandas") and type(o).__name__ == "Series":
            return {
                "__series__": list(getattr(o, "shape", ())),
                "name": str(getattr(o, "name", None)),
                "hash": CacheManager._content_hash(o),
            }
        # ponytail: structural key for arg objects (e.g. filter Predicates
        # compile to their SQL+params). The repr fallback below never falsely
        # matches distinct objects (worst case: extra MISSes, never wrong HITs).
        cache_key = getattr(o, "cache_key", None)
        if callable(cache_key):
            try:
                return {"__cache_key__": o.cache_key(), "__type__": type(o).__name__}
            except Exception:
                pass
        try:
            return {"__repr__": repr(o), "__type__": type(o).__name__}
        except Exception:
            return f"<{type(o).__name__}:{id(o)}>"

    def _signature(self, value: Any) -> str:
        return json.dumps(value, sort_keys=True, default=self._json_default)

    # ── actual payloads ────────────────────────────────────────────
    @classmethod
    def _encode_value(cls, value: Any) -> Any:
        """Typed JSON-safe encoding for dict/list/scalar actual results."""
        if value is None or isinstance(value, (bool, str, int)):
            return value
        if isinstance(value, float):
            if math.isfinite(value):
                return value
            return {"__type__": "float", "value": repr(value)}
        if isinstance(value, np.generic):
            return cls._encode_value(value.item())
        if isinstance(value, np.ndarray):
            return {"__type__": "list", "items": [cls._encode_value(v) for v in value.tolist()]}
        if isinstance(value, _dt.datetime):
            return {"__type__": "datetime", "value": value.isoformat()}
        if isinstance(value, _dt.date):
            return {"__type__": "date", "value": value.isoformat()}
        if isinstance(value, _dt.time):
            return {"__type__": "time", "value": value.isoformat()}
        if isinstance(value, _dt.timedelta):
            return {"__type__": "timedelta", "value": value.total_seconds()}
        if isinstance(value, decimal.Decimal):
            return {"__type__": "decimal", "value": str(value)}
        if isinstance(value, (bytes, bytearray, memoryview)):
            return {
                "__type__": "bytes",
                "value": base64.b64encode(bytes(value)).decode("ascii"),
            }
        if isinstance(value, dict):
            return {
                "__type__": "dict",
                "items": [
                    [cls._encode_value(k), cls._encode_value(v)]
                    for k, v in value.items()
                ],
            }
        if isinstance(value, (list, tuple, set)):
            return {
                "__type__": "list",
                "items": [cls._encode_value(v) for v in value],
            }
        try:
            return {"__type__": "repr", "value": repr(value)}
        except Exception:
            return {"__type__": "repr", "value": f"<{type(value).__name__}>"}

    @classmethod
    def _decode_value(cls, node: Any) -> Any:
        if not isinstance(node, dict) or "__type__" not in node:
            return node
        kind = node["__type__"]
        if kind == "float":
            return float(node["value"])
        if kind == "datetime":
            return _dt.datetime.fromisoformat(node["value"])
        if kind == "date":
            return _dt.date.fromisoformat(node["value"])
        if kind == "time":
            return _dt.time.fromisoformat(node["value"])
        if kind == "timedelta":
            return _dt.timedelta(seconds=float(node["value"]))
        if kind == "decimal":
            return decimal.Decimal(node["value"])
        if kind == "bytes":
            return base64.b64decode(node["value"])
        if kind == "dict":
            return {
                cls._decode_value(k): cls._decode_value(v)
                for k, v in node.get("items", [])
            }
        if kind == "list":
            return [cls._decode_value(v) for v in node.get("items", [])]
        return node.get("value")

    @classmethod
    def _encode_actual(cls, value: Any) -> tuple[str, bytes]:
        if not isinstance(value, TableData) and hasattr(value, "columns") and hasattr(value, "to_numpy"):
            # Transitional user-supplied pandas-like result: normalize once to
            # the canonical Arrow payload; cache in inline paths never hits this.
            value = TableData.from_pandas(value)
        if isinstance(value, TableData):
            data = value.to_bytes()
            fmt = "arrow"
        else:
            data = json.dumps(cls._encode_value(value)).encode("utf-8")
            fmt = "json"
        if len(data) > MAX_ACTUAL_PAYLOAD_BYTES:
            raise _ActualPayloadTooLarge(
                f"{len(data)} bytes exceeds {MAX_ACTUAL_PAYLOAD_BYTES}"
            )
        return fmt, data

    @classmethod
    def _decode_actual(cls, fmt: str, data: bytes) -> Any:
        if fmt == "arrow":
            return TableData.from_bytes(data)
        if fmt == "parquet":
            import pyarrow.parquet as pq

            return TableData.from_arrow(pq.read_table(io.BytesIO(data)))
        return cls._decode_value(json.loads(data.decode("utf-8")))

    @staticmethod
    def _payload_for_backend(data: bytes, backend) -> Any:
        if getattr(backend, "backend", None) == Backend.CLICKHOUSE:
            return base64.b64encode(data).decode("ascii")
        return data

    @staticmethod
    def _payload_from_backend(data: Any, backend) -> bytes:
        if isinstance(data, memoryview):
            data = data.tobytes()
        if getattr(backend, "backend", None) == Backend.CLICKHOUSE:
            if isinstance(data, str):
                data = data.encode("ascii")
            return base64.b64decode(data)
        return bytes(data)

    @staticmethod
    def _as_list(value: Any) -> List[Any]:
        if value is None:
            return []
        if isinstance(value, list):
            return value
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            return []

    @staticmethod
    def _quote_col(name: str, backend) -> str:
        safe = str(name).replace('"', '""').replace("`", "``")
        if getattr(backend, "backend", None) == Backend.CLICKHOUSE:
            return f"`{safe}`"
        return f'"{safe}"'

    # ── validity epoch ─────────────────────────────────────────────
    async def _current_epoch(self, backend, data_id: str) -> int:
        try:
            val = await backend.fetchval(
                f"SELECT cache_epoch FROM {backend.csv_registry_table} "
                f"WHERE data_id = {backend.placeholder(1)}",
                data_id,
            )
            return int(val or 0)
        except Exception:
            return 0

    async def _bump_epoch(self, backend, data_id: str) -> int:
        try:
            if getattr(backend, "backend", None) == Backend.CLICKHOUSE:
                await backend.execute(
                    f"ALTER TABLE {backend.csv_registry_table} "
                    f"UPDATE cache_epoch = COALESCE(cache_epoch, 0) + 1 "
                    f"WHERE data_id = {backend.placeholder(1)} "
                    f"SETTINGS mutations_sync = 1",
                    data_id,
                )
            else:
                await backend.execute(
                    f"UPDATE {backend.csv_registry_table} "
                    f"SET cache_epoch = COALESCE(cache_epoch, 0) + 1 "
                    f"WHERE data_id = {backend.placeholder(1)}",
                    data_id,
                )
        except Exception as exc:
            logger.warning("[cache] epoch bump failed for data_id=%s: %s", data_id, exc)
        return await self._current_epoch(backend, data_id)

    async def bump_epoch(self, backend, data_id: str) -> int:
        """Public epoch bump for callers that mutate outside ``record_call``."""
        return await self._bump_epoch(backend, data_id)

    async def fingerprint(self, backend, table: str, schema: str) -> Optional[str]:
        """Public base-table fingerprint used by assignment cache retargeting."""
        return await self._base_fingerprint(backend, table, schema)

    # ── ref results ────────────────────────────────────────────────
    def _ref_columns(self, result: Dict[str, Any]) -> List[str]:
        cols = result.get("result_cols")
        if isinstance(cols, list) and cols:
            return cols
        involved = result.get("involved_cols") or []
        generated = result.get("generated_cols") or result.get("new_columns") or []
        if isinstance(involved, str):
            involved = [involved]
        if isinstance(generated, str):
            generated = [generated]
        ordered: List[str] = []
        for col in list(involved) + list(generated):
            if col not in ordered:
                ordered.append(col)
        return ordered

    @staticmethod
    def _remember_dtypes(result: Dict[str, Any]) -> None:
        """Record result-frame dtypes so cache replay matches the first call."""
        df = result.get("result")
        if df is None or not hasattr(df, "columns") or not len(df):
            return
        try:
            if isinstance(df, TableData):
                result["result_dtypes"] = {
                    str(field.name): str(field.type)
                    for field in df.schema
                }
            elif hasattr(df, "dtypes"):
                result["result_dtypes"] = {
                    str(c): str(dtype) for c, dtype in df.dtypes.items()
                }
        except Exception:
            pass

    def _ref_select_sql(
        self,
        backend,
        schema: str,
        table: str,
        columns: List[str],
        *,
        order_schema: Optional[str] = None,
        order_table: Optional[str] = None,
        order_limit: Optional[int] = None,
        order_kind: Optional[str] = None,
        preview_limit: Optional[int] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
    ) -> str:
        qualified = self._qualify(schema, table, backend)
        cols = ", ".join(self._quote_col(c, backend) for c in columns)
        if order_table:
            qualified_order = self._qualify(
                order_schema or schema, order_table, backend
            )
            src_cols = ", ".join(
                f"s.{self._quote_col(c, backend)}" for c in columns
            )
            order_limit_now = order_limit or None
            if preview_limit:
                order_limit_now = (
                    min(int(preview_limit), int(order_limit_now))
                    if order_limit_now else int(preview_limit)
                )
            order_source = qualified_order
            position = self._quote_col("position", backend)
            if order_limit_now is not None:
                # Only join the rows needed for the preview. Joining the
                # full permutation and sorting the full source defeats the
                # narrow-order-table design.
                order_source = (
                    f"(SELECT {self._quote_col(MF_IDX, backend)}, {position} "
                    f"FROM {qualified_order} ORDER BY {position} "
                    f"LIMIT {int(order_limit_now)})"
                )
            sql = (
                f"SELECT {src_cols} FROM {qualified} s "
                f"JOIN {order_source} o "
                f"ON s.{self._quote_col(MF_IDX, backend)} = "
                f"o.{self._quote_col(MF_IDX, backend)} "
                f"ORDER BY o.{position}"
            )
        elif order_kind == "mf_idx":
            sql = (
                f"SELECT {cols} FROM {qualified} "
                f"ORDER BY {self._quote_col(MF_IDX, backend)}"
            )
        else:
            sql = f"SELECT {cols} FROM {qualified}"
        if preview_limit:
            effective = int(preview_limit)
            if limit is not None:
                effective = min(effective, int(limit))
            limit = effective
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
            if offset:
                sql += f" OFFSET {int(offset)}"
        return sql

    async def _ref_source_exists(
        self,
        backend,
        schema: str,
        table: str,
        order_schema: Optional[str],
        order_table: Optional[str],
    ) -> bool:
        try:
            if not await backend.table_exists(self._qualify(schema, table, backend)):
                return False
            if order_table and not await backend.table_exists(
                self._qualify(order_schema or schema, order_table, backend)
            ):
                return False
            return True
        except Exception:
            return False

    async def _load_ref_table(
        self, backend, schema: str, table: str, columns: List[str],
        order_schema: Optional[str] = None, order_table: Optional[str] = None,
        order_limit: Optional[int] = None, order_kind: Optional[str] = None,
    ) -> Optional[TableData]:
        if not columns:
            return None
        preview = getattr(backend, "preview_rows", None)
        try:
            sql = self._ref_select_sql(
                backend,
                schema,
                table,
                columns,
                order_schema=order_schema,
                order_table=order_table,
                order_limit=order_limit,
                order_kind=order_kind,
                preview_limit=preview,
            )
            df = await backend.fetch_table(sql)
            if df.empty and not len(df.columns):
                return TableData.empty_table(columns)
            return df
        except Exception as exc:
            qualified = self._qualify(schema, table, backend)
            logger.warning("[cache] ref reload failed for %s: %s", qualified, exc)
            return None

    async def _iter_ref_chunks(
        self,
        backend,
        schema: str,
        table: str,
        columns: List[str],
        *,
        order_schema: Optional[str] = None,
        order_table: Optional[str] = None,
        order_limit: Optional[int] = None,
        order_kind: Optional[str] = None,
        chunk_size: int = 1000,
    ):
        if not columns:
            return
        step = int(chunk_size)
        offset = 0
        total = int(order_limit) if order_limit else None
        while True:
            page = step
            if total is not None:
                remaining = total - offset
                if remaining <= 0:
                    break
                page = min(page, remaining)
            sql = self._ref_select_sql(
                backend,
                schema,
                table,
                columns,
                order_schema=order_schema,
                order_table=order_table,
                order_limit=order_limit,
                order_kind=order_kind,
                limit=page,
                offset=offset,
            )
            try:
                df = await backend.fetch_table(sql)
            except Exception as exc:
                raise OperationError(f"Cache stream reload failed: {exc}") from exc
            if df.empty:
                break
            yield df
            offset += page

    async def _iter_table_chunks(
        self,
        backend,
        schema: str,
        table: str,
        columns: Optional[List[str]],
        chunk_size: int = 1000,
    ):
        qualified = self._qualify(schema, table, backend)
        cols = (
            ", ".join(self._quote_col(c, backend) for c in columns)
            if columns
            else "*"
        )
        step = int(chunk_size)
        offset = 0
        while True:
            sql = (
                f"SELECT {cols} FROM {qualified} "
                f"LIMIT {step} OFFSET {offset}"
            )
            try:
                df = await backend.fetch_table(sql)
            except Exception as exc:
                raise OperationError(f"Cache stream reload failed: {exc}") from exc
            if df.empty:
                break
            yield df
            offset += step

    async def _iter_frame_chunks(self, frame: Any, chunk_size: int):
        if frame is None:
            return
        step = int(chunk_size)
        if isinstance(frame, TableData):
            for start in range(0, len(frame), step):
                yield frame.slice(start, start + step)
            return
        if frame is not None and hasattr(frame, "iloc"):
            for start in range(0, len(frame), step):
                yield frame.iloc[start:start + step].copy()
            return
        yield frame

    @staticmethod
    def _op_lock_for(backend, data_id: str):
        """Per-dataset lock, or a no-op when there is nothing to guard."""
        locked = getattr(backend, "_locked_op", None) if backend is not None else None
        if locked is None:
            return _no_lock()
        return locked(data_id)

    @staticmethod
    def _txn_for(backend):
        """Transaction block, or a no-op when the backend has none."""
        txn = getattr(backend, "transaction", None) if backend is not None else None
        if txn is None:
            return _no_lock()
        return txn()

    def _qualify(self, schema: str, bare: str, backend) -> str:
        if getattr(backend, "backend", None) == Backend.CLICKHOUSE:
            return f"`{schema}`.`{bare}`"
        return f'{schema}."{bare}"'

    async def _base_fingerprint(self, backend, table: str, schema: str) -> Optional[str]:
        """Row count + sorted column set of one table: validity stamp for deep entries."""
        try:
            be = getattr(backend, "backend", None)
            if be == Backend.CLICKHOUSE:
                qualified = f"`{schema}`.`{table}`"
                count = await backend.fetchval(f"SELECT COUNT(*) FROM {qualified}")
                col_rows = await backend.fetch(f"DESCRIBE TABLE {qualified}")
                cols = [r[0] for r in col_rows]
            else:
                qualified = f'{schema}."{table}"'
                count = await backend.fetchval(f"SELECT COUNT(*) FROM {qualified}")
                col_rows = await backend.fetch(
                    "SELECT column_name FROM information_schema.columns "
                    f"WHERE table_schema = {backend.placeholder(1)} "
                    f"AND table_name = {backend.placeholder(2)} "
                    "ORDER BY ordinal_position",
                    schema, table,
                )
                cols = [r[0] for r in col_rows]
            return f"{count}|{','.join(sorted(cols))}"
        except Exception as exc:
            logger.warning("[cache] fingerprint failed for %s.%s: %s", schema, table, exc)
            return None

    async def _active_context(self, backend, data_id: str, ops_parent):
        """Return (table, schema) of the table this op operates on."""
        try:
            if ops_parent is not None and hasattr(ops_parent, "_get_active_context"):
                return await ops_parent._get_active_context()
            row = await backend.fetch_row(
                f"SELECT COALESCE(base_table, table_name), "
                f"COALESCE(base_schema, schema) "
                f"FROM {backend.csv_registry_table} "
                f"WHERE data_id = {backend.placeholder(1)}",
                data_id,
            )
            if not row:
                return None, None
            return row[0], row[1] or backend.upload_schema
        except Exception:
            return None, None

    async def _registered_base_ref(self, backend, bare_table: str):
        """Resolve a name to the dataset base table it belongs to, if any."""
        try:
            row = await backend.fetch_row(
                f"SELECT COALESCE(base_table, table_name), "
                f"COALESCE(base_schema, schema) "
                f"FROM {backend.csv_registry_table} "
                f"WHERE base_table = {backend.placeholder(1)} "
                f"OR table_name = {backend.placeholder(2)}",
                bare_table, bare_table,
            )
        except Exception:
            return None
        if not row or not row[0]:
            return None
        return row[0], row[1] or backend.upload_schema

    async def _move_owned_to_cache(self, backend, schema: str, bare: str):
        """Move a cache-owned result table into memframe_cache."""
        cache_schema = backend.cache_schema
        if not bare or schema == cache_schema:
            return schema, bare
        src = self._qualify(schema, bare, backend)
        dst = self._qualify(cache_schema, bare, backend)
        try:
            if not await backend.table_exists(src):
                return schema, bare
            be = getattr(backend, "backend", None)
            if be == Backend.CLICKHOUSE:
                await backend.execute(f"RENAME TABLE {src} TO {dst}")
            elif be == Backend.DUCKDB:
                await backend.execute(f"CREATE TABLE {dst} AS SELECT * FROM {src}")
                await backend.execute(f"DROP TABLE {src}")
            else:
                await backend.execute(
                    f"ALTER TABLE {src} SET SCHEMA {cache_schema}"
                )
        except Exception as exc:
            logger.warning(
                "[cache] could not move owned table %s.%s: %s", schema, bare, exc
            )
            return schema, bare
        return cache_schema, bare

    async def _read_fingerprint(self, backend, data_id: str, ops_parent) -> Optional[str]:
        """Fingerprint of the table this op reads (override-aware). None if unresolvable."""
        if data_id == SQL_CACHE_SCOPE:
            # Root SQL has no single base table; the cache is cleared manually.
            return "root-sql"
        try:
            if ops_parent is not None and hasattr(ops_parent, "_get_active_context"):
                table, schema = await ops_parent._get_active_context()
            else:
                row = await backend.fetch_row(
                    f"SELECT COALESCE(base_table, table_name), "
                    f"COALESCE(base_schema, schema) "
                    f"FROM {backend.csv_registry_table} "
                    f"WHERE data_id = {backend.placeholder(1)}",
                    data_id,
                )
                if not row:
                    return None
                table, schema = row[0], row[1] or backend.upload_schema
            return await self._base_fingerprint(backend, table, schema)
        except Exception as exc:
            logger.warning("[cache] fingerprint failed for data_id=%s: %s", data_id, exc)
            return None

    # ── table load / store ─────────────────────────────────────────
    async def _load_generated_table(
        self,
        backend,
        qualified: str,
        columns: Optional[List[str]] = None,
    ) -> Optional[TableData]:
        start = time.perf_counter()
        try:
            preview = getattr(backend, "preview_rows", None)
            col_clause = (
                ", ".join(self._quote_col(c, backend) for c in columns)
                if columns
                else "*"
            )
            sql = f"SELECT {col_clause} FROM {qualified}"
            if preview:
                sql += f" LIMIT {int(preview)}"
            df = await backend.fetch_table(sql)
            if df.empty:
                return None
            logger.debug(
                "[cache] reloaded %s (%d rows, %.3fs)", qualified, len(df),
                time.perf_counter() - start,
            )
            return df
        except Exception as exc:
            logger.warning("[cache] reload failed for %s: %s", qualified, exc)
            return None

    def _make_hit_response(
        self, payload: Dict[str, Any], cached: Any,
        bare_name: Optional[str] = None, schema: Optional[str] = None,
        envelope: Optional[str] = None, kind: str = "ref",
        opidx: Optional[int] = None, assigned: bool = False,
        registry_generated: Optional[List[str]] = None,
        result_cols: Optional[List[str]] = None,
        chunk_size: Optional[int] = None,
        iterator: Any = None,
    ) -> Dict[str, Any]:
        streaming = chunk_size is not None
        cached = strip_hidden(cached)
        stored: Dict[str, Any] = {}
        if envelope:
            try:
                parsed = json.loads(envelope)
                if isinstance(parsed, dict):
                    stored = parsed
            except Exception:
                stored = {}
        stored.pop("iterator", None)

        if not streaming and kind == "actual" and stored.get("preview_aware"):
            preview = getattr(payload.get("_backend"), "preview_rows", None)
            if preview and isinstance(cached, TableData):
                cached = cached.head(int(preview))
            elif preview and hasattr(cached, "head"):
                cached = cached.head(int(preview)).copy()

        generated = stored.get("new_columns")
        if not isinstance(generated, list) or not generated:
            single = stored.get("new_column")
            generated = [single] if single else []
        if registry_generated:
            generated = list(registry_generated)


        row_count = None
        column_count = None
        if isinstance(cached, TableData):
            row_count = len(cached)
            column_count = len(cached.columns)
        elif hasattr(cached, "columns"):
            row_count = len(cached)
            column_count = len(cached.columns)
        else:
            try:
                row_count = len(cached)
            except Exception:
                row_count = None

        if kind == "actual":
            response = {
                "is_error": False,
                "message": (
                    f"Cache hit for {payload['class_name']}."
                    f"{payload['method_name']}; replayed actual result"
                ),
                "error_message": None,
                **stored,
                "result": None if streaming else cached,
            }
            if streaming:
                response["iterator"] = iterator
                response["chunk_size"] = int(chunk_size)
            response.setdefault("involved_cols", [])
            response["generated_cols"] = list(generated)
            response["new_columns"] = list(generated)
            if len(generated) == 1:
                response["new_column"] = generated[0]
            response["_cache"] = {
                "opidx": opidx,
                "from_cache": True,
                "assigned": bool(assigned),
            }
            response["result_metadata"] = {
                "from_cache": True,
                "cache_kind": "actual",
                "row_count": row_count,
                "column_count": column_count,
                "strict_args_kwargs_match": True,
                **({"streaming": True, "chunk_size": int(chunk_size)} if streaming else {}),
            }
            return response

        qualified = self._qualify(schema, bare_name, payload.get("_backend"))
        if not generated:
            generated = list(cached.columns) if hasattr(cached, "columns") else []

        response = {
            "is_error": False,
            "message": (
                f"Cache hit for {payload['class_name']}."
                f"{payload['method_name']}; "
                f"reused generated table '{bare_name}'"
            ),
            "error_message": None,
            **stored,
            "result": None if streaming else cached,
            "new_table": bare_name,
        }
        if streaming:
            response["iterator"] = iterator
            response["chunk_size"] = int(chunk_size)
        response.setdefault("involved_cols", [])
        response["new_columns"] = list(generated)
        response["generated_cols"] = list(generated)
        if len(generated) == 1:
            response["new_column"] = generated[0]
        response["_cache"] = {
            "opidx": opidx,
            "from_cache": True,
            "assigned": bool(assigned),
        }
        response["result_metadata"] = {
            "from_cache": True,
            "cache_kind": "ref",
            "saved_table": qualified,
            "row_count": row_count,
            "column_count": column_count,
            "strict_args_kwargs_match": True,
            **({"streaming": True, "chunk_size": int(chunk_size)} if streaming else {}),
        }
        return response

    # ── decorator ──────────────────────────────────────────────────
    def __call__(self, func: Optional[Callable] = None, deep_cache: Optional[bool] = None):
        if func is not None:
            return self._make_decorator(func, deep_cache)
        return lambda f: self._make_decorator(f, deep_cache)

    def _make_writer(self, mf):
        async def writer(payload, data_id, generated_table_name=None, is_deep_cache=False, schema=None,
                         table_scope=None, base_fingerprint=None, result_envelope=None,
                         cache_kind=None, ref_schema=None, ref_table=None,
                         involved_cols=None, generated_cols=None, result_cols=None,
                         owns_table=False, epoch=0, input_refs=None,
                         order_schema=None, order_table=None,
                         order_position_dtype=None, order_kind=None,
                         order_limit=None):
            return await mf._arecord_method_call(
                data_id=data_id,
                class_name=payload["class_name"],
                method_name=payload["method_name"],
                args_sig=payload["args_sig"],
                kwargs_sig=payload["kwargs_sig"],
                generated_table_name=generated_table_name,
                is_deep_cache=is_deep_cache,
                schema=schema,
                table_scope=table_scope,
                base_fingerprint=base_fingerprint,
                result_envelope=result_envelope,
                cache_kind=cache_kind,
                ref_schema=ref_schema,
                ref_table=ref_table,
                involved_cols=involved_cols,
                generated_cols=generated_cols,
                result_cols=result_cols,
                owns_table=owns_table,
                epoch=epoch,
                input_refs=input_refs,
                order_schema=order_schema,
                order_table=order_table,
                order_position_dtype=order_position_dtype,
                order_kind=order_kind,
                order_limit=order_limit,
            )
        return writer

    def _make_decorator(self, func: Callable, decorator_deep_cache: Optional[bool]):
        manager = self

        if asyncio.iscoroutinefunction(func):
            @wraps(func)
            async def async_wrapper(self, *args, **kwargs):
                # Per-call override used by run_sql; stripped before signature
                # binding so it never reaches the method or the cache key.
                cache_override = kwargs.pop("_mf_cache_override", None)
                mf = getattr(self, "_memframe", None)
                if mf is None:
                    raise OperationError(
                        f"Cannot cache {func.__qualname__}: instance lacks `_memframe`. "
                        "Inherit from LoggableMixin or set `self._memframe`."
                    )

                data_id = getattr(self, "_data_id", None) or mf._active_id
                if not data_id:
                    raise OperationError(
                        f"Cannot cache {func.__qualname__}: no data_id available."
                    )

                # ponytail: master switch — MemFrame(deep_cache=False) overrides all
                # unless this call explicitly overrides it.
                mf_deep = getattr(mf, "deep_cache", None)
                is_deep = False
                if cache_override is not None:
                    is_deep = bool(cache_override)
                elif force_deep_cache_active():
                    is_deep = True
                else:
                    if decorator_deep_cache is not None:
                        is_deep = decorator_deep_cache
                    elif mf_deep is True:
                        is_deep = True
                    if mf_deep is False:
                        is_deep = False
                backend = getattr(mf, "_backend", None)

                writer = getattr(self, "_call_writer", None)
                if writer is None:
                    writer = manager._make_writer(mf)
                    self._call_writer = writer

                # Normalise positional/keyword/default differences so the
                # sync bridge, async callers, and direct calls share one key.
                state_key = manager._self_key(self)
                args_sig = manager._signature(args)
                kwargs_sig = manager._signature(kwargs)
                requested_chunk_size = None
                try:
                    bound = inspect.signature(func).bind(self, *args, **kwargs)
                    bound.apply_defaults()
                    arguments = dict(bound.arguments)
                    arguments.pop("self", None)
                    requested_chunk_size = arguments.get("chunk_size")
                    if state_key is not None:
                        arguments["__self__"] = state_key
                    args_sig = manager._signature(arguments)
                    kwargs_sig = ""
                except (TypeError, ValueError):
                    requested_chunk_size = kwargs.get("chunk_size")
                    if state_key is not None:
                        kwargs_sig = manager._signature(
                            {"kwargs": kwargs, "__self__": state_key}
                        )

                payload = {
                    "class_name": self.__class__.__name__,
                    "method_name": func.__name__,
                    "args_sig": args_sig,
                    "kwargs_sig": kwargs_sig,
                    "_backend": backend,
                }

                # ponytail: hold the per-dataset lock across lookup+execute+store —
                # the MAX(opidx)+1 reads inside func() and the writer below must
                # not interleave with another op on this data_id (same opidx twice).
                async with manager._op_lock_for(backend, data_id):
                    # ponytail: merge/join outputs share the parent data_id — scope
                    # the key by override table or different results contaminate.
                    ops_parent = getattr(self, "_ops_parent", None)
                    scope = getattr(ops_parent, "_table_override", None) if ops_parent is not None else None
                    # --- Lookup: only for cached entries ---
                    if is_deep and backend:
                        method = f"{payload['class_name']}.{payload['method_name']}"
                        logger.debug(
                            "[cache] LOOKUP %s data_id=%s args=%s kwargs=%s",
                            method, data_id, payload["args_sig"], payload["kwargs_sig"],
                        )
                        lookup_start = time.perf_counter()
                        deep_cond = (
                            "CAST(is_deep_cache AS UInt8) = 1"
                            if backend.backend == "clickhouse"
                            else "is_deep_cache = TRUE"
                        )
                        row = await backend.fetch_row(
                            f"""
                            SELECT generated_table_name, schema, base_fingerprint, opidx,
                                   result_envelope, cache_kind, ref_schema, ref_table,
                                   involved_cols, generated_cols, result_cols, epoch,
                                   owns_table, order_schema, order_table,
                                   order_position_dtype, order_kind, order_limit,
                                   assigned
                            FROM {backend.cache_registry_table}
                            WHERE data_id = {backend.placeholder(1)}
                              AND operation_type = 'method_call'
                              AND class_name = {backend.placeholder(2)}
                              AND method_name = {backend.placeholder(3)}
                              AND args = {backend.placeholder(4)}
                              AND kwargs = {backend.placeholder(5)}
                              AND COALESCE(table_scope, '') = {backend.placeholder(6)}
                              AND ({deep_cond} OR cache_kind IS NOT NULL)
                            ORDER BY opidx DESC LIMIT 1
                            """,
                            data_id,
                            payload["class_name"],
                            payload["method_name"],
                            payload["args_sig"],
                            payload["kwargs_sig"],
                            scope or "",
                        )
                        if row:
                            bare, sch, stored_fp, opidx = row[0], row[1], row[2], row[3]
                            stored_envelope = row[4] if len(row) > 4 else None
                            stored_kind = row[5] if len(row) > 5 else None
                            ref_schema = row[6] if len(row) > 6 else None
                            ref_table = row[7] if len(row) > 7 else None
                            involved = manager._as_list(row[8] if len(row) > 8 else None)
                            generated = manager._as_list(row[9] if len(row) > 9 else None)
                            result_cols = manager._as_list(row[10] if len(row) > 10 else None)
                            stored_epoch = row[11] if len(row) > 11 else None
                            owns_table = bool(row[12]) if len(row) > 12 else False
                            order_schema = row[13] if len(row) > 13 else None
                            order_table = row[14] if len(row) > 14 else None
                            order_position_dtype = row[15] if len(row) > 15 else None
                            order_kind = row[16] if len(row) > 16 else None
                            order_limit = row[17] if len(row) > 17 else None
                            assigned = bool(row[18]) if len(row) > 18 else False
                            sch = sch or backend.cache_schema
                            current_fp = await manager._read_fingerprint(backend, data_id, ops_parent)
                            stale = False
                            if current_fp is None:
                                logger.info(
                                    "[cache] MISS %s data_id=%s — base unmeasurable",
                                    method, data_id,
                                )
                                row = None
                            elif stored_fp is not None and stored_fp != current_fp:
                                stale = True
                            elif stored_epoch is not None:
                                current_epoch = await manager._current_epoch(backend, data_id)
                                if current_epoch > int(stored_epoch):
                                    stale = True
                            if stale:
                                logger.info(
                                    "[cache] STALE %s data_id=%s — base changed; dropping entry",
                                    method, data_id,
                                )
                                await backend.execute(
                                    f"DELETE FROM {backend.cache_registry_table} "
                                    f"WHERE data_id = {backend.placeholder(1)} "
                                    f"AND opidx = {backend.placeholder(2)}",
                                    data_id, opidx,
                                )
                                await backend.execute(
                                    f"DELETE FROM {backend.cache_payloads_table} "
                                    f"WHERE data_id = {backend.placeholder(1)} "
                                    f"AND opidx = {backend.placeholder(2)}",
                                    data_id, opidx,
                                )
                                if order_table:
                                    try:
                                        await backend.drop_table(
                                            manager._qualify(
                                                order_schema or backend.cache_schema,
                                                order_table, backend,
                                            )
                                        )
                                    except Exception as exc:
                                        logger.warning(
                                            "[cache] stale order drop failed for %s: %s",
                                            order_table, exc,
                                        )
                                if stored_kind == "ref" and owns_table:
                                    try:
                                        await backend.drop_table(
                                            manager._qualify(
                                                ref_schema or sch, ref_table or bare, backend
                                            )
                                        )
                                    except Exception as exc:
                                        logger.warning(
                                            "[cache] stale table drop failed for %s: %s",
                                            ref_table or bare, exc,
                                        )
                                elif stored_kind is None and bare:
                                    try:
                                        await backend.drop_table(
                                            manager._qualify(sch, bare, backend)
                                        )
                                    except Exception as exc:
                                        logger.warning(
                                            "[cache] stale table drop failed for %s: %s",
                                            bare, exc,
                                        )
                                row = None
                        if row:
                            if stored_kind == "actual":
                                prow = await backend.fetch_row(
                                    f"SELECT format, payload FROM {backend.cache_payloads_table} "
                                    f"WHERE data_id = {backend.placeholder(1)} "
                                    f"AND opidx = {backend.placeholder(2)}",
                                    data_id, opidx,
                                )
                                if prow:
                                    try:
                                        cached = manager._decode_actual(
                                            prow[0],
                                            manager._payload_from_backend(prow[1], backend),
                                        )
                                    except Exception as exc:
                                        logger.warning(
                                            "[cache] actual payload decode failed for %s: %s",
                                            method, exc,
                                        )
                                        cached = None
                                    if cached is not None:
                                        if requested_chunk_size is not None:
                                            iterator = manager._iter_frame_chunks(
                                                cached, requested_chunk_size
                                            )
                                            logger.info(
                                                "[cache] HIT %s data_id=%s → actual payload "
                                                "(streaming, chunk_size=%s, %.3fs)",
                                                method, data_id, requested_chunk_size,
                                                time.perf_counter() - lookup_start,
                                            )
                                            return manager._make_hit_response(
                                                payload, cached, envelope=stored_envelope,
                                                kind="actual", opidx=opidx,
                                                assigned=assigned,
                                                registry_generated=generated,
                                                result_cols=result_cols,
                                                chunk_size=requested_chunk_size,
                                                iterator=iterator,
                                            )
                                        logger.info(
                                            "[cache] HIT %s data_id=%s → actual payload (%.3fs)",
                                            method, data_id, time.perf_counter() - lookup_start,
                                        )
                                        return manager._make_hit_response(
                                            payload, cached, envelope=stored_envelope,
                                            kind="actual", opidx=opidx,
                                            assigned=assigned,
                                            registry_generated=generated,
                                            result_cols=result_cols,
                                        )
                            elif stored_kind == "ref":
                                cols = result_cols or manager._ref_columns(
                                    {
                                        "involved_cols": involved,
                                        "generated_cols": generated,
                                    }
                                )
                                target_schema = ref_schema or sch
                                target_table = ref_table or bare
                                if requested_chunk_size is not None:
                                    if not cols or not await manager._ref_source_exists(
                                        backend,
                                        target_schema,
                                        target_table,
                                        order_schema,
                                        order_table,
                                    ):
                                        cached = None
                                    else:
                                        iterator = manager._iter_ref_chunks(
                                            backend,
                                            target_schema,
                                            target_table,
                                            cols,
                                            order_schema=order_schema,
                                            order_table=order_table,
                                            order_limit=order_limit,
                                            order_kind=order_kind,
                                            chunk_size=requested_chunk_size,
                                        )
                                        logger.info(
                                            "[cache] HIT %s data_id=%s → %s.%s "
                                            "(streaming, chunk_size=%s, %.3fs)",
                                            method, data_id, target_schema, target_table,
                                            requested_chunk_size,
                                            time.perf_counter() - lookup_start,
                                        )
                                        return manager._make_hit_response(
                                            payload, None, target_table, target_schema,
                                            stored_envelope, kind="ref", opidx=opidx,
                                            assigned=assigned,
                                            registry_generated=generated,
                                            result_cols=result_cols,
                                            chunk_size=requested_chunk_size,
                                            iterator=iterator,
                                        )
                                else:
                                    cached = await manager._load_ref_table(
                                        backend, target_schema, target_table, cols,
                                        order_schema=order_schema,
                                        order_table=order_table,
                                        order_limit=order_limit,
                                        order_kind=order_kind,
                                    )
                                    if cached is not None:
                                        logger.info(
                                            "[cache] HIT %s data_id=%s → %s.%s (%d rows, %.3fs)",
                                            method, data_id, target_schema, target_table,
                                            len(cached), time.perf_counter() - lookup_start,
                                        )
                                        return manager._make_hit_response(
                                            payload, cached, target_table, target_schema,
                                            stored_envelope, kind="ref", opidx=opidx,
                                            assigned=assigned,
                                            registry_generated=generated,
                                            result_cols=result_cols,
                                        )
                            else:
                                bare, sch = row[0], row[1]
                                sch = sch or backend.cache_schema
                                cols = result_cols or manager._ref_columns(
                                    {
                                        "involved_cols": involved,
                                        "generated_cols": generated,
                                    }
                                )
                                if requested_chunk_size is not None:
                                    if await backend.table_exists(
                                        self._qualify(sch, bare, backend)
                                    ):
                                        iterator = manager._iter_table_chunks(
                                            backend,
                                            sch,
                                            bare,
                                            cols or None,
                                            requested_chunk_size,
                                        )
                                        logger.info(
                                            "[cache] HIT %s data_id=%s → %s "
                                            "(streaming, chunk_size=%s, lookup+reload %.3fs)",
                                            method, data_id, bare, requested_chunk_size,
                                            time.perf_counter() - lookup_start,
                                        )
                                        return manager._make_hit_response(
                                            payload, None, bare, sch, stored_envelope,
                                            opidx=opidx, assigned=assigned,
                                            registry_generated=generated,
                                            result_cols=result_cols,
                                            chunk_size=requested_chunk_size,
                                            iterator=iterator,
                                        )
                                    cached = None
                                else:
                                    cached = await manager._load_generated_table(
                                        backend,
                                        manager._qualify(sch, bare, backend),
                                        cols,
                                    )
                                    if cached is not None:
                                        logger.info(
                                            "[cache] HIT %s data_id=%s → %s (%d rows, lookup+reload %.3fs)",
                                            method, data_id, bare, len(cached),
                                            time.perf_counter() - lookup_start,
                                        )
                                        return manager._make_hit_response(
                                            payload, cached, bare, sch, stored_envelope,
                                            opidx=opidx, assigned=assigned,
                                            registry_generated=generated,
                                            result_cols=result_cols,
                                        )
                            logger.info(
                                "[cache] MISS %s data_id=%s — registry row found but reload failed",
                                method, data_id,
                            )
                        else:
                            logger.info(
                                "[cache] MISS %s data_id=%s — no usable registry row",
                                method, data_id,
                            )

                    # --- Execute ---
                    with deep_cache_scope(is_deep):
                        result = await func(self, *args, **kwargs)
                    generated_table_name = None
                    schema = None
                    cache_kind = None
                    ref_schema = None
                    ref_table = None
                    involved_cols = None
                    generated_cols = None
                    result_cols = None
                    owns_table = False
                    actual_format = None
                    actual_payload = None
                    epoch = 0
                    opidx = None
                    store_deep = is_deep
                    order_schema = None
                    order_table = None
                    order_position_dtype = None
                    order_kind = None
                    order_limit = None

                    is_error = isinstance(result, dict) and result.get("is_error", False)
                    annotated_kind = (
                        result.get("cache_kind") if isinstance(result, dict) else None
                    )
                    mutates = (
                        bool(result.get("mutates", False))
                        if isinstance(result, dict)
                        else False
                    )
                    if not is_error and isinstance(result, dict):
                        manager._remember_dtypes(result)

                    # ponytail: one transaction — the stored table/payload and its
                    # registry row commit together, so a crash can't leave one
                    # without the other.
                    async with manager._txn_for(backend):
                        if is_deep and not is_error and isinstance(result, dict):
                            if annotated_kind == "actual":
                                try:
                                    actual_format, actual_payload = manager._encode_actual(
                                        result.get("result")
                                    )
                                    cache_kind = "actual"
                                except _ActualPayloadTooLarge as exc:
                                    logger.info(
                                        "[cache] actual payload over limit; not cached for %s: %s",
                                        payload["method_name"], exc,
                                    )
                                    store_deep = False
                                except Exception as exc:
                                    logger.warning(
                                        "[cache] actual encode failed for %s: %s",
                                        payload["method_name"], exc,
                                    )
                                    store_deep = False
                                involved_cols = json.dumps(result.get("involved_cols") or [])
                                generated_cols = json.dumps(
                                    result.get("generated_cols")
                                    or result.get("new_columns")
                                    or []
                                )
                                result_cols = json.dumps(manager._ref_columns(result))
                            elif annotated_kind == "ref":
                                ref_schema = result.get("ref_schema")
                                ref_table = result.get("ref_table") or result.get("new_table")
                                if ref_table and backend:
                                    if not ref_schema:
                                        for cand in (backend.cache_schema, backend.upload_schema):
                                            if await backend.table_exists(
                                                manager._qualify(cand, ref_table, backend)
                                            ):
                                                ref_schema = cand
                                                break
                                    if ref_schema:
                                        cache_kind = "ref"
                                        involved_cols = json.dumps(
                                            result.get("involved_cols") or []
                                        )
                                        generated_cols = json.dumps(
                                            result.get("generated_cols")
                                            or result.get("new_columns")
                                            or []
                                        )
                                        result_cols = json.dumps(manager._ref_columns(result))
                                        owns_table = bool(result.get("owns_table", False))
                                        order_schema = result.get("order_schema")
                                        order_table = result.get("order_table")
                                        order_position_dtype = result.get("order_position_dtype")
                                        order_kind = result.get("order_kind")
                                        order_limit = result.get("order_limit")
                                        if owns_table and ref_table:
                                            ref_schema, ref_table = (
                                                await manager._move_owned_to_cache(
                                                    backend,
                                                    ref_schema or backend.upload_schema,
                                                    ref_table,
                                                )
                                            )
                                            result["ref_schema"] = ref_schema
                                            result["ref_table"] = ref_table
                                            result["new_table"] = ref_table
                            else:
                                # Ops (datetime/transform/cumulative/window)
                                # that write into the active source table but do
                                # not yet declare cache_kind: infer a source ref.
                                bare_table = result.get("new_table") or result.get("generated_table_name")
                                src_table, src_schema = (
                                    await manager._active_context(backend, data_id, ops_parent)
                                    if backend else (None, None)
                                )
                                if bare_table and src_table and bare_table == src_table:
                                    cache_kind = "ref"
                                    ref_schema = src_schema
                                    ref_table = src_table
                                    involved_cols = json.dumps(result.get("involved_cols") or [])
                                    generated_cols = json.dumps(
                                        result.get("generated_cols")
                                        or result.get("new_columns")
                                        or []
                                    )
                                    result_cols = json.dumps(manager._ref_columns(result))
                                    owns_table = False
                                # Legacy unannotated path (removed once every op
                                # declares cache_kind).
                                elif bare_table and backend:
                                    registered = await manager._registered_base_ref(
                                        backend, bare_table
                                    )
                                    if registered:
                                        # A dataset's base table is never a cache
                                        # artifact — treat it as a source ref.
                                        cache_kind = "ref"
                                        ref_schema, ref_table = registered
                                        involved_cols = json.dumps(
                                            result.get("involved_cols") or []
                                        )
                                        generated_cols = json.dumps(
                                            result.get("generated_cols")
                                            or result.get("new_columns")
                                            or []
                                        )
                                        result_cols = json.dumps(
                                            manager._ref_columns(result)
                                        )
                                        owns_table = False
                                    elif await backend.table_exists(manager._qualify(backend.cache_schema, bare_table, backend)):
                                        generated_table_name = bare_table
                                        schema = backend.cache_schema
                                    elif await backend.table_exists(manager._qualify(backend.upload_schema, bare_table, backend)):
                                        be = getattr(backend, "backend", None)
                                        if be == Backend.CLICKHOUSE:
                                            await backend.execute(
                                                f"RENAME TABLE {manager._qualify(backend.upload_schema, bare_table, backend)} "
                                                f"TO {manager._qualify(backend.cache_schema, bare_table, backend)}"
                                            )
                                        elif be == Backend.DUCKDB:
                                            await backend.execute(
                                                f"CREATE TABLE {manager._qualify(backend.cache_schema, bare_table, backend)} "
                                                f"AS SELECT * FROM {manager._qualify(backend.upload_schema, bare_table, backend)}"
                                            )
                                            await backend.execute(
                                                f"DROP TABLE {manager._qualify(backend.upload_schema, bare_table, backend)}"
                                            )
                                        else:
                                            await backend.execute(
                                                f"ALTER TABLE {manager._qualify(backend.upload_schema, bare_table, backend)} "
                                                f"SET SCHEMA {backend.cache_schema}"
                                            )
                                        generated_table_name = bare_table
                                        schema = backend.cache_schema
                                elif "result" in result:
                                    # No table holds this result → actual payload.
                                    try:
                                        actual_format, actual_payload = manager._encode_actual(
                                            result.get("result")
                                        )
                                        cache_kind = "actual"
                                        involved_cols = json.dumps(
                                            result.get("involved_cols") or []
                                        )
                                        generated_cols = json.dumps(
                                            result.get("generated_cols")
                                            or result.get("new_columns")
                                            or []
                                        )
                                        result_cols = json.dumps(manager._ref_columns(result))
                                    except _ActualPayloadTooLarge as exc:
                                        logger.info(
                                            "[cache] actual payload over limit; not cached for %s: %s",
                                            payload["method_name"], exc,
                                        )
                                    except Exception as exc:
                                        logger.warning(
                                            "[cache] actual encode failed for %s: %s",
                                            payload["method_name"], exc,
                                        )
                        elif (
                            not is_deep
                            and not is_error
                            and isinstance(result, dict)
                            and annotated_kind is None
                        ):
                            # deep_cache=False: no result table is kept. Source
                            # write-backs must still invalidate older entries.
                            bare_table = result.get("new_table") or result.get("generated_table_name")
                            if bare_table and backend:
                                src_table, _ = await manager._active_context(
                                    backend, data_id, ops_parent
                                )
                                if src_table and bare_table == src_table:
                                    mutates = True
                                else:
                                    registered = await manager._registered_base_ref(
                                        backend, bare_table
                                    )
                                    if not registered:
                                        for sch in (backend.cache_schema, backend.upload_schema):
                                            q = manager._qualify(sch, bare_table, backend)
                                            if q and await backend.table_exists(q):
                                                await backend.drop_table(q)
                                                break

                        if backend:
                            active_table = None
                            if (
                                cache_kind == "ref"
                                and not owns_table
                                and not order_table
                            ):
                                active_table, _ = await manager._active_context(
                                    backend, data_id, ops_parent
                                )
                            source_mutated = bool(mutates) or (
                                cache_kind == "ref"
                                and not owns_table
                                and not order_table
                                and ref_table is not None
                                and ref_table == active_table
                            )
                            if source_mutated:
                                epoch = await manager._bump_epoch(backend, data_id)
                            else:
                                epoch = await manager._current_epoch(backend, data_id)

                    if is_error:
                        return result

                    if not is_deep and isinstance(result, dict):
                        order_schema = order_schema or result.get("order_schema")
                        order_table = order_table or result.get("order_table")

                    # Nobody will replay this selection/permutation when deep
                    # caching is off; drop it unless an iterator still reads it.
                    if (
                        not store_deep
                        and order_table
                        and backend
                        and not (
                            isinstance(result, dict)
                            and result.get("iterator") is not None
                        )
                    ):
                        try:
                            await backend.drop_table(
                                manager._qualify(
                                    order_schema or backend.cache_schema,
                                    order_table, backend,
                                )
                            )
                        except Exception as exc:
                            logger.warning(
                                "[cache] could not drop order table %s: %s",
                                order_table, exc,
                            )
                        order_table = None

                    # ponytail: stamp the post-execute base state — a mutating op's
                    # repeat must see the mutated base, not the pre-state.
                    store_fp = None
                    if is_deep and backend:
                        store_fp = await manager._read_fingerprint(backend, data_id, ops_parent)

                    result_envelope = None
                    if is_deep and not is_error and isinstance(result, dict):
                        try:
                            result_envelope = json.dumps(
                                {
                                    k: v for k, v in result.items()
                                    if k not in (
                                        "result", "new_table", "result_metadata",
                                        "is_error", "message", "error_message",
                                        "iterator",
                                        "cache_kind", "ref_schema", "ref_table",
                                        "owns_table", "result_cols",
                                        "order_schema", "order_table",
                                        "order_position_dtype", "order_kind",
                                        "order_limit",
                                    )
                                },
                                default=manager._json_default,
                            )
                        except Exception:
                            result_envelope = None

                    opidx = await writer(
                        payload, data_id, generated_table_name,
                        is_deep_cache=store_deep, schema=schema,
                        table_scope=scope, base_fingerprint=store_fp,
                        result_envelope=result_envelope,
                        cache_kind=cache_kind, ref_schema=ref_schema,
                        ref_table=ref_table, involved_cols=involved_cols,
                        generated_cols=generated_cols, result_cols=result_cols,
                        owns_table=owns_table, epoch=epoch,
                        order_schema=order_schema, order_table=order_table,
                        order_position_dtype=order_position_dtype,
                        order_kind=order_kind, order_limit=order_limit,
                    )
                    if cache_kind == "actual" and actual_payload is not None and backend:
                        try:
                            await backend.execute(
                                f"INSERT INTO {backend.cache_payloads_table} "
                                f"(data_id, opidx, format, payload) "
                                f"VALUES ({backend.placeholder(1)}, {backend.placeholder(2)}, "
                                f"{backend.placeholder(3)}, {backend.placeholder(4)})",
                                data_id, opidx, actual_format,
                                manager._payload_for_backend(actual_payload, backend),
                            )
                        except Exception as exc:
                            logger.warning(
                                "[cache] actual payload store failed for %s data_id=%s opidx=%s: %s",
                                payload["method_name"], data_id, opidx, exc,
                            )

                # Generated columns land on the physical base table; keep the
                # public view's column list in sync so raw SELECT * sees them.
                if (
                    backend
                    and not is_error
                    and isinstance(result, dict)
                    and not result.get("owns_table", False)
                    and (
                        result.get("generated_cols")
                        or result.get("new_columns")
                        or result.get("flag_column")
                    )
                ):
                    uploader = getattr(mf, "_uploader", None)
                    if uploader is not None:
                        try:
                            await uploader._refresh_public_view(data_id)
                        except Exception as exc:
                            logger.warning(
                                "[cache] public view refresh failed for data_id=%s: %s",
                                data_id, exc,
                            )

                if store_deep and cache_kind == "actual":
                    logger.info(
                        "[cache] STORE %s.%s data_id=%s (actual payload)",
                        payload["class_name"], payload["method_name"], data_id,
                    )
                elif store_deep and cache_kind == "ref":
                    logger.info(
                        "[cache] STORE %s.%s data_id=%s → %s.%s (ref)",
                        payload["class_name"], payload["method_name"],
                        data_id, ref_schema, ref_table,
                    )
                elif store_deep and generated_table_name:
                    logger.info(
                        "[cache] STORE %s.%s data_id=%s → %s.%s (deep)",
                        payload["class_name"], payload["method_name"],
                        data_id, schema, generated_table_name,
                    )
                elif not store_deep:
                    logger.debug(
                        "[cache] STORE %s.%s data_id=%s (signature-only)",
                        payload["class_name"], payload["method_name"], data_id,
                    )
                if isinstance(result, dict):
                    result["_cache"] = {
                        "opidx": opidx,
                        "from_cache": False,
                        "assigned": False,
                    }
                return result
            return async_wrapper
        else:
            logger.warning(
                "record_call applied to sync function %s; caching is only "
                "supported for coroutine functions",
                getattr(func, "__qualname__", func),
            )

            @wraps(func)
            def sync_wrapper(self, *args, **kwargs):
                return func(self, *args, **kwargs)
            return sync_wrapper


record_call = CacheManager()
