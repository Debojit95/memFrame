"""Persistent snapshots for materialized chain nodes.

Snapshots reuse the existing registry schema with one small table created
lazily on first use. A snapshot is valid while the root table's fingerprint
and cache epoch (and those of any chain/context inputs) are unchanged.
"""

from __future__ import annotations

import hashlib
import logging
import time
from typing import Any

from memframe.cache.cache_manager import record_call
from memframe.db_manager.context import ContextManager

from .chain import Chain, ChainGraph

logger = logging.getLogger("memFrame")

SNAPSHOT_TABLE = "memframe_chain_snapshots"
MAX_SNAPSHOTS_PER_ROOT = 64


def _qtable(backend) -> str:
    schema = backend.registry_schema
    if getattr(backend, "backend", None) == "clickhouse":
        return f"`{schema}`.`{SNAPSHOT_TABLE}`"
    return f'{schema}."{SNAPSHOT_TABLE}"'


async def ensure_chain_snapshot_table(backend) -> None:
    qtable = _qtable(backend)
    if getattr(backend, "backend", None) == "clickhouse":
        sql = f"""
            CREATE TABLE IF NOT EXISTS {qtable} (
                source_data_id String,
                root_key String,
                path_key String,
                schema Nullable(String),
                table_name Nullable(String),
                fingerprint Nullable(String),
                epoch Int64,
                version Int64
            ) ENGINE = MergeTree()
            ORDER BY (root_key, path_key)
        """
    else:
        sql = f"""
            CREATE TABLE IF NOT EXISTS {qtable} (
                source_data_id TEXT NOT NULL,
                root_key TEXT NOT NULL,
                path_key TEXT NOT NULL,
                schema TEXT,
                table_name TEXT,
                fingerprint TEXT,
                epoch BIGINT,
                version BIGINT,
                PRIMARY KEY (root_key, path_key)
            )
        """
    await backend.execute(sql)


def _root_data_id(mf: Any, root: Any) -> str | None:
    return getattr(root, "_data_id", None) or getattr(mf, "_active_id", None)


def _root_key(root: ContextManager) -> str:
    mf = getattr(root, "memframe", None)
    backend = getattr(mf, "_backend", None)
    backend_name = getattr(backend, "backend", "")
    cache_key = getattr(root, "cache_key", None)
    value = cache_key() if callable(cache_key) else repr(root)
    return record_call._signature([backend_name, value])


def _normalize_arg(value: Any) -> Any:
    if isinstance(value, Chain):
        return {
            "__chain__": [
                _root_key(value._graph.root),
                node_snapshot_key(value._graph, value._node_id),
            ]
        }
    if isinstance(value, ContextManager):
        return {
            "__context__": [
                _root_key(value),
                getattr(value, "_data_id", None),
                getattr(value, "_table_override", None),
            ]
        }
    if isinstance(value, list):
        return [_normalize_arg(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_normalize_arg(item) for item in value)
    if isinstance(value, dict):
        return {key: _normalize_arg(item) for key, item in value.items()}
    return value


def node_snapshot_key(graph: ChainGraph, node_id: str | None) -> str:
    if node_id is None:
        return _root_key(graph.root)
    cache = getattr(graph, "_snapshot_keys", None)
    if cache is None:
        cache = {}
        graph._snapshot_keys = cache
    if node_id in cache:
        return cache[node_id]
    node = graph.nodes[node_id]
    parent = (
        _root_key(graph.root)
        if node.parent_id is None
        else node_snapshot_key(graph, node.parent_id)
    )
    payload = {
        "op": node.op,
        "args": _normalize_arg(node.args),
        "kwargs": _normalize_arg(node.kwargs),
        "meta": _normalize_arg(node.meta),
    }
    signature = record_call._signature(payload)
    key = hashlib.sha256(
        f"{parent}|{signature}".encode("utf-8")
    ).hexdigest()
    cache[node_id] = key
    return key


def _collect_contexts(graph: ChainGraph, paths) -> list[ContextManager]:
    found: list[ContextManager] = []
    seen: set[str] = set()

    def add(ctx: ContextManager) -> None:
        if not isinstance(ctx, ContextManager):
            return
        key = _root_key(ctx)
        if key not in seen:
            seen.add(key)
            found.append(ctx)

    def walk(value: Any) -> None:
        if isinstance(value, Chain):
            add(value._graph.root)
        elif isinstance(value, ContextManager):
            add(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)

    add(graph.root)
    for path in paths:
        for node in path:
            walk(node.args)
            walk(node.kwargs)
    return found


class ChainSnapshotStore:
    def __init__(self, graph: ChainGraph, backend: Any):
        self.graph = graph
        self.backend = backend
        self.root = graph.root
        self.mf = getattr(self.root, "memframe", None)
        self.source_data_id = _root_data_id(self.mf, self.root)
        self.root_key = _root_key(self.root) if self.root is not None else None
        self.enabled = bool(backend is not None and self.source_data_id)
        self._table_ready = False

    async def ensure_table(self) -> bool:
        if not self.enabled:
            return False
        if self._table_ready:
            return True
        try:
            await ensure_chain_snapshot_table(self.backend)
            self._table_ready = True
        except Exception as exc:
            logger.warning("chain snapshot table unavailable: %s", exc)
            self.enabled = False
        return self.enabled

    async def compute_stamp(self, paths) -> tuple[str, int] | None:
        if not await self.ensure_table():
            return None
        entries = []
        root_epoch = 0
        for ctx in _collect_contexts(self.graph, paths):
            try:
                table, schema = await ctx._get_active_context()
                fingerprint = await record_call.fingerprint(
                    self.backend, table, schema
                )
                if fingerprint is None:
                    return None
                data_id = (
                    getattr(ctx, "_data_id", None)
                    or getattr(getattr(ctx, "memframe", None), "_active_id", None)
                    or ""
                )
                epoch = await record_call._current_epoch(
                    self.backend, data_id
                ) if data_id else 0
                entries.append([
                    _root_key(ctx), fingerprint, int(epoch or 0)
                ])
                if ctx is self.graph.root:
                    root_epoch = int(epoch or 0)
            except Exception as exc:
                logger.warning("chain snapshot stamp failed: %s", exc)
                return None
        if not entries:
            return None
        digest = hashlib.sha256(
            record_call._signature(entries).encode("utf-8")
        ).hexdigest()
        return digest, root_epoch

    async def lookup(
        self, path_key: str, stamp: tuple[str, int] | None
    ) -> tuple[str, str] | None:
        if not self.enabled or stamp is None:
            return None
        if not await self.ensure_table():
            return None
        fingerprint, epoch = stamp
        qtable = _qtable(self.backend)
        ph = self.backend.placeholder
        try:
            rows = await self.backend.fetch(
                f"SELECT schema, table_name, fingerprint, epoch "
                f"FROM {qtable} "
                f"WHERE root_key = {ph(1)} AND path_key = {ph(2)} "
                f"ORDER BY version DESC LIMIT 1",
                self.root_key,
                path_key,
            )
        except Exception as exc:
            logger.warning("chain snapshot lookup failed: %s", exc)
            return None
        if not rows:
            return None
        row = rows[0]
        schema = row.get("schema") if isinstance(row, dict) else row[0]
        table_name = row.get("table_name") if isinstance(row, dict) else row[1]
        stored_fp = row.get("fingerprint") if isinstance(row, dict) else row[2]
        stored_epoch = row.get("epoch") if isinstance(row, dict) else row[3]
        if (
            not schema
            or not table_name
            or stored_fp != fingerprint
            or int(stored_epoch or 0) != int(epoch)
        ):
            return None
        try:
            if not await self.backend.table_exists(
                self.backend.qualify_table(schema, table_name)
            ):
                return None
        except Exception:
            return None
        return str(table_name), str(schema)

    async def store(
        self,
        path_key: str,
        stamp: tuple[str, int] | None,
        working: Any,
    ) -> None:
        if not self.enabled or stamp is None:
            return
        if not await self.ensure_table():
            return
        fingerprint, epoch = stamp
        cache_schema = self.backend.cache_schema
        table_name = f"mfsnap_{path_key[:16]}"
        dst = self.backend.qualify_table(cache_schema, table_name)
        src = self.backend.qualify_table(
            working._working_schema, working._working_table
        )
        try:
            if await self.backend.table_exists(dst):
                await self.backend.drop_table(dst)
            if getattr(self.backend, "backend", None) == "clickhouse":
                sql = (
                    f"CREATE TABLE {dst} ENGINE = MergeTree() ORDER BY tuple() "
                    f"AS SELECT * FROM {src}"
                )
            else:
                sql = f"CREATE TABLE {dst} AS SELECT * FROM {src}"
            await self.backend.execute(sql)
        except Exception as exc:
            logger.warning("chain snapshot store failed: %s", exc)
            return

        qtable = _qtable(self.backend)
        ph = self.backend.placeholder
        version = time.time_ns()
        try:
            if getattr(self.backend, "backend", None) != "clickhouse":
                await self.backend.execute(
                    f"DELETE FROM {qtable} WHERE root_key = {ph(1)} "
                    f"AND path_key = {ph(2)}",
                    self.root_key,
                    path_key,
                )
            await self.backend.execute(
                f"INSERT INTO {qtable} "
                f"(source_data_id, root_key, path_key, schema, table_name, "
                f"fingerprint, epoch, version) "
                f"VALUES ({ph(1)}, {ph(2)}, {ph(3)}, {ph(4)}, {ph(5)}, "
                f"{ph(6)}, {ph(7)}, {ph(8)})",
                self.source_data_id,
                self.root_key,
                path_key,
                cache_schema,
                table_name,
                fingerprint,
                int(epoch),
                version,
            )
            await self._prune()
        except Exception as exc:
            logger.warning("chain snapshot metadata store failed: %s", exc)

    async def _prune(self) -> None:
        qtable = _qtable(self.backend)
        ph = self.backend.placeholder
        rows = await self.backend.fetch(
            f"SELECT schema, table_name, version FROM {qtable} "
            f"WHERE root_key = {ph(1)} ORDER BY version DESC",
            self.root_key,
        )
        if len(rows) <= MAX_SNAPSHOTS_PER_ROOT:
            return
        stale = rows[MAX_SNAPSHOTS_PER_ROOT:]
        for row in stale:
            schema = row.get("schema") if isinstance(row, dict) else row[0]
            table_name = row.get("table_name") if isinstance(row, dict) else row[1]
            version = row.get("version") if isinstance(row, dict) else row[2]
            if table_name:
                try:
                    qualified = self.backend.qualify_table(
                        schema or self.backend.cache_schema, table_name
                    )
                    if await self.backend.table_exists(qualified):
                        await self.backend.drop_table(qualified)
                except Exception:
                    pass
            try:
                if getattr(self.backend, "backend", None) == "clickhouse":
                    await self.backend.execute(
                        f"ALTER TABLE {qtable} DELETE WHERE root_key = {ph(1)} "
                        f"AND version = {ph(2)} SETTINGS mutations_sync = 1",
                        self.root_key,
                        version,
                    )
                else:
                    await self.backend.execute(
                        f"DELETE FROM {qtable} WHERE root_key = {ph(1)} "
                        f"AND version = {ph(2)}",
                        self.root_key,
                        version,
                    )
            except Exception:
                pass

    async def clear(self) -> None:
        if not self.enabled:
            return
        if not await self.ensure_table():
            return
        await clear_chain_snapshots_for_root(
            self.backend, self.source_data_id, root_key=self.root_key
        )


async def clear_chain_snapshots_for_root(
    backend: Any,
    source_data_id: str | None,
    root_key: str | None = None,
) -> None:
    if backend is None or not source_data_id:
        return
    qtable = _qtable(backend)
    try:
        if not await backend.table_exists(qtable):
            return
    except Exception:
        return
    ph = backend.placeholder
    where = f"source_data_id = {ph(1)}"
    params: list[Any] = [source_data_id]
    if root_key is not None:
        where += f" AND root_key = {ph(2)}"
        params.append(root_key)
    try:
        rows = await backend.fetch(
            f"SELECT schema, table_name FROM {qtable} WHERE {where}",
            *params,
        )
    except Exception:
        rows = []
    for row in rows:
        schema = row.get("schema") if isinstance(row, dict) else row[0]
        table_name = row.get("table_name") if isinstance(row, dict) else row[1]
        if not table_name:
            continue
        try:
            qualified = backend.qualify_table(
                schema or backend.cache_schema, table_name
            )
            if await backend.table_exists(qualified):
                await backend.drop_table(qualified)
        except Exception:
            pass
    try:
        if getattr(backend, "backend", None) == "clickhouse":
            await backend.execute(
                f"ALTER TABLE {qtable} DELETE WHERE {where} "
                f"SETTINGS mutations_sync = 1",
                *params,
            )
        else:
            await backend.execute(
                f"DELETE FROM {qtable} WHERE {where}", *params
            )
    except Exception as exc:
        logger.warning("chain snapshot cleanup failed: %s", exc)


async def clear_chain_snapshots_for_source(
    backend: Any, source_data_id: str | None
) -> None:
    await clear_chain_snapshots_for_root(backend, source_data_id)



__all__ = [
    "ChainSnapshotStore",
    "ensure_chain_snapshot_table",
    "node_snapshot_key",
    "clear_chain_snapshots_for_root",
    "clear_chain_snapshots_for_source",
    "SNAPSHOT_TABLE",
]
