"""Execute recorded chains on an isolated working dataset."""

from __future__ import annotations

import inspect
import logging
from datetime import date, datetime
from typing import Any

from memframe.core.analytix._cache_flags import force_deep_cache_scope
from memframe.core.analytix._response import is_operation_response, unwrap_response
from memframe.core.analytix.inspection import make_table_ops
from memframe.core.analytix.selection import make_selection_ops
from memframe.core.indexing import MF_IDX, visible_columns
from memframe.core.ingestion.datatype_detector import _generate_6char_id
from memframe.db_manager.context import (
    ContextManager,
    _operation_meta,
    _public_value,
)
from memframe.exceptions import ConnectionNotReady, OperationError
from memframe.utils.helper import SQLIdentifierSanitizer

from .cache import ChainSnapshotStore, node_snapshot_key
from .chain import Chain, ChainGraph, ChainNode

logger = logging.getLogger("memFrame")

# Exact allowlist of operations proven not to mutate the source table. Unknown
# operations are cloned conservatively rather than risking source mutation.
_READ_ONLY_OPS = frozenset({
    # inspection
    "head", "tail", "sample", "info", "describe", "null_analysis",
    "data_quality_missing_values", "data_quality_completeness_score",
    "comprehensive_numeric_summary", "statistical_profile_report", "full_table",
    "columns", "dtypes", "shape", "values", "items", "iterrows", "itertuples",
    # selection
    "asof", "at", "iat", "get", "iloc", "select_dtypes",
    # table transforms that materialize new tables
    "dropna", "drop", "isna", "notna", "drop_duplicates", "duplicated",
    "sort_values", "merge", "join", "concat",
    # stats / reports
    "count", "min", "max", "mode", "unique", "nunique", "value_counts",
    "mean", "median", "sum", "std", "var", "sem", "mad", "iqr", "range",
    "skew", "kurtosis", "entropy", "quantile", "autocorr",
    "coefficient_of_variation", "outliers_iqr", "outliers_zscore",
    "corr", "cov", "proportions", "datetime_diff", "time_delta_stats",
    "event_rate", "time_unit_counts", "weekday_weekend_counts",
    "holiday_counts",
    # plots
    "bar", "bar_polar", "pie", "line", "scatter", "scatter_3d",
})


class _ChainContext(ContextManager):
    """ContextManager pinned to an arbitrary (table, schema) within a chain."""

    def __init__(self, memframe: Any, data_id: str, table: str, schema: str):
        super().__init__(memframe, data_id=data_id)
        self._working_table = table
        self._working_schema = schema
        self._table_override = table

    async def _get_active_context(self):
        return self._working_table, self._working_schema

    def switch(self, table: str, schema: str) -> None:
        self._working_table = table
        self._working_schema = schema
        self._table_override = table


def _canonical_op(root: Any, op: str) -> str:
    if op.startswith("a") and len(op) > 1:
        try:
            root._lazy_init_wrappers()
            for wrapper in root._wrappers:
                # Only strip the leading "a" when it really names an async
                # twin (e.g. amean), never natural a-prefixed ops like asin.
                if hasattr(wrapper, op) and inspect.iscoroutinefunction(
                    getattr(wrapper, op)
                ):
                    return op[1:]
        except AttributeError:
            pass
    return op


def _resolve_callable_on(obj: Any, op: str) -> tuple[Any, bool]:
    # Prefer the exact public name first: its unwrapped coroutine is the real
    # implementation and avoids collisions like sin vs asin / cos vs acos.
    names = [op, "a" + op]
    fallback = None
    for name in names:
        if not hasattr(obj, name):
            continue
        attr = getattr(obj, name)
        if inspect.iscoroutinefunction(attr):
            return attr, True
        unwrapped = inspect.unwrap(attr)
        if inspect.iscoroutinefunction(unwrapped):
            owner = getattr(attr, "__self__", None)
            if owner is not None:
                unwrapped = unwrapped.__get__(owner, type(owner))
            return unwrapped, True
        if callable(attr) and fallback is None:
            fallback = attr
    if fallback is not None:
        return fallback, False
    raise OperationError(f"Unknown chained operation: {op!r}")


def _find_method(ctx: ContextManager, op: str) -> tuple[Any, Any, bool]:
    """Return (wrapper, callable, is_coroutine) for an op, preferring async twins."""
    ctx._lazy_init_wrappers()
    for wrapper in ctx._wrappers:
        try:
            method, is_coro = _resolve_callable_on(wrapper, op)
            return wrapper, method, is_coro
        except OperationError:
            continue
    raise OperationError(f"Unknown chained operation: {op!r}")


def _bound_args(
    method: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any]:
    try:
        bound = inspect.signature(method).bind(*args, **kwargs)
        bound.apply_defaults()
        return dict(bound.arguments)
    except Exception:
        return dict(kwargs)


def _sql_literal(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    return str(value)


class ChainExecutor:
    def __init__(self, graph: ChainGraph, node_id: str, *, render_final: bool = True):
        self.graph = graph
        self.node_id = node_id
        self.root = graph.root
        self.mf = self.root.memframe
        self.backend = self.mf._backend
        self.render_final = render_final
        self.temp_data_ids: set[str] = set()
        self.temp_tables: set[tuple[str, str]] = set()
        self.temp_alias_ids: set[str] = set()
        self.children: list[ChainExecutor] = []
        self.store = ChainSnapshotStore(graph, self.backend)

    def _is_read_only_path(self, path: list[ChainNode]) -> bool:
        for node in path:
            if (node.meta or {}).get("namespace"):
                return False
            op = _canonical_op(self.graph.root, node.op)
            if op == "filter":
                create_flag = node.kwargs.get("create_flag", False)
                if len(node.args) > 3:
                    create_flag = node.args[3]
                if create_flag:
                    return False
                continue
            if op not in _READ_ONLY_OPS:
                return False
        return True

    async def _alloc_alias_id(self) -> str:
        for _ in range(100):
            data_id = _generate_6char_id()
            row = await self.backend.fetch_row(
                f"SELECT data_id FROM {self.backend.csv_registry_table} "
                f"WHERE data_id = {self.backend.placeholder(1)}",
                data_id,
            )
            if not row:
                return data_id
        raise OperationError("Could not allocate a temporary chain id.")

    async def _prepare(self, path: list[ChainNode] | None = None) -> _ChainContext:
        if self.backend is None or self.mf._pool is None:
            raise ConnectionNotReady("Not connected. Call await connect() first.")
        if path and self._is_read_only_path(path):
            await self.root._ensure_adapter()
            table, schema = await self.root._get_active_context()
            alias_id = await self._alloc_alias_id()
            self.temp_alias_ids.add(alias_id)
            return _ChainContext(self.mf, alias_id, table, schema)
        # ponytail: mutating/unknown chains snapshot the source server-side;
        # read-only chains use an alias and never copy the source table.
        clone = await self.mf._uploader._aupload_context(
            self.root, filename=f"chain_{_generate_6char_id()}"
        )
        clone_id = clone._data_id
        table, schema = await clone._get_active_context()
        self.temp_data_ids.add(clone_id)
        return _ChainContext(self.mf, clone_id, table, schema)

    async def _find_snapshot(
        self,
        path: list[ChainNode],
        stamp: tuple[str, int] | None,
        max_index: int,
    ) -> tuple[int, tuple[str, str] | None]:
        if stamp is None:
            return 0, None
        for index in range(max_index, -1, -1):
            key = node_snapshot_key(self.graph, path[index].node_id)
            hit = await self.store.lookup(key, stamp)
            if hit is not None:
                return index + 1, hit
        return 0, None

    async def _remember_snapshot(
        self,
        path: list[ChainNode],
        index: int,
        working: _ChainContext,
        stamp: tuple[str, int] | None,
    ) -> None:
        if stamp is None:
            return
        key = node_snapshot_key(self.graph, path[index].node_id)
        await self.store.store(key, stamp, working)

    async def _copy_snapshot(
        self,
        working: _ChainContext,
        snapshot: tuple[str, str],
        data_id: str,
    ) -> _ChainContext:
        await working._ensure_adapter()
        table, schema = snapshot
        select_sql = f"SELECT * FROM {self._qualified(schema, table)}"
        copy_table, copy_schema = await self._create_table_as(working, select_sql)
        return _ChainContext(self.mf, data_id, copy_table, copy_schema)

    async def execute(self) -> Any:
        path = self.graph.path(self.node_id)
        if not path:
            raise OperationError("Cannot run an empty chain.")
        working = await self._prepare(path)
        try:
            stamp = (
                await self.store.compute_stamp([path])
                if len(path) > 1
                else None
            )
            start, hit = await self._find_snapshot(
                path, stamp, len(path) - 2
            )
            if hit is not None:
                working = await self._copy_snapshot(
                    working, hit, working._data_id
                )
            with force_deep_cache_scope(True):
                for index, node in enumerate(path):
                    if index < start:
                        continue
                    terminal = self.render_final and index == len(path) - 1
                    result, working = await self._run_node(
                        node, working, terminal=terminal
                    )
                    if terminal:
                        return result
                    await self._remember_snapshot(
                        path, index, working, stamp
                    )
            return working if not self.render_final else None
        finally:
            await self._cleanup_all()

    async def resolve_context(self) -> _ChainContext:
        """Execute all nodes as relations and return the live working context."""
        path = self.graph.path(self.node_id)
        if not path:
            raise OperationError("Cannot resolve an empty chain.")
        working = await self._prepare(path)
        stamp = await self.store.compute_stamp([path])
        start, hit = await self._find_snapshot(path, stamp, len(path) - 1)
        if hit is not None:
            working = await self._copy_snapshot(
                working, hit, working._data_id
            )
        with force_deep_cache_scope(True):
            for index, node in enumerate(path):
                if index < start:
                    continue
                _, working = await self._run_node(node, working, terminal=False)
                await self._remember_snapshot(path, index, working, stamp)
        return working

    async def collect(self):
        """Execute all nodes as relations and persist the final table."""
        path = self.graph.path(self.node_id)
        if not path:
            raise OperationError("Cannot collect an empty chain.")
        working = await self._prepare(path)
        try:
            stamp = await self.store.compute_stamp([path])
            start, hit = await self._find_snapshot(
                path, stamp, len(path) - 1
            )
            if hit is not None:
                working = await self._copy_snapshot(
                    working, hit, working._data_id
                )
            with force_deep_cache_scope(True):
                for index, node in enumerate(path):
                    if index < start:
                        continue
                    _, working = await self._run_node(
                        node, working, terminal=False
                    )
                    await self._remember_snapshot(
                        path, index, working, stamp
                    )
                return await self.mf._uploader._aupload_context(
                    working, filename=f"chain_result_{_generate_6char_id()}"
                )
        finally:
            await self._cleanup_all()

    async def execute_many(self, node_ids: list[str | None]) -> list[Any]:
        """Run branches in one session, sharing valid snapshots across paths."""
        paths = [self.graph.path(node_id) for node_id in node_ids]
        if any(not path for path in paths):
            raise OperationError("Cannot run an empty chain.")
        if self.backend is None or self.mf._pool is None:
            raise ConnectionNotReady("Not connected. Call await connect() first.")
        if all(self._is_read_only_path(path) for path in paths):
            await self.root._ensure_adapter()
            clone_id = await self._alloc_alias_id()
            self.temp_alias_ids.add(clone_id)
            base_table, base_schema = await self.root._get_active_context()
        else:
            clone = await self.mf._uploader._aupload_context(
                self.root, filename=f"chain_{_generate_6char_id()}"
            )
            clone_id = clone._data_id
            base_table, base_schema = await clone._get_active_context()
            self.temp_data_ids.add(clone_id)
        session = _ChainContext(self.mf, clone_id, base_table, base_schema)
        results: list[Any] = [None] * len(paths)
        try:
            await session._ensure_adapter()
            stamp = (
                await self.store.compute_stamp(paths)
                if any(len(path) > 1 for path in paths)
                else None
            )
            with force_deep_cache_scope(True):
                for branch_index, path in enumerate(paths):
                    start, hit = await self._find_snapshot(
                        path, stamp, len(path) - 2
                    )
                    if hit is not None:
                        source_table, source_schema = hit
                    else:
                        source_table, source_schema = base_table, base_schema
                    copy_table, copy_schema = await self._create_table_as(
                        session,
                        f"SELECT * FROM {self._qualified(source_schema, source_table)}",
                    )
                    working = _ChainContext(
                        self.mf, clone_id, copy_table, copy_schema
                    )
                    for index, node in enumerate(path[:-1]):
                        if index < start:
                            continue
                        _, working = await self._run_node(
                            node, working, terminal=False
                        )
                        await self._remember_snapshot(
                            path, index, working, stamp
                        )
                    result, _ = await self._run_node(
                        path[-1], working, terminal=True
                    )
                    results[branch_index] = result
            return results
        finally:
            await self._cleanup_all()

    # ── node invocation ─────────────────────────────────────────────

    async def _target_for_node(self, working: _ChainContext, node: ChainNode):
        meta = node.meta or {}
        namespace = meta.get("namespace")
        if namespace == "dt":
            from memframe.wrappers.analytix.datetime import DateTimeWrapper

            target = DateTimeWrapper(working)
            return _resolve_callable_on(target, node.op)
        if namespace == "groupby":
            target = working.groupby(*meta.get("group_cols", []))
            window = meta.get("window")
            if window:
                factory = getattr(target, window["kind"])
                target = factory(
                    *window.get("args", ()),
                    **window.get("kwargs", {}),
                )
            return _resolve_callable_on(target, node.op)
        _, method, is_coro = _find_method(working, node.op)
        return method, is_coro

    async def _resolve_values(self, value: Any) -> Any:
        if isinstance(value, Chain):
            return await self._resolve_chain_context(value)
        if isinstance(value, list):
            return [await self._resolve_values(item) for item in value]
        if isinstance(value, tuple):
            return tuple([await self._resolve_values(item) for item in value])
        if isinstance(value, dict):
            return {
                key: await self._resolve_values(item)
                for key, item in value.items()
            }
        return value

    async def _resolve_chain_context(self, chain: Chain) -> _ChainContext:
        if chain._node_id is None:
            raise OperationError("Cannot use an empty chain as an operation input.")
        child = ChainExecutor(
            chain._graph, chain._node_id, render_final=False
        )
        self.children.append(child)
        return await child.resolve_context()

    async def _run_assign(
        self,
        node: ChainNode,
        working: _ChainContext,
        *,
        terminal: bool,
    ) -> tuple[Any, _ChainContext]:
        await working._ensure_adapter()
        meta = node.meta or {}
        target = meta.get("target")
        op = meta.get("op")
        args = await self._resolve_values(tuple(meta.get("args", ())))
        kwargs = await self._resolve_values(dict(meta.get("kwargs", {})))
        method, is_coro = await self._target_for_node(
            working,
            ChainNode(
                node_id=node.node_id,
                op=op,
                args=(),
                kwargs={},
                parent_id=node.parent_id,
                meta={},
            ),
        )
        raw = await method(*args, **kwargs) if is_coro else method(*args, **kwargs)
        if isinstance(raw, dict) and raw.get("is_error"):
            unwrap_response(raw)
        if not isinstance(raw, dict) or not is_operation_response(raw):
            raise OperationError(
                f"Chain assign '{op}' did not produce a generated column result."
            )
        adopt = getattr(working, "_aadopt_generated")
        adopted = await adopt(target, _operation_meta(raw))
        if terminal:
            if adopted is not None:
                return adopted, working
            return _public_value(
                raw, renderer=getattr(self.mf, "renderer", "inline"), owner=working
            ), working
        return None, working

    async def _run_node(
        self,
        node: ChainNode,
        working: _ChainContext,
        *,
        terminal: bool,
    ) -> tuple[Any, _ChainContext]:
        if (node.meta or {}).get("namespace") == "assign":
            return await self._run_assign(node, working, terminal=terminal)
        await working._ensure_adapter()
        op = _canonical_op(self.graph.root, node.op)
        method, is_coro = await self._target_for_node(working, node)
        args = await self._resolve_values(node.args)
        kwargs = await self._resolve_values(dict(node.kwargs))

        if not terminal and op == "sort_values":
            bound = _bound_args(method, args, kwargs)
            bound["return_ctx"] = True
            args, kwargs = (), bound

        raw = await method(*args, **kwargs) if is_coro else method(*args, **kwargs)

        if terminal:
            if isinstance(raw, ContextManager):
                return raw, working
            return _public_value(
                raw, renderer=getattr(self.mf, "renderer", "inline"), owner=working
            ), working

        if isinstance(raw, ContextManager):
            if raw._data_id:
                self.temp_data_ids.add(raw._data_id)
            table, schema = await raw._get_active_context()
            return None, _ChainContext(self.mf, raw._data_id, table, schema)

        if isinstance(raw, dict) and raw.get("is_error"):
            unwrap_response(raw)

        if isinstance(raw, dict):
            if raw.get("dataset_id"):
                data_id = raw["dataset_id"]
                self.temp_data_ids.add(data_id)
                ctx = ContextManager(self.mf, data_id=data_id)
                table, schema = await ctx._get_active_context()
                return None, _ChainContext(self.mf, data_id, table, schema)

            if op == "filter":
                return None, await self._materialize_filter(raw, working)
            if op in ("head", "tail"):
                return None, await self._materialize_limit(
                    op, node, method, working
                )
            if op in ("select_dtypes", "get"):
                return None, await self._materialize_projection(
                    op, raw, node, method, working
                )
            if op == "sample":
                return None, await self._materialize_sample(
                    node, method, working
                )
            if op == "asof":
                return None, await self._materialize_asof(
                    node, method, working
                )

            if op in ("rename", "update") and is_operation_response(raw):
                # These mutate the active working table in place without
                # declaring new_table metadata.
                return None, working

            new_table = raw.get("new_table")
            preferred_schema = None
            if not new_table and raw.get("cache_kind") == "ref":
                candidate = raw.get("ref_table")
                if candidate and candidate != working._working_table:
                    new_table = candidate
                    preferred_schema = raw.get("ref_schema")
            if new_table:
                if new_table == working._working_table:
                    return None, working
                found_schema = await self._find_schema(
                    working, new_table, preferred=preferred_schema
                )
                if found_schema:
                    self.temp_tables.add((found_schema, new_table))
                    target_table, target_schema = await self._ensure_indexed(
                        working, new_table, found_schema
                    )
                    working.switch(target_table, target_schema)
                    return None, working

            if not is_operation_response(raw):
                raise OperationError(
                    f"Chain step '{op}' returned an unsupported result."
                )
            raise OperationError(
                f"Chain step '{op}' produced a non-table result and cannot be chained."
            )

        raise OperationError(
            f"Chain step '{op}' produced a non-table result and cannot be chained."
        )

    # ── schema / SQL helpers ────────────────────────────────────────

    async def _find_schema(
        self, working: _ChainContext, table: str, preferred: str | None = None
    ) -> str | None:
        seen: set[str] = set()
        for schema in (
            preferred,
            working._working_schema,
            self.backend.cache_schema,
            self.backend.upload_schema,
        ):
            if not schema or schema in seen:
                continue
            seen.add(schema)
            if await working._adapter.table_exists(table, schema):
                return schema
        return None

    async def _columns(self, working: _ChainContext, table: str, schema: str) -> list[str]:
        types = await working._adapter.get_column_types(table, schema)
        return list(types.keys())

    async def _ensure_indexed(
        self, working: _ChainContext, table: str, schema: str
    ) -> tuple[str, str]:
        """Give derived tables (e.g. groupby aggregates) a positional index."""
        all_cols = await self._columns(working, table, schema)
        if MF_IDX in all_cols:
            return table, schema
        q = working._adapter.quote_identifier
        cols_sql = ", ".join(q(str(col)) for col in all_cols)
        idx_type = (
            "Int64"
            if getattr(self.backend, "backend", None) == "clickhouse"
            else "BIGINT"
        )
        select_sql = (
            f"SELECT {cols_sql}, "
            f"CAST(ROW_NUMBER() OVER () - 1 AS {idx_type}) AS {q(MF_IDX)} "
            f"FROM {self._qualified(schema, table)}"
        )
        return await self._create_table_as(working, select_sql)

    async def _create_table_as(
        self,
        working: _ChainContext,
        select_sql: str,
        params: tuple[Any, ...] = (),
    ) -> tuple[str, str]:
        schema = self.backend.cache_schema
        table = f"chain_{_generate_6char_id()}"
        while await working._adapter.table_exists(table, schema):
            table = f"chain_{_generate_6char_id()}"
        qualified = self.backend.qualify_table(schema, table)
        if getattr(self.backend, "backend", None) == "clickhouse":
            sql = (
                f"CREATE TABLE {qualified} ENGINE = MergeTree() ORDER BY tuple() "
                f"AS {select_sql}"
            )
        else:
            sql = f"CREATE TABLE {qualified} AS {select_sql}"
        await working._adapter.execute(sql, *params)
        self.temp_tables.add((schema, table))
        return table, schema

    def _qualified(self, schema: str, table: str) -> str:
        return self.backend.qualify_table(schema, table)

    def _select_exprs(
        self, working: _ChainContext, columns: list[str], *, with_idx: bool
    ) -> str:
        q = working._adapter.quote_identifier
        selected = list(dict.fromkeys(str(c) for c in columns))
        exprs = [q(c) for c in selected]
        if with_idx and MF_IDX not in selected:
            exprs.append(q(MF_IDX))
        return ", ".join(exprs)

    async def _materialize_filter(
        self, raw: dict[str, Any], working: _ChainContext
    ) -> _ChainContext:
        order_table = raw.get("order_table")
        if not order_table or raw.get("order_kind") != "filter":
            raise OperationError(
                "Chain filter result has no replayable selection table."
            )
        ref_table = raw.get("ref_table") or raw.get("new_table") or working._working_table
        ref_schema = raw.get("ref_schema") or working._working_schema
        order_schema = raw.get("order_schema") or self.backend.cache_schema
        columns = raw.get("result_cols") or raw.get("involved_cols") or []
        q = working._adapter.quote_identifier
        all_cols = await self._columns(working, ref_table, ref_schema)
        has_idx = MF_IDX in all_cols
        if not columns:
            columns = visible_columns(all_cols)
        selected = [str(c) for c in columns if str(c) != MF_IDX]
        select_cols = ", ".join(f"s.{q(c)}" for c in selected)
        if has_idx:
            select_cols = (
                f"{select_cols}, s.{q(MF_IDX)} AS {q(MF_IDX)}"
                if select_cols else f"s.{q(MF_IDX)} AS {q(MF_IDX)}"
            )
        join = ""
        order = ""
        if has_idx:
            join = (
                f" JOIN {self._qualified(order_schema, order_table)} o "
                f"ON s.{q(MF_IDX)} = o.{q(MF_IDX)}"
            )
            order = f" ORDER BY o.{q('position')}"
        select_sql = (
            f"SELECT {select_cols or '*'} "
            f"FROM {self._qualified(ref_schema, ref_table)} s{join}{order}"
        )
        table, schema = await self._create_table_as(working, select_sql)
        working.switch(table, schema)
        return working

    def _selected_columns(
        self,
        all_cols: list[str],
        columns: Any,
    ) -> tuple[list[str], bool]:
        has_idx = MF_IDX in all_cols
        if columns:
            requested = [columns] if isinstance(columns, str) else list(columns)
            selected = [
                str(c) for c in requested
                if str(c) in all_cols and str(c) != MF_IDX
            ]
        else:
            selected = [str(c) for c in visible_columns(all_cols)]
        return selected, has_idx

    async def _materialize_limit(
        self,
        op: str,
        node: ChainNode,
        method: Any,
        working: _ChainContext,
    ) -> _ChainContext:
        bound = _bound_args(method, node.args, node.kwargs)
        n = bound.get("n", 10)
        try:
            n = int(n)
        except (TypeError, ValueError):
            raise OperationError("n must be an integer")
        columns = bound.get("columns")
        source_table = working._working_table
        source_schema = working._working_schema
        all_cols = await self._columns(working, source_table, source_schema)
        selected, has_idx = self._selected_columns(all_cols, columns)
        cols_sql = self._select_exprs(working, selected, with_idx=has_idx)
        source = self._qualified(source_schema, source_table)
        q = working._adapter.quote_identifier
        if op == "head":
            order = f" ORDER BY {q(MF_IDX)}" if has_idx else ""
            select_sql = f"SELECT {cols_sql} FROM {source}{order} LIMIT {n}"
        else:
            inner = f"SELECT {cols_sql} FROM {source}"
            if has_idx:
                inner += f" ORDER BY {q(MF_IDX)} DESC"
            inner += f" LIMIT {n}"
            if has_idx:
                select_sql = (
                    f"SELECT * FROM ({inner}) AS chain_tail "
                    f"ORDER BY {q(MF_IDX)}"
                )
            else:
                select_sql = inner
        table, schema = await self._create_table_as(working, select_sql)
        working.switch(table, schema)
        return working

    async def _materialize_projection(
        self,
        op: str,
        raw: dict[str, Any],
        node: ChainNode,
        method: Any,
        working: _ChainContext,
    ) -> _ChainContext:
        source_table = working._working_table
        source_schema = working._working_schema
        all_cols = await self._columns(working, source_table, source_schema)
        has_idx = MF_IDX in all_cols
        q = working._adapter.quote_identifier

        lower_map = {str(c).lower(): str(c) for c in all_cols}
        exprs: list[str] = []
        if op == "select_dtypes":
            selected = [str(c) for c in (raw.get("selected_columns") or [])]
            exprs = [q(c) for c in selected if c != MF_IDX]
        else:
            bound = _bound_args(method, node.args, node.kwargs)
            keys = bound.get("keys", [])
            default = bound.get("default")
            if isinstance(keys, str):
                keys = [keys]
            for key in keys or []:
                key = str(key)
                actual = key if key in all_cols else lower_map.get(key.lower())
                if actual and actual != MF_IDX:
                    exprs.append(q(actual))
                elif default is None:
                    null_type = (
                        "Nullable(String)"
                        if getattr(self.backend, "backend", None) == "clickhouse"
                        else "TEXT"
                    )
                    exprs.append(f"CAST(NULL AS {null_type}) AS {q(key)}")
                else:
                    exprs.append(f"{_sql_literal(default)} AS {q(key)}")
        if has_idx:
            exprs.append(q(MF_IDX))
        if not exprs:
            raise OperationError(f"Chain step '{op}' selected no columns.")
        select_sql = (
            f"SELECT {', '.join(exprs)} FROM "
            f"{self._qualified(source_schema, source_table)}"
        )
        if has_idx:
            select_sql += f" ORDER BY {q(MF_IDX)}"
        table, schema = await self._create_table_as(working, select_sql)
        working.switch(table, schema)
        return working

    async def _materialize_sample(
        self,
        node: ChainNode,
        method: Any,
        working: _ChainContext,
    ) -> _ChainContext:
        bound = _bound_args(method, node.args, node.kwargs)
        n = bound.get("n", 10)
        try:
            n = int(n)
        except (TypeError, ValueError):
            raise OperationError("n must be an integer")
        columns = bound.get("columns")
        random_state = bound.get("random_state")
        source_table = working._working_table
        source_schema = working._working_schema
        all_cols = await self._columns(working, source_table, source_schema)
        selected, has_idx = self._selected_columns(all_cols, columns)
        cols_sql = self._select_exprs(working, selected, with_idx=has_idx)
        ops = make_table_ops(working._adapter)
        await ops._apply_random_seed(random_state)
        select_sql = (
            f"SELECT {cols_sql} FROM "
            f"{self._qualified(source_schema, source_table)} "
            f"{ops._random_order_sql()} LIMIT {n}"
        )
        table, schema = await self._create_table_as(working, select_sql)
        working.switch(table, schema)
        return working

    async def _materialize_asof(
        self,
        node: ChainNode,
        method: Any,
        working: _ChainContext,
    ) -> _ChainContext:
        bound = _bound_args(method, node.args, node.kwargs)
        where = bound.get("where")
        on = bound.get("on")
        subset = bound.get("subset")
        source_table = working._working_table
        source_schema = working._working_schema
        all_cols = await self._columns(working, source_table, source_schema)
        q = working._adapter.quote_identifier
        selection_ops = make_selection_ops(working._adapter)
        types = await working._adapter.get_column_types(source_table, source_schema)
        safe_on = SQLIdentifierSanitizer.sanitize(on)
        if safe_on not in types:
            raise OperationError(f"Column '{on}' does not exist")
        on_kind = selection_ops._classify_column_type(types[safe_on])
        if isinstance(where, (str, datetime, date)):
            where_values = [where]
        else:
            where_values = list(where or [])
        normalized = [
            selection_ops._normalize_asof_where_value(w, on_kind)
            for w in where_values
        ]
        if not normalized:
            raise OperationError("asof needs at least one where value")

        selected = [str(c) for c in visible_columns(all_cols)]
        has_idx = MF_IDX in all_cols
        cols_sql = self._select_exprs(working, selected, with_idx=has_idx)
        if subset is None:
            subset_cols = selected
        elif isinstance(subset, str):
            subset_cols = [subset]
        else:
            subset_cols = list(subset)
        subset_condition = " AND ".join(
            f"{q(str(c))} IS NOT NULL" for c in subset_cols
        )
        qualified = self._qualified(source_schema, source_table)
        branches: list[str] = []
        params: list[Any] = []
        for value in normalized:
            ph = working._adapter.placeholder(len(params) + 1)
            params.append(value)
            cond = f"{q(safe_on)} <= {ph}"
            if subset_condition:
                cond += f" AND {subset_condition}"
            branches.append(
                f"(SELECT {cols_sql} FROM {qualified} WHERE {cond} "
                f"ORDER BY {q(safe_on)} DESC LIMIT 1)"
            )
        select_sql = " UNION ALL ".join(branches)
        table, schema = await self._create_table_as(
            working, select_sql, tuple(params)
        )
        working.switch(table, schema)
        return working

    # ── cleanup ─────────────────────────────────────────────────────

    async def _cleanup(self) -> None:
        for data_id in list(self.temp_data_ids):
            try:
                await self.mf.adelete_table(data_id)
            except Exception as exc:
                logger.warning("chain cleanup failed for dataset %s: %s", data_id, exc)
        for alias_id in list(self.temp_alias_ids):
            try:
                await self.mf._aclear_cache(alias_id)
            except Exception as exc:
                logger.warning("chain cleanup failed for alias %s: %s", alias_id, exc)
        for schema, table in list(self.temp_tables):
            try:
                qualified = self.backend.qualify_table(schema, table)
                if await self.backend.table_exists(qualified):
                    await self.backend.drop_table(qualified)
            except Exception as exc:
                logger.warning(
                    "chain cleanup failed for table %s.%s: %s", schema, table, exc
                )

    async def _cleanup_all(self) -> None:
        await self._cleanup()
        for child in self.children:
            try:
                await child._cleanup_all()
            except Exception as exc:
                logger.warning("nested chain cleanup failed: %s", exc)


async def execute_chain(graph: ChainGraph, node_id: str | None) -> Any:
    if node_id is None:
        raise OperationError("Cannot run an empty chain.")
    return await ChainExecutor(graph, node_id).execute()


async def collect_chain(graph: ChainGraph, node_id: str | None) -> Any:
    if node_id is None:
        raise OperationError("Cannot collect an empty chain.")
    return await ChainExecutor(graph, node_id).collect()


async def execute_chains(
    graph: ChainGraph, node_ids: list[str | None]
) -> list[Any]:
    if not node_ids:
        return []
    return await ChainExecutor(graph, node_ids[0]).execute_many(node_ids)
