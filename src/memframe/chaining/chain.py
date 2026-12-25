"""Immutable, lazy operation graph handles for dataset chaining."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from memframe.exceptions import OperationError
from memframe.utils.async_sync import async_to_sync


@dataclass
class ChainNode:
    node_id: str
    op: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any] = field(default_factory=dict)
    parent_id: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class ChainGraph:
    """Recorded calls plus parent links; root is the source ContextManager."""

    def __init__(self, root: Any):
        self.root = root
        self.nodes: dict[str, ChainNode] = {}

    def add_node(
        self,
        parent_id: str | None,
        op: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        meta: dict[str, Any] | None = None,
    ) -> ChainNode:
        node_id = f"n{len(self.nodes)}"
        node = ChainNode(
            node_id=node_id,
            op=op,
            args=tuple(args),
            kwargs=kwargs,
            parent_id=parent_id,
            meta=dict(meta or {}),
        )
        self.nodes[node_id] = node
        return node

    def path(self, node_id: str | None) -> list[ChainNode]:
        nodes: list[ChainNode] = []
        while node_id is not None:
            node = self.nodes[node_id]
            nodes.append(node)
            node_id = node.parent_id
        nodes.reverse()
        return nodes


def _has_wrapper_op(root: Any, name: str) -> bool:
    try:
        root._lazy_init_wrappers()
    except AttributeError:
        return False
    return any(hasattr(wrapper, name) for wrapper in root._wrappers)


class ChainDT:
    """Lazy access to the ``ctx.dt.*`` datetime namespace."""

    def __init__(self, chain: "Chain"):
        self._chain = chain

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)

        def record(*args: Any, **kwargs: Any) -> Chain:
            node = self._chain._graph.add_node(
                self._chain._node_id,
                name,
                args,
                dict(kwargs),
                meta={"namespace": "dt"},
            )
            return Chain(self._chain._graph.root, self._chain._graph, node.node_id)

        record.__name__ = name
        return record


class ChainGroupBy:
    """Lazy group-by builder; window builders nest through ``rolling``/etc."""

    def __init__(
        self,
        chain: "Chain",
        group_cols: list[str],
        window_spec: dict[str, Any] | None = None,
    ):
        self._chain = chain
        self._group_cols = group_cols
        self._window_spec = window_spec

    def _validate_target(self, name: str) -> None:
        try:
            builder = self._chain._graph.root.groupby(*self._group_cols)
            if self._window_spec is not None:
                factory = getattr(builder, self._window_spec["kind"])
                builder = factory(
                    *self._window_spec["args"],
                    **self._window_spec["kwargs"],
                )
            if not hasattr(builder, name):
                raise AttributeError(
                    f"'GroupBy' object has no attribute {name!r}"
                )
        except AttributeError:
            raise
        except Exception:
            # Runtime keeps the authoritative validation when root setup
            # cannot build a builder (e.g. wrapper construction side effects).
            pass

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in ("rolling", "expanding", "ewm"):
            def window(*args: Any, **kwargs: Any) -> ChainGroupBy:
                return ChainGroupBy(
                    self._chain,
                    self._group_cols,
                    {"kind": name, "args": args, "kwargs": dict(kwargs)},
                )

            window.__name__ = name
            return window

        self._validate_target(name)

        def record(*args: Any, **kwargs: Any) -> Chain:
            meta = {
                "namespace": "groupby",
                "group_cols": list(self._group_cols),
            }
            if self._window_spec is not None:
                meta["window"] = self._window_spec
            node = self._chain._graph.add_node(
                self._chain._node_id,
                name,
                args,
                dict(kwargs),
                meta=meta,
            )
            return Chain(self._chain._graph.root, self._chain._graph, node.node_id)

        record.__name__ = name
        return record


class Chain:
    """Lazy chain handle; each recorded call returns a new handle."""

    def __init__(
        self,
        root: Any,
        graph: ChainGraph | None = None,
        node_id: str | None = None,
    ):
        self._graph = graph if graph is not None else ChainGraph(root)
        self._node_id = node_id

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name == "dt":
            return ChainDT(self)
        if name == "groupby":
            def groupby(*columns: str) -> ChainGroupBy:
                if not columns:
                    raise ValueError("Must provide at least one group-by column.")
                return ChainGroupBy(self, list(columns))

            return groupby
        if not _has_wrapper_op(self._graph.root, name):
            raise AttributeError(
                f"'Chain' object has no attribute {name!r}"
            )

        def record(*args: Any, **kwargs: Any) -> Chain:
            node = self._graph.add_node(
                self._node_id, name, args, dict(kwargs)
            )
            return Chain(self._graph.root, self._graph, node.node_id)

        record.__name__ = name
        return record

    def assign(self, name: str, op: str, *args: Any, **kwargs: Any) -> "Chain":
        """Record a single-column operation adopted as column ``name``."""
        if not isinstance(name, str) or not name:
            raise TypeError("column name must be a non-empty string")
        if not isinstance(op, str) or not op:
            raise TypeError("assignment operation must be a non-empty string")
        node = self._graph.add_node(
            self._node_id,
            f"assign:{op}",
            (),
            {},
            meta={
                "namespace": "assign",
                "target": name,
                "op": op,
                "args": args,
                "kwargs": dict(kwargs),
            },
        )
        return Chain(self._graph.root, self._graph, node.node_id)

    async def arun(self) -> Any:
        """Execute the path to this node and return the public result."""
        if getattr(self._graph.root.memframe, "sql_builder", False):
            return await self.ato_sql()
        from memframe.chaining.executor import execute_chain

        return await execute_chain(self._graph, self._node_id)

    async def ato_sql(self) -> str:
        """Compile the lazy chain into a standalone SQL query."""
        from memframe.sqlbuilder.chain import compile_chain

        return await compile_chain(self._graph, self._node_id)

    @async_to_sync
    async def to_sql(self) -> str:
        """Synchronous form of :meth:`ato_sql`."""
        return await self.ato_sql()

    @async_to_sync
    async def run(self) -> Any:
        """Synchronous form of :meth:`arun`."""
        return await self.arun()

    async def acollect(self):
        """Execute the chain and retain the result as a registered dataset."""
        if getattr(self._graph.root.memframe, "sql_builder", False):
            raise OperationError(
                "collect() is not supported in sql_builder mode; use to_sql()"
            )
        from memframe.chaining.executor import collect_chain

        return await collect_chain(self._graph, self._node_id)

    @async_to_sync
    async def collect(self):
        """Synchronous form of :meth:`acollect`."""
        return await self.acollect()

    async def arun_many(self, *others: "Chain") -> list[Any]:
        """Execute several branches together, sharing their common prefix."""
        from memframe.chaining.executor import execute_chains

        chains = (self, *others)
        for chain in chains:
            if not isinstance(chain, Chain) or chain._graph is not self._graph:
                raise OperationError(
                    "run_many requires Chain handles from the same ctx.chain() root."
                )
        if getattr(self._graph.root.memframe, "sql_builder", False):
            return [await chain.ato_sql() for chain in chains]
        return await execute_chains(self._graph, [c._node_id for c in chains])

    @async_to_sync
    async def run_many(self, *others: "Chain") -> list[Any]:
        """Synchronous form of :meth:`arun_many`."""
        return await self.arun_many(*others)

    async def aclear_cache(self) -> None:
        """Drop persistent chain snapshots for this chain's root dataset."""
        from memframe.chaining.cache import ChainSnapshotStore

        store = ChainSnapshotStore(
            self._graph, getattr(self._graph.root.memframe, "_backend", None)
        )
        await store.clear()

    @async_to_sync
    async def clear_cache(self) -> None:
        """Synchronous form of :meth:`aclear_cache`."""
        return await self.aclear_cache()

    def __repr__(self) -> str:
        ops = ".".join(node.op for node in self._graph.path(self._node_id))
        return f"Chain({ops or '<root>'})"
