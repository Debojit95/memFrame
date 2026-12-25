"""Registration and dispatch for sql_builder mode compilers."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Callable, Dict, FrozenSet, Mapping, Optional, Tuple

from memframe.exceptions import OperationError
from memframe.sqlbuilder.context import CompilerContext
from memframe.sqlbuilder.query import Relation, from_table, render_relation
from memframe.utils.async_sync import async_to_sync

CompilerCallable = Callable[..., Any]
CompileKey = Tuple[str, str]

_COMPILERS: Dict[CompileKey, CompilerCallable] = {}
# Raw SQL execution and cache administration stay normal in builder mode.
_PASSTHROUGH_OPERATIONS: FrozenSet[str] = frozenset(
    {
        "arun_sql",
        "run_sql",
        "aclear_sql_cache",
        "clear_sql_cache",
    }
)


@dataclass(frozen=True)
class CompileOptions:
    """Namespace/builder state attached to one compilation request."""

    namespace: str = "context"
    group_cols: Tuple[str, ...] = ()
    window: Optional[Mapping[str, Any]] = None

    def __post_init__(self) -> None:
        if not isinstance(self.namespace, str) or not self.namespace:
            raise ValueError("namespace must be a non-empty string")
        object.__setattr__(
            self, "group_cols", tuple(str(column) for column in self.group_cols)
        )
        if self.window is not None:
            window = dict(self.window)
            if "args" in window:
                window["args"] = tuple(window["args"])
            if "kwargs" in window:
                window["kwargs"] = dict(window["kwargs"])
            object.__setattr__(self, "window", MappingProxyType(window))


@dataclass(frozen=True)
class CompileState:
    """Prepared read-only context plus the relation currently being compiled."""

    context: CompilerContext
    relation: Relation
    namespace: str = "context"
    group_cols: Tuple[str, ...] = ()
    window: Optional[Mapping[str, Any]] = None

    def with_relation(self, relation: Relation) -> "CompileState":
        return replace(self, relation=relation)


def _validate_namespace(namespace: Any) -> str:
    if not isinstance(namespace, str) or not namespace:
        raise ValueError("namespace must be a non-empty string")
    return namespace


def register_operation(*names: str, namespace: str = "context"):
    """Register a compiler callable for public operation names in a namespace."""
    if not names:
        raise ValueError("register_operation needs at least one operation name")
    resolved_namespace = _validate_namespace(namespace)
    for name in names:
        if not isinstance(name, str) or not name:
            raise ValueError("operation names must be non-empty strings")

    def decorator(func: CompilerCallable) -> CompilerCallable:
        for name in names:
            key = (resolved_namespace, name)
            existing = _COMPILERS.get(key)
            if existing is not None and existing is not func:
                raise RuntimeError(
                    f"sql_builder operation {name!r} in namespace "
                    f"{resolved_namespace!r} is already registered"
                )
            _COMPILERS[key] = func
        return func

    return decorator


def is_registered(operation: str, *, namespace: str = "context") -> bool:
    """Return whether ``operation`` has a builder compiler in ``namespace``."""
    return (namespace, operation) in _COMPILERS


def is_passthrough(operation: str) -> bool:
    """Return whether ``operation`` bypasses builder mode."""
    return operation in _PASSTHROUGH_OPERATIONS


def registered_operations(*, namespace: Optional[str] = None) -> FrozenSet[str]:
    """Return registered operation names, optionally filtered by namespace."""
    return frozenset(
        name
        for ns, name in _COMPILERS
        if namespace is None or ns == namespace
    )


def _lookup(namespace: str, operation: str) -> CompilerCallable:
    func = _COMPILERS.get((namespace, operation))
    if func is None:
        raise OperationError(
            f"Operation {operation!r} is not supported in sql_builder mode yet"
        )
    return func


async def acompile_relation(
    state: CompileState,
    operation: str,
    *args: Any,
    **kwargs: Any,
) -> Relation:
    """Compile one operation and return its intermediate Relation."""
    func = _lookup(state.namespace, operation)
    result = func(state, *args, **kwargs)
    if inspect.isawaitable(result):
        result = await result
    if not isinstance(result, Relation):
        raise OperationError(
            f"sql_builder compiler for {operation!r} returned an unsupported "
            f"result type: {type(result).__name__}"
        )
    return result


async def acompile_state(
    state: CompileState,
    operation: str,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Compile one operation from an already prepared state."""
    result = await acompile_relation(state, operation, *args, **kwargs)
    return render_relation(result)


async def _prepare_state(
    context_manager: Any,
    options: CompileOptions,
) -> CompileState:
    cctx = CompilerContext(context_manager)
    await cctx.prepare()
    metadata = await cctx.source_metadata()
    relation = from_table(
        metadata.qualified_name,
        metadata.columns,
        cctx.dialect,
    )
    return CompileState(
        context=cctx,
        relation=relation,
        namespace=options.namespace,
        group_cols=options.group_cols,
        window=options.window,
    )


async def acompile_operation(
    context_manager: Any,
    operation: str,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Asynchronously compile an analytics operation without executing it."""
    _lookup("context", operation)
    state = await _prepare_state(context_manager, CompileOptions())
    return await acompile_state(state, operation, *args, **kwargs)


async def acompile_operation_with_options(
    context_manager: Any,
    operation: str,
    options: CompileOptions,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Compile a namespaced builder operation with prepared context state."""
    _lookup(options.namespace, operation)
    state = await _prepare_state(context_manager, options)
    return await acompile_state(state, operation, *args, **kwargs)


async def _compile_operation_async(
    context_manager: Any,
    operation: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    return await acompile_operation(
        context_manager, operation, *args, **kwargs
    )


_compile_operation_sync = async_to_sync(_compile_operation_async)


def compile_operation(
    context_manager: Any,
    operation: str,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Synchronously compile an analytics operation without executing it."""
    return _compile_operation_sync(
        context_manager, operation, args, kwargs
    )


async def _compile_operation_with_options_async(
    context_manager: Any,
    operation: str,
    options: CompileOptions,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    return await acompile_operation_with_options(
        context_manager, operation, options, *args, **kwargs
    )


_compile_operation_with_options_sync = async_to_sync(
    _compile_operation_with_options_async
)


def compile_operation_with_options(
    context_manager: Any,
    operation: str,
    options: CompileOptions,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Synchronously compile a namespaced builder operation."""
    return _compile_operation_with_options_sync(
        context_manager, operation, options, args, kwargs
    )


def make_operation_callable(
    context_manager: Any,
    operation: str,
    *,
    is_async: bool = False,
) -> Callable[..., Any]:
    """Build the public callable returned from ``ContextManager`` in builder mode."""
    if is_async:
        async def caller(*args: Any, **kwargs: Any) -> Any:
            return await acompile_operation(
                context_manager, operation, *args, **kwargs
            )
    else:
        def caller(*args: Any, **kwargs: Any) -> Any:
            return compile_operation(
                context_manager, operation, *args, **kwargs
            )

    caller.__name__ = operation
    caller.__qualname__ = operation
    return caller


def make_builder_callable(
    context_manager: Any,
    operation: str,
    *,
    namespace: str,
    group_cols: Tuple[str, ...] = (),
    window: Optional[Mapping[str, Any]] = None,
    is_async: bool = False,
) -> Callable[..., Any]:
    """Build a callable for a dt/groupby builder terminal operation."""
    options = CompileOptions(
        namespace=namespace,
        group_cols=group_cols,
        window=window,
    )
    if is_async:
        async def caller(*args: Any, **kwargs: Any) -> Any:
            return await acompile_operation_with_options(
                context_manager, operation, options, *args, **kwargs
            )
    else:
        def caller(*args: Any, **kwargs: Any) -> Any:
            return compile_operation_with_options(
                context_manager, operation, options, *args, **kwargs
            )

    caller.__name__ = operation
    caller.__qualname__ = operation
    return caller
