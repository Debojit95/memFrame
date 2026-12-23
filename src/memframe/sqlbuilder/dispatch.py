"""Registration and dispatch for sql_builder mode compilers."""

from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, FrozenSet

from memframe.exceptions import OperationError
from memframe.utils.async_sync import async_to_sync

CompilerCallable = Callable[..., Any]

_COMPILERS: Dict[str, CompilerCallable] = {}
# Raw SQL execution and cache administration stay normal in builder mode.
_PASSTHROUGH_OPERATIONS: FrozenSet[str] = frozenset(
    {
        "arun_sql",
        "run_sql",
        "aclear_sql_cache",
        "clear_sql_cache",
    }
)


def register_operation(*names: str):
    """Register a compiler callable for one or more public operation names."""
    if not names:
        raise ValueError("register_operation needs at least one operation name")
    for name in names:
        if not isinstance(name, str) or not name:
            raise ValueError("operation names must be non-empty strings")

    def decorator(func: CompilerCallable) -> CompilerCallable:
        for name in names:
            existing = _COMPILERS.get(name)
            if existing is not None and existing is not func:
                raise RuntimeError(
                    f"sql_builder operation {name!r} is already registered"
                )
            _COMPILERS[name] = func
        return func

    return decorator


def is_registered(operation: str) -> bool:
    """Return whether ``operation`` has a builder compiler."""
    return operation in _COMPILERS


def is_passthrough(operation: str) -> bool:
    """Return whether ``operation`` bypasses builder mode."""
    return operation in _PASSTHROUGH_OPERATIONS


def registered_operations() -> FrozenSet[str]:
    """Return the set of registered builder operation names."""
    return frozenset(_COMPILERS)


async def acompile_operation(
    context_manager: Any,
    operation: str,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Asynchronously compile an analytics operation without executing it."""
    func = _COMPILERS.get(operation)
    if func is None:
        raise OperationError(
            f"Operation {operation!r} is not supported in sql_builder mode yet"
        )
    result = func(context_manager, *args, **kwargs)
    if inspect.isawaitable(result):
        result = await result
    return result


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
