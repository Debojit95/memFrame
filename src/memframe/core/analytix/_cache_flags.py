"""Context flag telling operations that a deep-cache replay may happen."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

DEEP_CACHE_ACTIVE: ContextVar[bool] = ContextVar(
    "memframe_deep_cache_active", default=False
)
# ponytail: chaining needs intermediate tables/order selections to survive a
# call even when deep_cache is off; scoped to the chain execution only.
FORCE_DEEP_CACHE: ContextVar[bool] = ContextVar(
    "memframe_force_deep_cache", default=False
)


def deep_cache_active() -> bool:
    return DEEP_CACHE_ACTIVE.get()


def force_deep_cache_active() -> bool:
    return FORCE_DEEP_CACHE.get()


@contextmanager
def deep_cache_scope(active: bool) -> Iterator[None]:
    token = DEEP_CACHE_ACTIVE.set(bool(active))
    try:
        yield
    finally:
        DEEP_CACHE_ACTIVE.reset(token)


@contextmanager
def force_deep_cache_scope(active: bool = True) -> Iterator[None]:
    token = FORCE_DEEP_CACHE.set(bool(active))
    try:
        yield
    finally:
        FORCE_DEEP_CACHE.reset(token)
