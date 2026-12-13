"""Context flag telling operations that a deep-cache replay may happen."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

DEEP_CACHE_ACTIVE: ContextVar[bool] = ContextVar(
    "memframe_deep_cache_active", default=False
)


def deep_cache_active() -> bool:
    return DEEP_CACHE_ACTIVE.get()


@contextmanager
def deep_cache_scope(active: bool) -> Iterator[None]:
    token = DEEP_CACHE_ACTIVE.set(bool(active))
    try:
        yield
    finally:
        DEEP_CACHE_ACTIVE.reset(token)
