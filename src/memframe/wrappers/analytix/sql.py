"""Sync + async raw SQL API."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from memframe.core.orchestrator.analytix.sql import SqlOrchestrator
from memframe.utils.async_sync import async_to_sync


class SqlWrapper(SqlOrchestrator):
    """Dataset-bound and root-level SQL execution."""

    async def arun_sql(
        self,
        sql: str,
        params: Optional[Sequence[Any]] = None,
        *,
        shape: str = "auto",
        allow_write: bool = False,
        refresh: bool = False,
    ) -> Dict[str, Any]:
        """Asynchronously execute one SQL statement."""
        if refresh and self._bound:
            await self._instance.aclear_cache()
        return await super().run_sql(
            sql,
            params=params,
            shape=shape,
            allow_write=allow_write,
        )

    @async_to_sync
    async def run_sql(
        self,
        sql: str,
        params: Optional[Sequence[Any]] = None,
        *,
        shape: str = "auto",
        allow_write: bool = False,
        refresh: bool = False,
    ) -> Dict[str, Any]:
        """Synchronously execute one SQL statement."""
        return await self.arun_sql(
            sql,
            params=params,
            shape=shape,
            allow_write=allow_write,
            refresh=refresh,
        )


SqlAccessor = SqlWrapper
