"""Sync + async raw SQL API."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from memframe.core.analytix.sql import SQL_CACHE_SCOPE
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
        deep_cache: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Asynchronously execute one SQL statement."""
        if refresh:
            if self._bound:
                await self._instance.aclear_cache()
            else:
                await self.aclear_sql_cache()
        return await super().run_sql(
            sql,
            params=params,
            shape=shape,
            allow_write=allow_write,
            _mf_cache_override=deep_cache,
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
        deep_cache: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Synchronously execute one SQL statement."""
        return await self.arun_sql(
            sql,
            params=params,
            shape=shape,
            allow_write=allow_write,
            refresh=refresh,
            deep_cache=deep_cache,
        )

    async def aclear_sql_cache(self) -> None:
        """Clear cached root-level ``mf.run_sql`` results."""
        await self._memframe._aclear_cache(SQL_CACHE_SCOPE)

    @async_to_sync
    async def clear_sql_cache(self) -> None:
        """Synchronously clear cached root-level ``mf.run_sql`` results."""
        await self.aclear_sql_cache()


SqlAccessor = SqlWrapper
