"""Orchestration for raw SQL execution."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from memframe.cache import record_call
from memframe.core.analytix._response import fail
from memframe.core.analytix.sql import (
    SQL_CACHE_SCOPE,
    make_sql_ops,
    replace_table_placeholder,
)


class SqlOrchestrator:
    """Execute SQL on the active dataset or the connected database."""

    def __init__(self, memframe_ops_instance):
        self._instance = memframe_ops_instance
        self._memframe = memframe_ops_instance.memframe
        self._data_id = getattr(memframe_ops_instance, "_data_id", None)
        self._table_override = getattr(
            memframe_ops_instance, "_table_override", None
        )
        self._bound = self._data_id is not None or self._table_override is not None
        # The cache needs a data_id even before root mode is enabled.
        self._data_id = self._data_id or SQL_CACHE_SCOPE
        self._ops_parent = memframe_ops_instance
        self._sql_ops = None

    async def _ensure_ops(self):
        if self._sql_ops is None:
            await self._instance._ensure_adapter()
            db = self._instance._adapter
            self._sql_ops = make_sql_ops(db)
        return self._sql_ops

    async def _get_context(self):
        return await self._instance._get_active_context()

    @record_call(deep_cache=True)
    async def run_sql(
        self,
        sql: str,
        params: Optional[Sequence[Any]] = None,
        shape: str = "auto",
        allow_write: bool = False,
    ) -> Dict[str, Any]:
        if not isinstance(sql, str):
            return fail("sql must be a string")
        if not self._bound:
            return fail(
                "mf.run_sql is not available yet; use a dataset context"
            )
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        qualified = (
            f"{ops.db.quote_identifier(schema)}."
            f"{ops.db.quote_identifier(table)}"
        )
        sql = replace_table_placeholder(sql, qualified)
        return await ops.run(
            sql,
            params=params,
            shape=shape,
            allow_write=allow_write,
        )


SqlAccessor = SqlOrchestrator
