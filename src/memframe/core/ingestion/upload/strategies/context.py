from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from memframe.core.ingestion.datatype_detector import Backend
from memframe.core.ingestion.upload.strategies.base import UploadStrategy
from memframe.core.indexing import visible_columns
from memframe.exceptions import ConfigurationError


logger = logging.getLogger("memFrame")


class ContextUploadStrategy(UploadStrategy):
    """Snapshot an existing dataset into a new upload dataset, server-side.

    Uses ``CREATE TABLE AS SELECT`` so large datasets never round-trip through
    the client. Column/dtype options are applied in the SELECT expression.
    """

    async def upload(
        self,
        source,
        filename: Optional[str] = None,
        dtypes: Optional[Dict[str, str]] = None,
        *,
        columns: Optional[List[str]] = None,
        dtype: Any = None,
    ) -> str:
        await self._require_connection()
        backend = self._uploader._backend
        src_table, src_schema = await source._get_active_context()
        await source._ensure_adapter()
        adapter = source._adapter

        column_types = await adapter.get_column_types(src_table, src_schema)
        available = visible_columns(list(column_types))
        if not available:
            raise ConfigurationError("DataFrame() source has no visible columns.")

        if columns is None:
            selected = available
        else:
            selected = list(dict.fromkeys(str(col) for col in columns))
            if not selected:
                raise ConfigurationError("DataFrame() needs at least one column.")
            unknown = [col for col in selected if col not in available]
            if unknown:
                raise ConfigurationError(
                    "DataFrame() columns not found in source: "
                    + ", ".join(unknown)
                )

        overrides: Dict[str, str] = {}
        if dtype is not None:
            overrides = {col: dtype for col in selected}
        if dtypes:
            overrides.update(dtypes)
        normalized = (
            self._uploader._normalize_dtype_override(overrides)
            if overrides
            else {}
        )
        unknown_dtypes = sorted(set(normalized) - set(selected))
        if unknown_dtypes:
            raise ConfigurationError(
                "dtypes references unknown column(s): " + ", ".join(unknown_dtypes)
            )

        select_sql = ", ".join(
            self._select_expr(col, normalized.get(col)) for col in selected
        )
        data_id, table_name = await self._alloc_data_id()
        dst = backend.qualify_table(backend.upload_schema, table_name)
        src = backend.qualify_table(src_schema, src_table)
        await self._uploader.create_schema_if_not_exists(backend.upload_schema)

        if backend.backend == Backend.CLICKHOUSE:
            ctas = (
                f"CREATE TABLE {dst} ENGINE = MergeTree() ORDER BY tuple() "
                f"AS SELECT {select_sql} FROM {src}"
            )
        else:
            ctas = f"CREATE TABLE {dst} AS SELECT {select_sql} FROM {src}"

        if filename:
            upload_name = Path(filename).name
        else:
            upload_name = f"dataframe_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

        try:
            async with backend.transaction():
                await self._uploader.execute(ctas)
                row_count = await self._uploader.fetchval(
                    f"SELECT COUNT(*) FROM {dst}"
                )
                if not row_count:
                    raise ConfigurationError(
                        "DataFrame() source has no rows to copy."
                    )
                await self._register(
                    data_id, upload_name, table_name, int(row_count)
                )
        except BaseException:
            await self._uploader._drop_upload_on_failure(table_name)
            raise

        logger.info(
            f"Snapshotted dataset -> {data_id} ({row_count} rows)"
        )
        return data_id

    def _select_expr(self, col: str, pg_type: Optional[str]) -> str:
        quoted = self._uploader._quote_identifier(col)
        if not pg_type:
            return quoted
        backend = self._uploader._backend.backend
        if backend == Backend.DUCKDB:
            return f"TRY_CAST({quoted} AS {pg_type}) AS {quoted}"
        if backend == Backend.POSTGRES:
            return self._uploader._build_safe_cast_postgres(col, pg_type)
        if backend == Backend.CLICKHOUSE:
            return self._uploader._build_safe_cast_clickhouse(col, pg_type)
        raise ConfigurationError(f"Unsupported backend: {backend}")
