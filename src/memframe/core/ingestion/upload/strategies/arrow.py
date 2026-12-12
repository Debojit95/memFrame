from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pyarrow as pa

from memframe.core.ingestion.datatype_detector import Backend
from memframe.core.ingestion.upload.strategies.base import UploadStrategy
from memframe.core.indexing import assert_user_columns
from memframe.exceptions import ConfigurationError


logger = logging.getLogger("memFrame")

_INSERT_BATCH_SIZE = 100_000


class ArrowUploadStrategy(UploadStrategy):
    """Upload pipeline shared by pandas and JSON-shaped in-memory inputs.

    Both inputs are converted to an Arrow table first (JSON without pandas),
    so typing, DDL, insertion, sampling, and registration live in one place.
    """

    async def upload(
        self,
        arrow_table: pa.Table,
        filename: Optional[str] = None,
        dtypes: Optional[Dict[str, str]] = None,
    ) -> str:
        return await self.upload_table(arrow_table, filename, dtypes=dtypes)

    async def upload_table(
        self,
        arrow_table: pa.Table,
        filename: Optional[str] = None,
        dtypes: Optional[Dict[str, str]] = None,
    ) -> str:
        await self._require_connection()
        if arrow_table.num_columns == 0:
            raise ConfigurationError("upload requires at least one column.")

        original_names = arrow_table.schema.names
        columns = self._uploader._make_unique_column_names(
            [str(name) for name in original_names]
        )
        assert_user_columns(original_names)
        arrow_table = arrow_table.rename_columns(columns)

        data_id, table_name = await self._alloc_data_id()

        schema_name = self._uploader._backend.upload_schema
        if self._uploader._backend.backend == Backend.CLICKHOUSE:
            final_table = f"`{schema_name}`.`{table_name}`"
        else:
            final_table = f'{schema_name}."{table_name}"'

        await self._uploader.create_schema_if_not_exists(schema_name)

        # Infer types directly from the Arrow schema (no sampling needed).
        schema: Dict[str, Dict[str, Any]] = {}
        for index, col in enumerate(columns):
            field = arrow_table.schema.field(index)
            pg_type = self._uploader._arrow_type_to_postgres(field.type)
            schema[col] = {
                "postgres_type": pg_type,
                "clickhouse_type": self._uploader._postgres_type_to_clickhouse(pg_type),
                "is_nullable": field.nullable,
            }

        # User override wins over inferred types.
        schema = self._uploader._apply_dtype_override(schema, columns, dtypes)

        # ponytail: one transaction — create+insert+cast+register commit together,
        # so a failed upload never leaves an orphan table with no data_id.
        try:
            async with self._uploader._backend.transaction():
                await self._uploader._create_final_table_typed(
                    final_table, columns, schema
                )

                target_schema = pa.schema(
                    [
                        pa.field(
                            col,
                            self._uploader._postgres_type_to_arrow(
                                schema.get(col, {}).get("postgres_type", "TEXT")
                            ),
                        )
                        for col in columns
                    ]
                )
                # Cast and insert one batch at a time so the whole table is not
                # duplicated just for the target schema.
                for batch in arrow_table.to_batches(max_chunksize=_INSERT_BATCH_SIZE):
                    chunk = pa.Table.from_batches([batch]).cast(target_schema)
                    await self._uploader._insert_arrow_table(final_table, chunk)

                # Sample and re-infer types to catch string→date/int/float
                # patterns Arrow inference misses.
                sample_table = await self._uploader._fetch_arrow_sample(
                    final_table, columns, 50
                )
                schema_changed = False
                for col in columns:
                    if dtypes and col in dtypes:
                        continue
                    chunked = sample_table.column(col)
                    inferred = self._uploader._type_detector._infer_column(chunked)
                    inferred_type = inferred.get("postgres_type", "TEXT")
                    current_type = schema[col]["postgres_type"]
                    if inferred_type != current_type and current_type == "TEXT":
                        schema[col] = {
                            "postgres_type": inferred_type,
                            "clickhouse_type": self._uploader._postgres_type_to_clickhouse(
                                inferred_type
                            ),
                            "is_nullable": True,
                        }
                        schema_changed = True
                if schema_changed:
                    await self._uploader._cast_table_in_place(
                        final_table, columns, schema
                    )

                if filename:
                    upload_name = Path(filename).name
                else:
                    upload_name = (
                        f"dataframe_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                    )

                row_count = await self._uploader.fetchval(
                    f"SELECT COUNT(*) FROM {final_table}"
                )

                await self._register(data_id, upload_name, table_name, row_count)
        except BaseException:
            await self._uploader._drop_upload_on_failure(table_name)
            raise
        logger.info(f"Uploaded table -> {data_id} ({row_count} rows)")
        return data_id
