from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pyarrow as pa
import pyarrow.parquet as pq

from memframe.core.ingestion.datatype_detector import Backend
from memframe.core.ingestion.upload.strategies.base import UploadStrategy
from memframe.core.indexing import assert_user_columns


logger = logging.getLogger("memFrame")

_BATCH_SIZE = 100_000


class ParquetUploadStrategy(UploadStrategy):
    """Upload pipeline for Parquet files.

    The file is streamed in Arrow batches: schema inference comes from the
    Parquet metadata, and each batch is cast and inserted separately so a large
    file never has to be materialised as one table.
    """

    async def upload(
        self,
        file_path: Union[str, Path],
        dtypes: Optional[Dict[str, str]] = None,
    ) -> str:
        await self._require_connection()
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        data_id, table_name = await self._alloc_data_id()

        logger.info(f"Uploading {file_path.name} as {data_id}...")
        try:
            # ponytail: one transaction — create+insert+register commit together,
            # so a failed upload never leaves an orphan table with no data_id.
            async with self._uploader._backend.transaction():
                row_count = await self._create_table_from_parquet(
                    table_name, str(file_path), dtypes
                )
                await self._register(data_id, file_path.name, table_name, row_count)
        except BaseException:
            await self._uploader._drop_upload_on_failure(table_name)
            raise
        logger.info(f"Uploaded {file_path.name} -> {data_id} ({row_count} rows)")
        return data_id

    async def _create_table_from_parquet(
        self, table_name: str, file_path: str, dtypes: Optional[Dict[str, str]] = None
    ) -> int:
        parquet = pq.ParquetFile(file_path)
        arrow_schema = parquet.schema_arrow
        original_names = arrow_schema.names
        columns = self._uploader._make_unique_column_names(original_names)
        assert_user_columns(original_names)

        schema = self._infer_types_from_schema(arrow_schema, columns)
        schema = self._uploader._apply_dtype_override(schema, columns, dtypes)

        schema_name = self._uploader._backend.upload_schema
        if self._uploader._backend.backend == Backend.CLICKHOUSE:
            final_table = f"`{schema_name}`.`{table_name}`"
        else:
            final_table = f'{schema_name}."{table_name}"'

        await self._uploader.create_schema_if_not_exists(schema_name)
        await self._uploader._create_final_table_typed(final_table, columns, schema)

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

        for batch in parquet.iter_batches(batch_size=_BATCH_SIZE):
            table = pa.Table.from_batches([batch]).rename_columns(columns)
            await self._uploader._insert_arrow_table(
                final_table, table.cast(target_schema)
            )

        return await self._uploader.fetchval(f"SELECT COUNT(*) FROM {final_table}")

    def _infer_types_from_schema(
        self, arrow_schema: pa.Schema, columns: List[str]
    ) -> Dict[str, Dict[str, Any]]:
        schema = {}
        for index, col in enumerate(columns):
            field = arrow_schema.field(index)
            pg_type = self._uploader._arrow_type_to_postgres(field.type)
            schema[col] = {
                "postgres_type": pg_type,
                "clickhouse_type": self._uploader._postgres_type_to_clickhouse(pg_type),
                "is_nullable": field.nullable,
            }
        return schema
