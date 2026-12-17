import asyncio
import logging
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Tuple

from memframe.core.ingestion.datatype_detector import DatatypeDetector
from memframe.exceptions import ConnectionNotReady

logger = logging.getLogger(__name__)


class DatabaseBackend(ABC):
    backend: str
    conn_params: dict
    registry_schema: str
    registry_table: str

    def __init__(
        self,
        conn_params: dict,
        registry_schema: str = "memframe_csv_registry",
        registry_table: str = "memframe_csv_registry",
    ):
        self.conn_params = conn_params
        self.registry_schema = registry_schema
        self.registry_table = registry_table
        self.registry_table_full = f"{registry_schema}.{registry_table}"
        self._type_detector = DatatypeDetector()
        self.pool = None
        # ponytail: one lock per data_id — every MAX(opidx)+1 read-then-insert
        # must hold it, else concurrent ops read the same MAX and collide.
        # Tiny dict (one lock per dataset), no eviction needed.
        self._op_locks: Dict[str, asyncio.Lock] = {}
        self._op_lock_owners: Dict[str, Any] = {}

    @property
    @abstractmethod
    def placeholder(self) -> str:
        pass

    @abstractmethod
    async def _setup_database(self) -> None:
        pass

    @abstractmethod
    async def _create_cache_schema(self) -> None:
        pass

    async def execute(self, query: str, *params) -> None:
        if self.pool is None:
            raise ConnectionNotReady("Backend pool not set. Call aconnect() first.")
        await self.pool.execute(query, *params)

    async def fetch(self, query: str, *params) -> List[Tuple]:
        if self.pool is None:
            raise ConnectionNotReady("Backend pool not set. Call aconnect() first.")
        return await self.pool.fetch(query, *params)

    async def fetch_table(self, query: str, *params):
        if self.pool is None:
            raise ConnectionNotReady("Backend pool not set. Call aconnect() first.")
        return await self.pool.fetch_table(query, *params)

    async def fetch_df(self, query: str, *params):
        if self.pool is None:
            raise ConnectionNotReady("Backend pool not set. Call aconnect() first.")
        return await self.pool.fetch_df(query, *params)

    async def fetch_row(self, query: str, *params) -> Optional[Tuple]:
        if self.pool is None:
            raise ConnectionNotReady("Backend pool not set. Call aconnect() first.")
        return await self.pool.fetchrow(query, *params)

    async def fetch_one(self, query: str, *params) -> Optional[Tuple]:
        return await self.fetch_row(query, *params)

    async def fetchval(self, query: str, *params) -> Any:
        if self.pool is None:
            raise ConnectionNotReady("Backend pool not set. Call aconnect() first.")
        return await self.pool.fetchval(query, *params)

    async def initialize(self) -> None:
        await self._setup_database()
        await self._create_cache_schema()

    @asynccontextmanager
    async def transaction(self):
        """All-or-nothing block for multi-step writes.

        DuckDB/Postgres open a real transaction (commit/rollback together).
        ClickHouse has none — the block runs plain and callers clean up
        partial tables themselves on failure.
        """
        txn = getattr(self.pool, "transaction", None)
        if txn is None:
            yield
        else:
            async with txn():
                yield

    @asynccontextmanager
    async def _locked_op(self, data_id: str):
        """Serialize opidx allocation + cache writes for one dataset.

        Re-entrant: the cache decorator holds this across execute+store while
        the inner recorders below re-enter from the same task without deadlock.
        """
        current = asyncio.current_task()
        lock = self._op_locks.get(data_id)
        if lock is None:
            # ponytail: no await between get and set, so two coroutines can't
            # create two locks for the same data_id on one event loop.
            lock = asyncio.Lock()
            self._op_locks[data_id] = lock
        if current is not None and self._op_lock_owners.get(data_id) is current:
            yield
            return
        async with lock:
            self._op_lock_owners[data_id] = current
            try:
                yield
            finally:
                self._op_lock_owners.pop(data_id, None)

    async def _column_exists(self, schema: str, table: str, column: str) -> bool:
        if self.backend == "clickhouse":
            query = """
                SELECT count()
                FROM system.columns
                WHERE database = ?
                  AND table = ?
                  AND name = ?
            """
        else:
            p1 = self.placeholder(1)
            p2 = self.placeholder(2)
            p3 = self.placeholder(3)
            query = f"""
                SELECT COUNT(*)
                FROM information_schema.columns
                WHERE table_schema = {p1}
                  AND table_name = {p2}
                  AND column_name = {p3}
            """
        count = await self.fetchval(query, schema, table, column)
        return bool(count and count > 0)

    async def _migrate_cache_registry_schema(self) -> None:
        schema_name = self.registry_schema
        table_name = "memframe_cache_registry"
        fq_table_name = f"{schema_name}.{table_name}"

        required_columns = {
            "class_name": "TEXT",
            "method_name": "TEXT",
            "args": "TEXT",
            "kwargs": "TEXT",
            "is_deep_cache": "BOOLEAN",
            "schema": "TEXT",
            # ponytail: deep-cache validity — base-table fingerprint at store
            # time (row count + column set) and the override-table scope for
            # merge outputs. Nullable so pre-upgrade rows read as "unknown".
            "base_fingerprint": "TEXT",
            "table_scope": "TEXT",
            # Operation envelope (minus the DataFrame/table name) so a cache
            # hit can replay the same keys as the original call.
            "result_envelope": "TEXT",
            # Result-kind discriminator and ref payload (Out_2) / actual
            # payload pointer. Nullable so pre-upgrade rows read as legacy.
            "cache_kind": "TEXT",
            "ref_schema": "TEXT",
            "ref_table": "TEXT",
            "involved_cols": "TEXT",
            "generated_cols": "TEXT",
            "result_cols": "TEXT",
            "owns_table": "BOOLEAN",
            "epoch": "BIGINT",
            # Set once a generated column is adopted under a user name; later
            # assignments copy the cached column instead of renaming it.
            "assigned": "BOOLEAN",
            "input_refs": "TEXT",
            # Ordering replay (sort/filter): permutation table + kind/limit.
            "order_schema": "TEXT",
            "order_table": "TEXT",
            "order_position_dtype": "TEXT",
            "order_kind": "TEXT",
            "order_limit": "BIGINT",
        }

        for column_name, column_type in required_columns.items():
            if not await self._column_exists(schema_name, table_name, column_name):
                if self.backend == "clickhouse":
                    ch_type = {
                        "is_deep_cache": "Bool",
                        "owns_table": "Bool",
                        "assigned": "Bool",
                        "epoch": "Int64",
                        "order_limit": "Int64",
                    }.get(column_name, "Nullable(String)")
                else:
                    ch_type = column_type
                await self.execute(
                    f"ALTER TABLE {fq_table_name} ADD COLUMN {column_name} {ch_type}"
                )

        if self.backend == "clickhouse":
            try:
                await self.execute(
                    f"ALTER TABLE {fq_table_name} "
                    f"UPDATE is_deep_cache = false WHERE is_deep_cache IS NULL"
                )
            except Exception:
                pass
            try:
                await self.execute(
                    f"ALTER TABLE {fq_table_name} "
                    f"MODIFY COLUMN is_deep_cache Bool"
                )
            except Exception:
                pass

        if self.backend != "clickhouse":
            try:
                await self.execute(
                    f"ALTER TABLE {fq_table_name} "
                    f"ALTER COLUMN generated_table_name DROP NOT NULL"
                )
            except Exception:
                pass

        await self._migrate_cache_markers()

    async def _migrate_cache_markers(self) -> None:
        """Move internal map markers out of the public cache registry."""
        markers = self.cache_markers_table
        registry = self.cache_registry_table
        types = "('window_map','groupby_map','groupby_cum_map','groupby_win_map')"
        try:
            await self.execute(
                f"INSERT INTO {markers} "
                f"(data_id, operation_type, class_name, method_name, "
                f"source_schema, source_table, sig, created_at) "
                f"SELECT data_id, operation_type, class_name, method_name, "
                f"coalesce(schema, ''), coalesce(generated_table_name, ''), "
                f"coalesce(kwargs, '{{}}'), created_at "
                f"FROM {registry} WHERE operation_type IN {types}"
            )
        except Exception:
            pass
        if self.backend == "clickhouse":
            # Older marker tables were created with Nullable key columns.
            # ClickHouse cannot modify key columns, so rebuild and copy.
            try:
                cols = await self.fetch(
                    "SELECT name, type FROM system.columns "
                    f"WHERE database = {self.placeholder(1)} "
                    f"AND table = {self.placeholder(2)} "
                    "AND name IN ('operation_type','source_table')",
                    self.registry_schema, "memframe_cache_markers",
                )
                nullable = [
                    (row.get("name") if isinstance(row, dict) else row[0])
                    for row in (cols or [])
                    if "Nullable" in str(
                        row.get("type") if isinstance(row, dict) else row[1]
                    )
                ]
                if nullable:
                    new = f"{markers}__new"
                    old = f"{markers}__old"
                    await self.execute(f"DROP TABLE IF EXISTS {new}")
                    await self.execute(
                        f"CREATE TABLE {new} ("
                        f"data_id String, operation_type String, "
                        f"class_name Nullable(String), "
                        f"method_name Nullable(String), "
                        f"source_schema Nullable(String), source_table String, "
                        f"sig Nullable(String), "
                        f"created_at DateTime DEFAULT now()"
                        f") ENGINE = MergeTree() "
                        f"ORDER BY (data_id, operation_type, source_table) "
                        f"SETTINGS allow_nullable_key = 1"
                    )
                    await self.execute(
                        f"INSERT INTO {new} (data_id, operation_type, "
                        f"class_name, method_name, source_schema, source_table, "
                        f"sig, created_at) "
                        f"SELECT data_id, coalesce(operation_type, ''), "
                        f"class_name, method_name, source_schema, "
                        f"coalesce(source_table, ''), sig, created_at "
                        f"FROM {markers}"
                    )
                    await self.execute(f"DROP TABLE IF EXISTS {old}")
                    await self.execute(
                        f"RENAME TABLE {markers} TO {old}, {new} TO {markers}"
                    )
                    await self.execute(f"DROP TABLE {old}")
            except Exception:
                pass
        try:
            if self.backend == "clickhouse":
                await self.execute(
                    f"ALTER TABLE {registry} DELETE WHERE operation_type IN {types}"
                )
            else:
                await self.execute(
                    f"DELETE FROM {registry} WHERE operation_type IN {types}"
                )
        except Exception:
            pass

    async def _migrate_csv_registry_schema(self) -> None:
        schema_name = self.registry_schema
        table_name = "memframe_csv_registry"
        fq_table_name = f"{schema_name}.{table_name}"

        if not await self._column_exists(schema_name, table_name, "schema"):
            column_type = "Nullable(String)" if self.backend == "clickhouse" else "TEXT"
            await self.execute(
                f"ALTER TABLE {fq_table_name} ADD COLUMN schema {column_type}"
            )

        if self.backend == "clickhouse":
            try:
                await self.execute(
                    f"ALTER TABLE {fq_table_name} UPDATE schema = '{self.upload_schema}' WHERE schema IS NULL"
                )
            except Exception:
                pass
        else:
            await self.execute(
                f"UPDATE {fq_table_name} SET schema = {self.placeholder(1)} WHERE schema IS NULL",
                self.upload_schema,
            )

        # is_external marks tables registered via SyncDB (pre-existing in the
        # DB, not uploaded by memFrame). DELETE must not drop the real table.
        if not await self._column_exists(schema_name, table_name, "is_external"):
            if self.backend == "clickhouse":
                await self.execute(
                    f"ALTER TABLE {fq_table_name} ADD COLUMN IF NOT EXISTS is_external UInt8 DEFAULT 0"
                )
            else:
                await self.execute(
                    f"ALTER TABLE {fq_table_name} ADD COLUMN is_external BOOLEAN DEFAULT FALSE"
                )

        if not await self._column_exists(schema_name, table_name, "cache_epoch"):
            if self.backend == "clickhouse":
                await self.execute(
                    f"ALTER TABLE {fq_table_name} ADD COLUMN IF NOT EXISTS cache_epoch Int64 DEFAULT 0"
                )
            else:
                await self.execute(
                    f"ALTER TABLE {fq_table_name} ADD COLUMN cache_epoch BIGINT DEFAULT 0"
                )

        if not await self._column_exists(schema_name, table_name, "base_table"):
            if self.backend == "clickhouse":
                await self.execute(
                    f"ALTER TABLE {fq_table_name} ADD COLUMN IF NOT EXISTS base_table Nullable(String)"
                )
            else:
                await self.execute(
                    f"ALTER TABLE {fq_table_name} ADD COLUMN base_table TEXT"
                )
        if not await self._column_exists(schema_name, table_name, "base_schema"):
            if self.backend == "clickhouse":
                await self.execute(
                    f"ALTER TABLE {fq_table_name} ADD COLUMN IF NOT EXISTS base_schema Nullable(String)"
                )
            else:
                await self.execute(
                    f"ALTER TABLE {fq_table_name} ADD COLUMN base_schema TEXT"
                )
        if not await self._column_exists(schema_name, table_name, "mf_idx_dtype"):
            if self.backend == "clickhouse":
                await self.execute(
                    f"ALTER TABLE {fq_table_name} ADD COLUMN IF NOT EXISTS mf_idx_dtype Nullable(String)"
                )
            else:
                await self.execute(
                    f"ALTER TABLE {fq_table_name} ADD COLUMN mf_idx_dtype TEXT"
                )
        if not await self._column_exists(schema_name, table_name, "mf_idx_max"):
            if self.backend == "clickhouse":
                await self.execute(
                    f"ALTER TABLE {fq_table_name} ADD COLUMN IF NOT EXISTS mf_idx_max Int64"
                )
            else:
                await self.execute(
                    f"ALTER TABLE {fq_table_name} ADD COLUMN mf_idx_max BIGINT"
                )
        if not await self._column_exists(schema_name, table_name, "mf_source_id"):
            if self.backend == "clickhouse":
                await self.execute(
                    f"ALTER TABLE {fq_table_name} ADD COLUMN IF NOT EXISTS mf_source_id Nullable(String)"
                )
            else:
                await self.execute(
                    f"ALTER TABLE {fq_table_name} ADD COLUMN mf_source_id TEXT"
                )
        if not await self._column_exists(schema_name, table_name, "mf_idx_ready"):
            if self.backend == "clickhouse":
                await self.execute(
                    f"ALTER TABLE {fq_table_name} ADD COLUMN IF NOT EXISTS mf_idx_ready Bool"
                )
            else:
                await self.execute(
                    f"ALTER TABLE {fq_table_name} ADD COLUMN mf_idx_ready BOOLEAN DEFAULT FALSE"
                )

        # The old metadata-only logical index stored key columns here. Indexes
        # are now database-native, so drop the legacy column when present.
        if await self._column_exists(schema_name, table_name, "index_cols"):
            try:
                await self.execute(
                    f"ALTER TABLE {fq_table_name} DROP COLUMN IF EXISTS index_cols"
                )
            except Exception as exc:
                logger.warning("Could not drop legacy index_cols: %s", exc)

    async def _resolve_encoding(self, file_path: str) -> str:
        detected = self._type_detector._detect_encoding(file_path)

        def _validate(enc):
            try:
                with open(file_path, "rb") as f:
                    raw = f.read(65536)
                raw.decode(enc)
                return True
            except (UnicodeDecodeError, LookupError):
                return False

        for enc in (detected, "utf-8", "latin-1", "cp1252"):
            if _validate(enc):
                return enc
        return "latin-1"

    async def _detect_file_type(self, file_path: str) -> str:
        return self._type_detector._detect_file_type(file_path)

    async def _detect_delimiter(self, file_path: str, encoding: str) -> str:
        return self._type_detector._detect_delimiter(file_path, encoding)

    async def _detect_has_header(self, file_path: str, encoding: str, delimiter: str) -> bool:
        return self._type_detector._detect_has_header(file_path, encoding, delimiter)

    async def _infer_columns(self, file_path: str, encoding: str, delimiter: str, has_header: bool) -> List[str]:
        return self._type_detector._infer_columns(file_path, encoding, delimiter, has_header)

    async def _infer_types(self, file_path: str, encoding: str, delimiter: str, has_header: bool, columns: List[str]) -> List[str]:
        return self._type_detector._infer_types(file_path, encoding, delimiter, has_header, columns)

    def _sanitize_table_name(self, name: str) -> str:
        return self._type_detector._sanitize_table_name(name)

    def qualify_table(self, schema: str, table: str) -> str:
        """Schema-qualified reference that drop_table parses back.

        Same spelling as CacheManager._qualify: the schema is an internal
        constant, only the table name is quoted.
        """
        if self.backend == "clickhouse":
            return f"`{schema}`.`{table}`"
        return f'{schema}."{table}"'

    @abstractmethod
    def get_upload_table_name(self, data_id: str) -> str:
        pass


    @property
    @abstractmethod
    def cache_registry_table(self) -> str:
        pass

    @property
    def cache_payloads_table(self) -> str:
        return f"{self.registry_schema}.memframe_cache_payloads"

    @property
    def cache_markers_table(self) -> str:
        return f"{self.registry_schema}.memframe_cache_markers"

    @property
    @abstractmethod
    def csv_registry_table(self) -> str:
        pass

    @abstractmethod
    async def list_user_tables(self) -> Dict[str, List[str]]:
        """Return {schema: [table_name, ...]} for user tables only.

        Excludes system schemas and memFrame-managed schemas (upload,
        cache, registry) so SyncDB only surfaces real user data.
        """
        pass
