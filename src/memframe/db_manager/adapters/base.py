from abc import ABC, abstractmethod
from typing import Any, Dict, List

from memframe.db_manager.connection import BasePool
from memframe.core.table import TableData


class DatabaseAdapter(ABC):
    """Abstract interface for database‑specific operations.
    Connection lifecycle is managed by the pool — adapters only
    execute queries and return metadata.
    """

    def __init__(self, pool: BasePool):
        self._pool = pool

    @abstractmethod
    async def execute(self, sql: str, *args) -> Any:
        """Execute a statement that does not return rows."""
        pass

    @abstractmethod
    async def fetch(self, sql: str, *args) -> List[Any]:
        """Execute a SELECT and return all rows."""
        pass

    @abstractmethod
    async def fetchval(self, sql: str, *args) -> Any:
        """Execute a SELECT and return a single value."""
        pass

    @abstractmethod
    async def fetchrow(self, sql: str, *args) -> Any:
        """Execute a SELECT and return a single row."""
        pass

    async def fetch_table(self, sql: str, *args) -> TableData:
        """Execute a SELECT and return renderer-neutral TableData."""
        pool = getattr(self, "_pool", None)
        if pool is not None and hasattr(pool, "fetch_table"):
            return await pool.fetch_table(sql, *args)
        rows = await self.fetch(sql, *args)
        if not rows:
            return TableData.empty_table([])
        if isinstance(rows[0], dict):
            columns = list(rows[0].keys())
            return TableData.from_records(rows, columns=columns)
        return TableData.from_records(rows)

    async def fetch_df(self, sql: str, *args):
        """Execute a SELECT and return a pandas DataFrame."""
        return (await self.fetch_table(sql, *args)).to_pandas()

    @abstractmethod
    async def get_column_types(self, table: str, schema: str) -> Dict[str, str]:
        """Return mapping of column name → data type."""
        pass

    @abstractmethod
    async def get_table_info(self, table: str, schema: str) -> Dict[str, Any]:
        """Return comprehensive table metadata (size, row count, etc.)."""
        pass

    @abstractmethod
    async def table_exists(self, table: str, schema: str) -> bool:
        """Check if a table exists in the given schema."""
        pass

    @abstractmethod
    def placeholder(self, index: int = 1) -> str:
        """Parameter placeholder style (e.g. '$1', '?')."""
        pass

    @abstractmethod
    def quote_identifier(self, name: str) -> str:
        """Return a properly quoted SQL identifier."""
        pass
