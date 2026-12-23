import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import importlib.metadata

import pandas as pd

from memframe.db_manager.connection import ConnectorManager
from memframe.db_manager.context import ContextManager
from memframe.db_manager.ops import OpsMixin
from memframe.db_manager.setup import DatabaseBackend
from memframe.exceptions import ConnectionNotReady, ConfigurationError, OperationError
from memframe.utils.async_sync import async_to_sync
from memframe.utils.render import validate_renderer
from memframe.utils.json_table import json_to_arrow, select_arrow_columns

logger = logging.getLogger("memFrame")

JsonTable = Union[Dict[str, Any], List[Dict[str, Any]], "pd.DataFrame"]
DataInput = Union[ContextManager, "pd.DataFrame", Dict[str, Any], List[Dict[str, Any]]]


def _is_polars_table(value: Any) -> bool:
    return not isinstance(value, pd.DataFrame) and hasattr(value, "to_arrow") and hasattr(
        value, "schema"
    )


def _apply_pandas_options(df, columns, dtype, copy):
    """Pandas-constructor options for user-supplied DataFrames."""
    if columns is not None:
        df = df.reindex(columns=list(columns))
    if dtype is not None:
        df = df.astype(dtype)
    if copy:
        df = df.copy()
    if df.empty or len(df.columns) == 0:
        raise ConfigurationError("DataFrame() needs non-empty `data` to create a table.")
    return df


def _dtype_overrides(columns, dtype, dtypes):
    overrides = dict(dtypes or {})
    if dtype is not None:
        for col in columns:
            overrides.setdefault(col, dtype)
    return overrides or None


class MemFrame(ContextManager, OpsMixin):
    def __init__(
        self,
        connection_type: str = "local",
        connection_params: Optional[Dict[str, Any]] = None,
        deep_cache: Optional[bool] = None,
        preview_rows: Optional[int] = None,
        renderer: str = "inline",
        sql_builder: bool = False,
    ):
        renderer = validate_renderer(renderer)
        super().__init__(self)
        if not isinstance(sql_builder, bool):
            raise ConfigurationError("sql_builder must be a boolean")
        self._sql_builder = sql_builder
        if preview_rows is not None:
            preview_rows = int(preview_rows)
            if preview_rows <= 0:
                raise ConfigurationError("preview_rows must be a positive integer")
        self.renderer = renderer
        self.deep_cache = deep_cache
        self.preview_rows = preview_rows
        self._active_id: Optional[str] = None
        self._connector = ConnectorManager(
            connection_type,
            connection_params,
            context_factory=lambda data_id: ContextManager(self, data_id=data_id),
        )

    @property
    def sql_builder(self) -> bool:
        """Return whether analytics operations compile SQL instead of executing."""
        return self._sql_builder

    @property
    def _backend(self) -> Optional[DatabaseBackend]:
        return self._connector._backend

    @property
    def _pool(self):
        return self._connector.pool

    @property
    def _uploader(self):
        return self._connector._uploader

    @property
    def __version__(self) -> str:
        try:
            return importlib.metadata.version("memframe")
        except importlib.metadata.PackageNotFoundError:
            return "0.0.0"

    @property
    def __active_db__(self) -> Optional[str]:
        backend = self._backend
        return backend.backend if backend is not None else None

    @property
    def __connected__(self) -> bool:
        return self._backend is not None and self._pool is not None

    # ── connect ─────────────────────────────────────────────────────

    async def aconnect(self) -> None:
        await self._connector.aconnect()
        if self._backend is not None:
            self._backend.preview_rows = self.preview_rows

    @async_to_sync
    async def connect(self) -> None:
        return await self.aconnect()

    # ── AI agent ─────────────────────────────────────────────────────

    async def aenable_agent(
        self,
        api_key: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        **overrides,
    ):
        """Configure the optional AI agent layer.

        Idempotent — calling again replaces the settings on this
        ``MemFrame`` and every dataset context bound to it. ``provider``
        and ``model`` default to the values in
        :class:`memframe_ai.config.AISettings`. ``api_key`` is required
        and can be passed positionally or by keyword.
        """
        from memframe_ai.config import AISettings

        kwargs: dict[str, Any] = {}
        if api_key is not None:
            kwargs["api_key"] = api_key
        if provider is not None:
            kwargs["provider"] = provider
        if model is not None:
            kwargs["model"] = model
        kwargs.update(overrides)
        self._ai_settings = AISettings(**kwargs)
        from memframe_ai.instrument import configure_logfire

        configure_logfire(self._ai_settings)
        return self._ai_settings

    @async_to_sync
    async def enable_agent(
        self,
        api_key: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        **overrides,
    ):
        """Synchronous form of :meth:`aenable_agent`."""
        return await self.aenable_agent(
            api_key=api_key, provider=provider, model=model, **overrides
        )

    # ── upload ──────────────────────────────────────────────────

    def _placeholder(self, index: int) -> str:
        return self._connector._placeholder(index)

    async def aupload_csv(
        self,
        file_path: str | Path,
        dtypes: Optional[Dict[str, str]] = None,
    ) -> ContextManager:
        return await self._uploader._aupload_csv(file_path, dtypes=dtypes)

    @async_to_sync
    async def upload_csv(
        self,
        file_path: str | Path,
        dtypes: Optional[Dict[str, str]] = None,
    ) -> ContextManager:
        return await self.aupload_csv(file_path, dtypes=dtypes)

    async def aupload_parquet(
        self,
        file_path: str | Path,
        dtypes: Optional[Dict[str, str]] = None,
    ) -> ContextManager:
        return await self._uploader._aupload_parquet(file_path, dtypes=dtypes)

    @async_to_sync
    async def upload_parquet(
        self,
        file_path: str | Path,
        dtypes: Optional[Dict[str, str]] = None,
    ) -> ContextManager:
        return await self.aupload_parquet(file_path, dtypes=dtypes)

    async def aupload_df(
        self,
        df: "pd.DataFrame",
        filename: Optional[str] = None,
        dtypes: Optional[Dict[str, str]] = None,
    ) -> ContextManager:
        return await self._uploader._aupload_df(df, filename, dtypes=dtypes)

    @async_to_sync
    async def upload_df(
        self,
        df: "pd.DataFrame",
        filename: Optional[str] = None,
        dtypes: Optional[Dict[str, str]] = None,
    ) -> ContextManager:
        return await self.aupload_df(df, filename=filename, dtypes=dtypes)

    async def aupload_json(
        self,
        data: JsonTable,
        filename: Optional[str] = None,
        dtypes: Optional[Dict[str, str]] = None,
        *,
        columns: Optional[List[str]] = None,
        dtype: Any = None,
        copy: Optional[bool] = None,
    ) -> ContextManager:
        """Upload a JSON-like table payload.

        Accepts column mappings (lists or row-labelled dicts), a list of record
        dicts, or a ``{"columns": [...], "data": [[...], ...]}`` split table.
        Dict/list payloads are converted directly to Arrow — no pandas. A
        pandas DataFrame is uploaded through the pandas path because the caller
        supplied one. ``columns``/``dtype``/``copy`` mirror the DataFrame
        constructor options. Returns the new dataset context.
        """
        if isinstance(data, pd.DataFrame):
            df = _apply_pandas_options(data, columns, dtype, copy)
            return await self._uploader._aupload_df(df, filename, dtypes=dtypes)

        if _is_polars_table(data):
            arrow_table = data.to_arrow()
            if columns is not None:
                arrow_table = select_arrow_columns(arrow_table, columns)
        else:
            arrow_table = json_to_arrow(data, columns=columns)

        if arrow_table.num_rows == 0 or arrow_table.num_columns == 0:
            raise ConfigurationError("upload_json needs non-empty tabular data")

        overrides = _dtype_overrides(arrow_table.column_names, dtype, dtypes)
        return await self._uploader._aupload_arrow(
            arrow_table, filename=filename, dtypes=overrides
        )

    @async_to_sync
    async def upload_json(
        self,
        data: JsonTable,
        filename: Optional[str] = None,
        dtypes: Optional[Dict[str, str]] = None,
        *,
        columns: Optional[List[str]] = None,
        dtype: Any = None,
        copy: Optional[bool] = None,
    ) -> ContextManager:
        """Synchronous form of :meth:`aupload_json`."""
        return await self.aupload_json(
            data,
            filename=filename,
            dtypes=dtypes,
            columns=columns,
            dtype=dtype,
            copy=copy,
        )

    # ── ops / context helpers ────────────────────────────────────

    def _ops(
        self,
        data_id: Optional[str] = None,
        data: Any = None,
        columns: Optional[List[str]] = None,
    ):
        if data_id is not None and data is not None:
            raise ConfigurationError("Pass either `data_id` or `data`, not both.")
        if data is None and data_id is not None and not isinstance(data_id, str):
            data = data_id
            data_id = None
        if data is not None:
            if isinstance(data, pd.DataFrame):
                uploaded = self.upload_df(data)
            else:
                uploaded = self.upload_json(data, columns=columns)
            if isinstance(uploaded, ContextManager):
                return uploaded
            data_id = uploaded
        return ContextManager(self, data_id=data_id)

    def _local_db_path(self) -> Optional[Path]:
        if not self._connector.is_duckdb():
            raise ConnectionNotReady("Local DuckDB connection is not active.")
        db_path = self._backend.conn_params.get("db_path", "memframe_new.duckdb")
        if db_path == ":memory:":
            return None
        return Path(db_path)

    async def aclose(self) -> None:
        await super().aclose()
        await self._connector.aclose()

    @async_to_sync
    async def close(self) -> None:
        return await self.aclose()

    def memFrame(self, data_id: Optional[str] = None, data: Any = None, columns: Optional[List[str]] = None):
        return self._ops(data_id, data, columns)

    @async_to_sync
    async def DataFrame(
        self,
        data: DataInput,
        columns: Optional[List[str]] = None,
        dtype: Any = None,
        copy: Optional[bool] = None,
        *,
        filename: Optional[str] = None,
        dtypes: Optional[Dict[str, str]] = None,
    ) -> ContextManager:
        """Pandas-style constructor: build a dataset from in-memory data.

        Accepts a dataset ``ContextManager``, a ``pandas.DataFrame``, a column
        or record dict, a list of record dicts, or a JSON split table
        (``{"columns": [...], "data": [...]}``). JSON-like inputs are converted
        directly to Arrow (no pandas); a ``ContextManager`` is copied
        server-side with ``CREATE TABLE AS SELECT``, leaving the source
        untouched. ``filename`` and ``dtypes`` are memFrame extensions.
        """
        return await self.aDataFrame(
            data, columns=columns, dtype=dtype, copy=copy,
            filename=filename, dtypes=dtypes,
        )

    async def aDataFrame(
        self,
        data: DataInput,
        columns: Optional[List[str]] = None,
        dtype: Any = None,
        copy: Optional[bool] = None,
        *,
        filename: Optional[str] = None,
        dtypes: Optional[Dict[str, str]] = None,
    ) -> ContextManager:
        """Asynchronous form of :meth:`DataFrame`."""
        if isinstance(data, ContextManager):
            return await self._uploader._aupload_context(
                data,
                filename=filename,
                dtypes=dtypes,
                columns=columns,
                dtype=dtype,
            )
        return await self.aupload_json(
            data,
            filename=filename,
            dtypes=dtypes,
            columns=columns,
            dtype=dtype,
            copy=copy,
        )

    async def __aenter__(self):
        await self.aconnect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.aclose()


