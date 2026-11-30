import json
import logging
from typing import Optional, Dict, Any, List
from memframe.cache import record_call
from memframe.core.analytix.inspection import GeneralTableOps, make_table_ops
from memframe.core.analytix._response import fail
from memframe.core.indexing import assert_user_column, assert_user_columns


logger = logging.getLogger("memFrame")


class TableOpsOrchestrator:
    def __init__(self, memframe_ops_instance):
        self._ops_parent = memframe_ops_instance          # ContextManager
        self._memframe = memframe_ops_instance.memframe   # MemFrame
        self._data_id = memframe_ops_instance._data_id    # explicit data_id
        self._table_ops = None

          

    async def _ensure_ops(self) -> GeneralTableOps:
        if self._table_ops is None:
            await self._ops_parent._ensure_adapter()
            self._table_ops = make_table_ops(self._ops_parent._adapter)
        return self._table_ops

    async def _get_context(self):
        return await self._ops_parent._get_active_context()

    async def head(self, n: int = 10, columns: Optional[List[str]] = None) -> Dict[str, Any]:
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        return await ops.dataframe_head(table, schema, n=n, columns=columns)

    async def tail(self, n: int = 10, columns: Optional[List[str]] = None) -> Dict[str, Any]:
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        return await ops.dataframe_tail(table, schema, n=n, columns=columns)

    async def sample(self, n: int = 10, columns: Optional[List[str]] = None, random_state: Optional[int] = None, ) -> Dict[str, Any]:
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        return await ops.dataframe_sample(
            table,
            schema,
            n=n,
            columns=columns,
            random_state=random_state,
        )

    @record_call(deep_cache=False)
    async def info(self) -> Dict[str, Any]:
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        return await ops.dataframe_info(table, schema)

    @record_call(deep_cache=True)
    async def describe(self, columns: Optional[List[str]] = None) -> Dict[str, Any]:
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        return await ops.dataframe_describe(table, schema, columns=columns)

    @record_call(deep_cache=True)
    async def null_analysis(self, columns: Optional[List[str]] = None) -> Dict[str, Any]:
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        if columns == "*" or columns == ["*"]:
            columns = None
        if columns is not None and not isinstance(columns, list):
            return fail("columns must be a list of column names or '*'")

        return await ops.dataframe_null_analysis(table, schema, columns=columns)

    

    # ── data quality ─────────────────────────────────
    @record_call(deep_cache=True)
    async def data_quality_missing_values(self, columns: List[str]) -> Dict[str, Any]:
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        return await ops.data_quality_missing_values(table, schema, columns)

    @record_call(deep_cache=True)
    async def data_quality_completeness_score(self, columns: List[str]) -> Dict[str, Any]:
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        return await ops.data_quality_completeness_score(table, schema, columns)

    # ── comprehensive ────────────────────────────────
    @record_call(deep_cache=True)
    async def comprehensive_numeric_summary(self, columns: List[str]) -> Dict[str, Any]:
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        return await ops.comprehensive_numeric_summary(table, schema, columns)

    @record_call(deep_cache=True)
    async def statistical_profile_report(self, columns: List[str]) -> Dict[str, Any]:
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        return await ops.statistical_profile_report(table, schema, columns)

    async def full_table(self,  columns: Optional[List[str]] = None,chunk_size: Optional[int] = None,) -> Dict[str, Any]:    
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        return await ops.dataframe_full_table(
            table,
            schema,
            columns=columns,
            chunk_size=chunk_size,
        )

    async def astype(self, columns: Optional[List[str]] = None, dtypes: Optional[List[str]] = None,  dtype_map: Optional[Dict[str, str]] = None,) -> Dict[str, Any]:
        
        ops = await self._ensure_ops()
        table, schema = await self._get_context()

        if dtype_map is None:
            if columns is None or dtypes is None:
                return fail("Provide either dtype_map OR (columns + dtypes)")

            if len(columns) != len(dtypes):
                return fail("columns and dtypes length mismatch")

            dtype_map = dict(zip(columns, dtypes))

        return await ops.dataframe_astype(table, schema, dtype_map=dtype_map)


    @record_call(deep_cache=True)
    async def insert(self, column: str, value: Any) -> Dict[str, Any]:
        ops = await self._ensure_ops()

        try:
            assert_user_column(column)
        except ValueError as exc:
            return fail(str(exc))

        table, schema = await self._get_context()

        result = await ops.dataframe_insert(
            table,
            schema,
            column=column,
            value=value,
        )
        if isinstance(result, dict) and not result.get("is_error"):
            uploader = getattr(self._memframe, "_uploader", None)
            if uploader is not None:
                data_id = self._data_id or self._memframe._active_id
                if data_id:
                    await uploader._refresh_public_view(data_id)
        return result

    async def _adopt_generated(self, target: str, meta: Dict[str, Any]) -> Dict[str, Any]:
        """Adopt a single generated column under ``target``."""
        if not isinstance(target, str):
            return fail("column name must be a string")
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        meta = meta or {}
        generated = list(meta.get("generated_cols") or [])
        new_table = meta.get("new_table")
        if new_table and new_table != table:
            return fail(
                "Only generated columns in the active dataset can be assigned"
            )

        backend = self._memframe._backend
        data_id = self._data_id or self._memframe._active_id
        opidx = meta.get("opidx")
        copy = bool(meta.get("from_cache") and meta.get("assigned"))

        async with backend._locked_op(data_id):
            try:
                assert_user_column(target)
            except ValueError as exc:
                if generated:
                    await ops.dataframe_drop_columns(table, schema, generated)
                return fail(str(exc))
            if len(generated) != 1:
                if generated:
                    await ops.dataframe_drop_columns(table, schema, generated)
                return fail(
                    "Only operations that generate exactly one column can "
                    "be assigned"
                )
            source = generated[0]
            uploader = getattr(self._memframe, "_uploader", None)
            view_dropped = False
            if uploader is not None and data_id and target != source:
                # The op's cache write refreshes the public view with the
                # auto-named column. PostgreSQL then refuses to DROP that
                # column while the view references it; remove the view for the
                # duration of the adopt and rebuild it afterwards.
                view = backend.qualify_table(backend.upload_schema, data_id)
                await backend.execute(f"DROP VIEW IF EXISTS {view}")
                view_dropped = True
            # ponytail: the adopt statements run under the per-dataset lock but
            # not an explicit transaction (DuckDB rejects a second transaction
            # here after the op's cache write). A failed overwrite can leave the
            # generated source column behind; drop it on retry.
            result = await ops.dataframe_adopt_column(
                table,
                schema,
                source=source,
                target=target,
                copy=copy,
            )
            if view_dropped:
                try:
                    await uploader._refresh_public_view(data_id)
                except Exception as exc:
                    logger.warning(
                        "public view refresh failed after assignment: %s", exc
                    )
            if isinstance(result, dict) and not result.get("is_error"):
                mutated = bool(result.get("mutates", True))
                new_epoch = None
                fingerprint = None
                if mutated:
                    new_epoch = await record_call.bump_epoch(backend, data_id)
                    fingerprint = await record_call.fingerprint(
                        backend, table, schema
                    )
                if opidx is not None:
                    if target == source:
                        await self._memframe._aupdate_method_call_entry(
                            data_id, opidx, assigned=True
                        )
                    elif copy:
                        await self._memframe._acopy_method_call_entry(
                            data_id,
                            opidx,
                            target=target,
                            fingerprint=fingerprint,
                            epoch=new_epoch,
                        )
                    else:
                        target_cols = json.dumps([target])
                        await self._memframe._aupdate_method_call_entry(
                            data_id,
                            opidx,
                            generated_cols=target_cols,
                            result_cols=target_cols,
                            base_fingerprint=fingerprint,
                            epoch=new_epoch,
                            assigned=True,
                        )

        return result

    @record_call(deep_cache=True)
    async def rename(self, columns: Dict[str, str]) -> Dict[str, Any]:
        try:
            assert_user_columns(list(columns.keys()) + list(columns.values()))
        except ValueError as exc:
            return fail(str(exc))
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        return await ops.dataframe_rename(table, schema, columns=columns)

    @record_call(deep_cache=True)
    async def update(self, on: str, other_table: str, other_schema: str = "memframe_upload",overwrite: bool = True, errors: str = "ignore",) -> Dict[str, Any]:
        try:
            assert_user_column(on)
        except ValueError as exc:
            return fail(str(exc))
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        if other_schema == "memframe_upload":
            other_schema = schema

        return await ops.dataframe_update(
            table,
            schema,
            other_table=other_table,
            other_schema=other_schema,
            on=on,
            overwrite=overwrite,
            errors=errors,
        )

    # ponytail: resample moved to DateTimeOrchestrator (ctx.dt.resample).
    async def columns(self) -> Dict[str, Any]:
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        return await ops.dataframe_columns(table, schema)

    async def dtypes(self) -> Dict[str, Any]:
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        return await ops.dataframe_dtypes(table, schema)

    async def shape(self) -> Dict[str, Any]:
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        return await ops.dataframe_shape(table, schema)

    async def values(self) -> Dict[str, Any]:
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        return await ops.dataframe_values(table, schema)

    async def items(self):
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        return await ops.dataframe_items(table, schema)

    async def iterrows(self):
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        return await ops.dataframe_iterrows(table, schema)

    async def itertuples(self, index: bool = True):
        ops = await self._ensure_ops()
        table, schema = await self._get_context()
        return await ops.dataframe_itertuples(table, schema, index=index)
