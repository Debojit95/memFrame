from typing import Dict, List, Any, Optional
import math
import re
import traceback
import numpy as np
from collections import namedtuple
from datetime import date, datetime, timezone

from memframe.core.table import TableData
from memframe.db_manager.adapters.base import DatabaseAdapter
from memframe.core.indexing import HIDDEN_COLUMNS, MF_IDX, visible_columns
from memframe.utils.helper import SQLIdentifierSanitizer
from memframe.core.analytix._response import fail, ok


def _apply_map_placeholder(func: str, col_expr: str) -> str:
    # ponytail: substitute the standalone "x" placeholder only, so letters
    # inside function names (MAX(x), exp(x)) survive; string literals holding
    # a bare x are the known ceiling — quote the literal if you need one.
    return re.sub(r"\bx\b", col_expr, func)


class GeneralTableOps:
    """
    DataFrame operations engine following pandas functionality.

    Backend-agnostic logic lives here. The handful of places where DuckDB /
    PostgreSQL / ClickHouse genuinely differ are delegated to small overridable
    "hook" methods (see the ``_limit_offset``, ``_numeric_stat_exprs``,
    ``_cast_expr``, ... family). Concrete backend subclasses in
    ``duckdb.py`` / ``postgres.py`` / ``clickhouse.py`` override only the hooks
    that differ; ClickHouse additionally overrides the few methods with a
    wholly different algorithm (``dataframe_update`` /
    ``_sql_type_for_series``).

    All database access is delegated to the provided DatabaseAdapter.
    """

    def __init__(self, db_adapter: DatabaseAdapter):
        self.db = db_adapter

    # ------------------------------------------------------------------
    # Internal helpers that delegate to the adapter
    # ------------------------------------------------------------------
    async def _exec(self, sql: str, *args):
        return await self.db.execute(sql, *args)

    async def _fetch(self, sql: str, *args):
        return await self.db.fetch(sql, *args)

    async def _fetchval(self, sql: str, *args):
        return await self.db.fetchval(sql, *args)

    async def _fetchrow(self, sql: str, *args):
        return await self.db.fetchrow(sql, *args)

    async def _get_column_types(self, table: str, schema: str) -> Dict[str, str]:
        return await self.db.get_column_types(table, schema)

    async def _get_table_info(self, table: str, schema: str) -> Dict[str, Any]:
        return await self.db.get_table_info(table, schema)

    def _qualified_table(self, table: str, schema: str) -> str:
        safe_table = SQLIdentifierSanitizer.sanitize(table)
        safe_schema = SQLIdentifierSanitizer.sanitize(schema)
        return f'{self.db.quote_identifier(safe_schema)}.{self.db.quote_identifier(safe_table)}'

    # ------------------------------------------------------------------
    # Response builders
    # ------------------------------------------------------------------
    def _success_response(
        self,
        message: str = "",
        involved_cols: Optional[List[str]] = None,
        generated_cols: Optional[List[str]] = None,
        result: Any = None,
        **extra: Any,
    ) -> Dict[str, Any]:
        return ok(message, involved_cols, generated_cols, result, **extra)

    def _error_response(
        self,
        error_message: str,
        involved_cols: Optional[List[str]] = None,
        generated_cols: Optional[List[str]] = None,
        result: Any = None,
        **extra: Any,
    ) -> Dict[str, Any]:
        return fail(error_message, involved_cols, generated_cols, **extra)

    def _unsupported_backend_error(self) -> NotImplementedError:
        return NotImplementedError(
            f"Unsupported database backend for table operation: {self.db.__class__.__name__}"
        )

    def _rows_to_records(self, rows: List[Any]) -> List[Dict[str, Any]]:
        return [dict(row) for row in rows]

    def _records_to_dataframe(self, records: List[Dict[str, Any]], table: Optional[str] = None, schema: Optional[str] = None) -> TableData:
        if table and schema:
            records = self._normalize_records(records, table, schema)
        return TableData.from_records(records)

    def _normalize_records(self, records: List[Dict[str, Any]], table: str, schema: str) -> List[Dict[str, Any]]:
        """Normalize datetime values based on column types.
        For DATE columns, convert datetime to date (strip time component).
        For TIMESTAMP columns, keep as datetime.
        """
        if not records:
            return records

        # This is a sync method - we need column types from a sync context
        # We'll do a best-effort normalization based on value types
        # For true type-based normalization, use the async version below
        normalized = []
        for record in records:
            new_record = {}
            for col, val in record.items():
                if val is not None and hasattr(val, 'date') and not hasattr(val, 'time'):
                    # It's a date object already
                    new_record[col] = val
                elif val is not None and hasattr(val, 'date'):
                    # It's a datetime - check if time component is 00:00:00
                    # We'll convert to date if it looks like a DATE column (midnight timestamp)
                    if val.hour == 0 and val.minute == 0 and val.second == 0 and val.microsecond == 0:
                        new_record[col] = val.date()
                    else:
                        new_record[col] = val
                else:
                    new_record[col] = val
            normalized.append(new_record)
        return normalized

    async def _normalize_records_by_type(self, records: List[Dict[str, Any]], table: str, schema: str) -> List[Dict[str, Any]]:
        """Normalize datetime values based on actual database column types.
        For DATE columns, convert datetime to date (strip time component).
        """
        if not records:
            return records

        column_types = await self._get_column_types(table, schema)
        # Identify DATE columns (not TIMESTAMP)
        date_columns = {
            col for col, dtype in column_types.items()
            if dtype.lower() in ('date', 'date32')
        }

        if not date_columns:
            return records

        normalized = []
        for record in records:
            new_record = {}
            for col, val in record.items():
                if col in date_columns and val is not None and hasattr(val, 'date'):
                    new_record[col] = val.date()
                else:
                    new_record[col] = val
            normalized.append(new_record)
        return normalized

    async def _normalize_frame_by_type(
        self, df: TableData, table: str, schema: str
    ) -> TableData:
        """TableData equivalent of ``_normalize_records_by_type`` (date columns)."""
        if not isinstance(df, TableData) or df.empty:
            return df
        column_types = await self._get_column_types(table, schema)
        date_columns = {
            col for col, dtype in column_types.items()
            if str(dtype).lower() in ("date", "date32")
        }
        for col in date_columns:
            if col not in df.columns:
                continue
            values = []
            for value in df.column(col):
                if isinstance(value, datetime):
                    values.append(value.date())
                elif value is not None and hasattr(value, "date") and not isinstance(value, date):
                    values.append(value.date())
                else:
                    values.append(value)
            df = df.with_column(col, values)
        return df

    async def _get_table_dataframe(
        self, table: str, schema: str, columns: Optional[List[str]] = None
    ) -> TableData:
        table = SQLIdentifierSanitizer.sanitize(table)
        qualified = self._qualified_table(table, schema)
        column_types = await self._get_column_types(table, schema)

        if columns:
            selected_columns = [col for col in columns if col in column_types]
        else:
            selected_columns = list(column_types.keys())

        if selected_columns:
            sanitized = [SQLIdentifierSanitizer.sanitize(col) for col in selected_columns]
            column_clause = ", ".join([f'"{col}"' for col in sanitized])
        else:
            column_clause = "*"

        sql = f"SELECT {column_clause} FROM {qualified}"
        limit = getattr(self.db, "preview_rows", None)
        if limit:
            sql += f" LIMIT {int(limit)}"
        table_data = await self.db.fetch_table(sql)
        return await self._normalize_frame_by_type(table_data, table, schema)

    async def _generate_cache_table_name(self, base_table: str, backend, data_id: str) -> str:
        cache_registry_table = getattr(
            backend, "cache_registry_table", "memframe_csv_registry.memframe_cache_registry"
        )

        max_op = await backend.fetchval(
            f"""
            SELECT COALESCE(MAX(opidx), 0)
            FROM {cache_registry_table}
            WHERE data_id = {backend.placeholder(1)}
            """,
            data_id,
        )
        next_op = (max_op or 0) + 1
        safe_base = SQLIdentifierSanitizer.sanitize(base_table)
        return f"{safe_base}__op_{next_op}"

    def _sql_type_for_values(self, values: List[Any]) -> str:
        """PostgreSQL/DuckDB type mapping for an assignment value list."""
        non_null = [
            value for value in values
            if value is not None
            and not (isinstance(value, float) and math.isnan(value))
        ]
        if not non_null:
            return "TEXT"
        if all(isinstance(v, bool) for v in non_null):
            return "BOOLEAN"
        if all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
            return "BIGINT"
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
            return "DOUBLE PRECISION"
        if all(isinstance(v, datetime) for v in non_null):
            return "TIMESTAMP"
        if all(isinstance(v, date) and not isinstance(v, datetime) for v in non_null):
            return "DATE"
        return "TEXT"

    def _sql_type_for_series(self, series: Any) -> str:
        """Compatibility helper: infer SQL type from a Series-like value."""
        if hasattr(series, "tolist"):
            values = series.tolist()
        else:
            values = list(series)
        return self._sql_type_for_values(values)

    def _normalize_cell_value(self, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, float) and math.isnan(value):
            return None
        if hasattr(value, "to_pydatetime"):
            return value.to_pydatetime()
        if hasattr(value, "total_seconds") and type(value).__name__ == "Timedelta":
            return str(value)
        if hasattr(value, "item"):
            try:
                return value.item()
            except Exception:
                return value
        try:
            if value != value:
                return None
        except Exception:
            pass
        return value

    # ------------------------------------------------------------------
    # Column assignment (insert / overwrite)
    # ------------------------------------------------------------------
    def _coerce_assignment(self, value: Any) -> tuple[Optional[List[Any]], bool]:
        """Return (values, is_scalar) for a public assignment value."""
        if isinstance(value, set):
            raise ValueError(
                "Sets are unordered; pass a list, tuple, or pandas Series"
            )
        if isinstance(value, dict):
            raise ValueError(
                "Unsupported value type: dict. Pass a scalar, list, tuple, "
                "or pandas Series"
            )
        if isinstance(value, np.ndarray):
            if value.ndim != 1:
                raise ValueError("Only 1-D arrays are supported")
            return value.tolist(), False
        if isinstance(value, (list, tuple)):
            return list(value), False
        if type(value).__module__.startswith("pandas") and hasattr(value, "tolist"):
            return value.tolist(), False
        if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
            return None, True
        try:
            return list(value), False
        except TypeError:
            raise ValueError(
                f"Unsupported value type: {type(value).__name__}. Pass a scalar, "
                "list, tuple, or pandas Series"
            )

    @staticmethod
    def _assignment_param(value: Any) -> Any:
        """Convert a Python/scalar value to a DB-bindable value (NA -> NULL)."""
        if value is None:
            return None
        if isinstance(value, float) and math.isnan(value):
            return None
        if hasattr(value, "to_pydatetime"):
            return value.to_pydatetime()
        try:
            if value != value:
                return None
        except (TypeError, ValueError):
            pass
        if hasattr(value, "item"):
            try:
                return value.item()
            except Exception:
                pass
        return value

    def _assignment_values_expr(self, sql_type: str) -> str:
        """Expression mapping the row index onto a bound value array."""
        rid = self.db.quote_identifier(MF_IDX)
        return f"list_extract({self.db.placeholder(1)}, CAST({rid} AS BIGINT) + 1)"

    def _update_stmt(self, qualified: str, set_expr: str) -> str:
        """In-place UPDATE; ClickHouse overrides with ALTER TABLE UPDATE."""
        return f"UPDATE {qualified} SET {set_expr}"

    async def _save_dataframe_as_table(
        self,
        df: TableData,
        schema: str,
        base_table: str,
        backend=None,
        data_id: Optional[str] = None,
        new_table: Optional[str] = None,
    ) -> str:
        if not isinstance(df, TableData):
            df = TableData.from_records(df)
        df_to_store = df

        if df_to_store.index is not None:
            names = []
            for level, name in enumerate(df_to_store.index_names):
                label = name or ("index" if len(df_to_store.index_names) == 1 else f"level_{level}")
                label = str(label)
                while label in df_to_store.columns or label in names:
                    label = f"{label}_{level}"
                names.append(label)
            for level, label in enumerate(names):
                df_to_store = df_to_store.with_column(
                    label, [row[level] for row in df_to_store.index]
                )
            df_to_store = TableData.from_arrow(df_to_store.arrow)

        if df_to_store.column_count == 0:
            df_to_store = TableData.empty_table(["value"])

        rename_map: Dict[str, str] = {}
        used_cols = set()
        for col in df_to_store.columns:
            base_col = SQLIdentifierSanitizer.sanitize(str(col))
            if not base_col:
                base_col = "col"
            safe_col = base_col
            suffix = 1
            while safe_col in used_cols:
                safe_col = f"{base_col}_{suffix}"
                suffix += 1
            rename_map[col] = safe_col
            used_cols.add(safe_col)
        df_to_store = df_to_store.rename_columns(rename_map)

        safe_schema = SQLIdentifierSanitizer.sanitize(schema)
        if new_table:
            candidate = SQLIdentifierSanitizer.sanitize(new_table)
        elif backend is not None and data_id:
            candidate = await self._generate_cache_table_name(base_table, backend, data_id)
        else:
            safe_base = SQLIdentifierSanitizer.sanitize(base_table)
            ts = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
            candidate = f"{safe_base}__op_{ts}"

        table_name = SQLIdentifierSanitizer.sanitize(candidate)
        dedupe_idx = 1
        while await self.db.table_exists(table_name, safe_schema):
            table_name = SQLIdentifierSanitizer.sanitize(f"{candidate}_{dedupe_idx}")
            dedupe_idx += 1

        quoted_schema = self.db.quote_identifier(safe_schema)
        quoted_table = self.db.quote_identifier(table_name)
        qualified_new = f"{quoted_schema}.{quoted_table}"

        col_defs = []
        for col in df_to_store.columns:
            sql_type = self._sql_type_for_values(df_to_store.column(col))
            col_defs.append(f"{self.db.quote_identifier(col)} {sql_type}")
        create_sql = f"CREATE TABLE {qualified_new} ({', '.join(col_defs)})"
        # ClickHouse needs an ENGINE; the default (empty) is correct for PG/DuckDB.
        create_sql += self._create_table_suffix()

        await self._exec(create_sql)

        if not df_to_store.empty:
            rows = [
                [self._normalize_cell_value(v) for v in row]
                for row in df_to_store.rows
            ]
            await self._insert_rows(qualified_new, rows, list(df_to_store.columns))

        return table_name

    # ------------------------------------------------------------------
    # Dispatcher
    # ------------------------------------------------------------------
    async def execute_operation(self, method_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        try:
            if not hasattr(self, method_name):
                return self._error_response(f"Unknown DataFrame method '{method_name}'.")
            method = getattr(self, method_name)
            return await method(**params)
        except Exception as e:
            return self._error_response(f"Dispatcher error: {str(e)}\n{traceback.format_exc()}")

    # ------------------------------------------------------------------
    # Backend-divergence hooks (DuckDB-flavoured defaults)
    # ------------------------------------------------------------------
    def _limit_offset(self, limit: int, offset: int) -> str:
        """SQL suffix for LIMIT/OFFSET; ClickHouse reverses the order."""
        return f"OFFSET {offset} LIMIT {limit}"

    def _random_order_sql(self) -> str:
        return "ORDER BY RANDOM()"

    async def _apply_random_seed(self, random_state: Optional[int]) -> None:
        return None

    def _numeric_stat_exprs(self, col: str) -> Dict[str, str]:
        """Percentile/stddev SQL fragments for describe / numeric_basic_summary."""
        return {
            "q25": f'QUANTILE_CONT("{col}", 0.25)',
            "median": f'QUANTILE_CONT("{col}", 0.5)',
            "q75": f'QUANTILE_CONT("{col}", 0.75)',
            "std": f'STDDEV_SAMP("{col}")',
        }

    async def _list_table_columns(self, schema: str, table: str) -> List[str]:
        rows = await self._fetch(f"""
            SELECT column_name
            FROM information_schema.columns
            WHERE table_name = '{table}'
            AND table_schema = '{schema}'
        """)
        return [row["column_name"] for row in rows]

    def _create_table_suffix(self) -> str:
        return ""

    async def _insert_rows(self, qualified: str, rows: List[List[Any]], columns: List[str]) -> None:
        quoted_cols = ", ".join(self.db.quote_identifier(c) for c in columns)
        placeholders = ", ".join(self.db.placeholder(i + 1) for i in range(len(columns)))
        insert_sql = f"INSERT INTO {qualified} ({quoted_cols}) VALUES ({placeholders})"
        for values in rows:
            await self._exec(insert_sql, *values)

    def _dtype_translation_map(self) -> Dict[str, str]:
        return {
            "int": "INTEGER", "int8": "INTEGER", "int16": "INTEGER", "int32": "INTEGER",
            "int64": "BIGINT",
            "float": "FLOAT", "float32": "FLOAT",
            "float64": "DOUBLE", "double": "DOUBLE",
            "str": "TEXT", "string": "TEXT", "text": "TEXT",
        }

    def _cast_expr(self, col_safe: str, target_type: str, source_type: str, requested_dtype: str) -> str:
        return f'CAST("{col_safe}" AS {target_type}) AS "{col_safe}"'

    def _row_value(self, row: Any, col: str, columns: List[str]) -> Any:
        # DuckDB returns bare tuples
        return row[0]

    def _row_to_dict(self, row: Any, columns: List[str]) -> Dict[str, Any]:
        return dict(zip(columns, row))

    def _row_to_list(self, row: Any, columns: List[str]) -> List[Any]:
        return list(row)

    # ------------------------------------------------------------------
    # DataFrame operations
    # ------------------------------------------------------------------
    async def dataframe_head(self, table: str, schema: str, n: int = 10, columns: Optional[List[str]] = None, **kwargs) -> Dict[str, Any]:
        try:
            table = SQLIdentifierSanitizer.sanitize(table)
            qualified = self._qualified_table(table, schema)
            column_types = await self._get_column_types(table, schema)

            visible = visible_columns(column_types.keys())
            if columns:
                selected = [c for c in columns if c in column_types and str(c) not in HIDDEN_COLUMNS]
                if not selected:
                    selected = visible
            else:
                selected = visible

            if selected:
                sanitized = [SQLIdentifierSanitizer.sanitize(c) for c in selected]
                column_clause = ", ".join([f'"{c}"' for c in sanitized])
            else:
                column_clause = "*"

            order_clause = ' ORDER BY "_mf_idx"' if "_mf_idx" in column_types else ""
            rows = await self._fetch(
                f"SELECT {column_clause} FROM {qualified}{order_clause} LIMIT {n}"
            )
            records = self._rows_to_records(rows)
            records = await self._normalize_records_by_type(records, table, schema)
            df = TableData.from_records(records)

            msg = f"Returned first {n} rows from '{table}'"
            if selected and len(selected) < 20:
                msg += f" (columns: {', '.join(selected)})"

            return self._success_response(
                involved_cols=selected,
                message=msg,
                result=df,
                result_metadata={"row_count": len(records), "selected_columns": selected},
            )
        except Exception as e:
            return self._error_response(f"dataframe_head error: {str(e)}\n{traceback.format_exc()}")

    async def dataframe_tail(self, table: str, schema: str, n: int = 10, columns: Optional[List[str]] = None, **kwargs) -> Dict[str, Any]:
        try:
            table = SQLIdentifierSanitizer.sanitize(table)
            qualified = self._qualified_table(table, schema)

            total_rows = await self._fetchval(f"SELECT COUNT(*) FROM {qualified}") or 0
            offset = max(0, total_rows - n)

            column_types = await self._get_column_types(table, schema)

            visible = visible_columns(column_types.keys())
            if columns:
                selected = [c for c in columns if c in column_types and str(c) not in HIDDEN_COLUMNS]
                if not selected:
                    selected = visible
            else:
                selected = visible

            if selected:
                sanitized = [SQLIdentifierSanitizer.sanitize(c) for c in selected]
                column_clause = ", ".join([f'"{c}"' for c in sanitized])
            else:
                column_clause = "*"

            order_clause = ' ORDER BY "_mf_idx"' if "_mf_idx" in column_types else ""
            query = (
                f"SELECT {column_clause} FROM {qualified}{order_clause} "
                f"{self._limit_offset(n, offset)}"
            )

            rows = await self._fetch(query)
            records = self._rows_to_records(rows)
            records = await self._normalize_records_by_type(records, table, schema)

            return self._success_response(
                involved_cols=selected,
                message=f"Returned last {n} rows from '{table}'",
                result=TableData.from_records(records),
                result_metadata={"row_count": len(records), "total_rows": total_rows},
            )
        except Exception as e:
            return self._error_response(f"dataframe_tail error: {str(e)}\n{traceback.format_exc()}")

    async def dataframe_sample(self, table: str, schema: str, n: int = 10, columns: Optional[List[str]] = None, random_state: Optional[int] = None, **kwargs) -> Dict[str, Any]:
        try:
            table = SQLIdentifierSanitizer.sanitize(table)
            qualified = self._qualified_table(table, schema)

            await self._apply_random_seed(random_state)

            column_types = await self._get_column_types(table, schema)

            if columns:
                selected = [c for c in columns if c in column_types and str(c) not in HIDDEN_COLUMNS]
                if not selected:
                    selected = visible_columns(column_types.keys())
            else:
                selected = visible_columns(column_types.keys())

            if selected:
                sanitized = [SQLIdentifierSanitizer.sanitize(c) for c in selected]
                column_clause = ", ".join([f'"{c}"' for c in sanitized])
            else:
                column_clause = "*"

            query = f"""
                SELECT {column_clause}
                FROM {qualified}
                {self._random_order_sql()}
                LIMIT {n}
            """
            rows = await self._fetch(query)
            records = self._rows_to_records(rows)
            records = await self._normalize_records_by_type(records, table, schema)

            msg = f"Returned {n} random samples from '{table}'"
            if random_state is not None:
                msg += f" (random_state={random_state})"

            return self._success_response(
                involved_cols=selected,
                message=msg,
                result=TableData.from_records(records),
                result_metadata={"row_count": len(records), "sample_size": n},
            )
        except Exception as e:
            return self._error_response(f"dataframe_sample error: {str(e)}\n{traceback.format_exc()}")

    async def dataframe_info(self, table: str, schema: str, columns: Optional[List[str]] = None, **kwargs) -> Dict[str, Any]:
        try:
            table = SQLIdentifierSanitizer.sanitize(table)
            qualified = self._qualified_table(table, schema)

            table_info = await self._get_table_info(table, schema)
            if "error" in table_info:
                return self._error_response(table_info["error"])
            table_info["columns"] = {
                k: v for k, v in table_info["columns"].items()
                if str(k) not in HIDDEN_COLUMNS
            }
            table_info["column_count"] = len(table_info["columns"])

            column_details = []

            for col_name, data_type in table_info["columns"].items():
                null_count = await self._fetchval(
                    f'SELECT COUNT(*) FROM {qualified} WHERE "{col_name}" IS NULL'
                ) or 0

                distinct_count = await self._fetchval(
                    f'SELECT COUNT(DISTINCT "{col_name}") FROM {qualified}'
                ) or 0

                column_details.append({
                    "column_name": col_name,
                    "data_type": data_type,
                    "null_count": null_count,
                    "non_null_count": table_info["row_count"] - null_count,
                    "null_percentage": (
                        (null_count / table_info["row_count"]) * 100
                        if table_info["row_count"] > 0 else 0
                    ),
                    "distinct_count": distinct_count,
                })

            df = self._records_to_dataframe(column_details)

            msg = f"Table '{table}' info: {table_info['row_count']} rows × {table_info['column_count']} columns"

            return self._success_response(
                involved_cols=list(table_info["columns"].keys()),
                generated_cols=list(df.columns),
                message=msg,
                result=df,
                result_metadata={
                    "row_count": len(column_details),
                    "table_info": table_info,
                    "memory_usage": {
                        "total_size": table_info["total_size"],
                        "table_size": table_info["table_size"],
                    },
                },
            )
        except Exception as e:
            return self._error_response(
                f"dataframe_info error: {str(e)}\n{traceback.format_exc()}"
            )

    async def dataframe_describe(self, table: str, schema: str, columns: Optional[List[str]] = None, **kwargs) -> Dict[str, Any]:
        try:
            table = SQLIdentifierSanitizer.sanitize(table)
            qualified = self._qualified_table(table, schema)

            column_types = await self._get_column_types(table, schema)

            numeric_types = [
                "integer", "bigint", "smallint", "decimal", "numeric",
                "real", "double", "double precision", "float", "float8", "float4",
                "int", "uint"
            ]

            if not columns:
                columns = [
                    col for col, dtype in column_types.items()
                    if str(col) not in HIDDEN_COLUMNS
                    and any(nt in dtype.lower() for nt in numeric_types)
                ]

            if not columns:
                return self._error_response("No numeric columns found for descriptive statistics")

            sanitized = [SQLIdentifierSanitizer.sanitize(c) for c in columns]
            column_stats = {}

            for col in sanitized:
                exprs = self._numeric_stat_exprs(col)
                q25_expr = exprs["q25"]
                median_expr = exprs["median"]
                q75_expr = exprs["q75"]
                std_expr = exprs["std"]

                stats_sql = f"""
                    SELECT
                        COUNT("{col}") as count,
                        AVG("{col}") as mean,
                        {std_expr} as std,
                        MIN("{col}") as min,
                        {q25_expr} as q25,
                        {median_expr} as median,
                        {q75_expr} as q75,
                        MAX("{col}") as max
                    FROM {qualified}
                    WHERE "{col}" IS NOT NULL
                """
                row = await self._fetchrow(stats_sql)

                if row:
                    column_stats[col] = {
                        "count": float(row["count"]) if row["count"] else 0,
                        "mean": float(row["mean"]) if row["mean"] is not None else None,
                        "std": float(row["std"]) if row["std"] is not None else None,
                        "min": float(row["min"]) if row["min"] is not None else None,
                        "25%": float(row["q25"]) if row["q25"] is not None else None,
                        "50%": float(row["median"]) if row["median"] is not None else None,
                        "75%": float(row["q75"]) if row["q75"] is not None else None,
                        "max": float(row["max"]) if row["max"] is not None else None,
                    }

            summary_stats = {
                "statistic": ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
            }

            for col in sanitized:
                if col in column_stats:
                    summary_stats[col] = [
                        column_stats[col]["count"],
                        column_stats[col]["mean"],
                        column_stats[col]["std"],
                        column_stats[col]["min"],
                        column_stats[col]["25%"],
                        column_stats[col]["50%"],
                        column_stats[col]["75%"],
                        column_stats[col]["max"],
                    ]

            records = []
            num_rows = len(summary_stats["statistic"])

            for i in range(num_rows):
                row = {"statistic": summary_stats["statistic"][i]}
                for col in sanitized:
                    if col in summary_stats:
                        row[col] = summary_stats[col][i]
                records.append(row)

            df = self._records_to_dataframe(records)

            return self._success_response(
                involved_cols=columns,
                generated_cols=list(df.columns),
                message=f"Descriptive statistics for {len(columns)} numeric columns in '{table}'",
                result=df,
                result_metadata={
                    "row_count": len(records),
                    "columns": ["statistic"] + sanitized,
                    "numeric_columns_analyzed": columns,
                },
            )
        except Exception as e:
            return self._error_response(
                f"dataframe_describe error: {str(e)}\n{traceback.format_exc()}"
            )

    async def dataframe_null_analysis(self, table: str, schema: str, columns: Optional[List[str]] = None, **kwargs) -> Dict[str, Any]:
        try:
            table = SQLIdentifierSanitizer.sanitize(table)
            qualified = self._qualified_table(table, schema)

            total_rows = await self._fetchval(f"SELECT COUNT(*) FROM {qualified}") or 0

            actual_columns = visible_columns(await self._list_table_columns(schema, table))

            if not actual_columns:
                return self._error_response("No columns found in table")

            if columns is None or columns == "*" or columns == ["*"]:
                target_columns = actual_columns
            else:
                target_columns = [c for c in columns if c in actual_columns]

                if not target_columns:
                    return self._error_response(
                        f"No valid columns found. Available columns: {actual_columns}"
                    )

            sanitized = [SQLIdentifierSanitizer.sanitize(c) for c in target_columns]

            null_rows = []

            for col in sanitized:
                null_count = await self._fetchval(
                    f'SELECT COUNT(*) FROM {qualified} WHERE "{col}" IS NULL'
                ) or 0

                pct = (null_count / total_rows * 100) if total_rows > 0 else 0.0

                null_rows.append({
                    "column_name": col,
                    "contains_null": null_count > 0,
                    "percent_missing": round(pct, 2),
                })

            df = self._records_to_dataframe(null_rows)

            if not df.empty:
                df = df.set_index("column_name")
                cols_with_nulls = sum(
                    1 for value in df.column("contains_null") if value
                )
                missing_values = [
                    v for v in df.column("percent_missing") if v is not None
                ]
                max_pct = max(missing_values) if missing_values else 0
                avg_pct = (
                    sum(missing_values) / len(missing_values)
                    if missing_values else 0
                )
            else:
                cols_with_nulls = 0
                max_pct = 0
                avg_pct = 0

            return self._success_response(
                involved_cols=target_columns,
                generated_cols=list(df.columns),
                message=f"Null analysis for '{table}' ({len(target_columns)} columns analyzed)",
                result=df,
                result_metadata={
                    "row_count": len(df),
                    "summary": {
                        "total_rows_analyzed": total_rows,
                        "columns_analyzed": len(target_columns),
                        "columns_with_nulls": cols_with_nulls,
                        "maximum_null_percentage": round(float(max_pct), 2),
                        "average_null_percentage": round(float(avg_pct), 2),
                    },
                },
            )
        except Exception as e:
            return self._error_response(
                f"dataframe_null_analysis error: {str(e)}\n{traceback.format_exc()}"
            )

    # ------------------------------------------------------------------
    # Data Quality Reports
    # ------------------------------------------------------------------
    async def numeric_basic_summary(
        self, table: str, schema: str, column: str
    ) -> Dict[str, Any]:
        try:
            safe_col = SQLIdentifierSanitizer.sanitize(column)
            q = self._qualified_table(table, schema)
            exprs = self._numeric_stat_exprs(safe_col)
            q25 = exprs["q25"]
            median_expr = exprs["median"]
            q75 = exprs["q75"]
            std_expr = exprs["std"]

            stats_sql = f"""
                SELECT
                    COUNT("{safe_col}") as count,
                    AVG("{safe_col}") as mean,
                    {std_expr} as std,
                    MIN("{safe_col}") as min,
                    {q25} as q25,
                    {median_expr} as median,
                    {q75} as q75,
                    MAX("{safe_col}") as max,
                    COUNT(*) - COUNT("{safe_col}") as nulls
                FROM {q}
            """
            row = await self._fetchrow(stats_sql)
            if row is None:
                return self._error_response(f"No data returned for column '{column}'", [column])

            summary = {
                "count": float(row["count"]) if row["count"] else 0,
                "mean": float(row["mean"]) if row["mean"] is not None else None,
                "std": float(row["std"]) if row["std"] is not None else None,
                "min": float(row["min"]) if row["min"] is not None else None,
                "25%": float(row["q25"]) if row["q25"] is not None else None,
                "50%": float(row["median"]) if row["median"] is not None else None,
                "75%": float(row["q75"]) if row["q75"] is not None else None,
                "max": float(row["max"]) if row["max"] is not None else None,
                "nulls": int(row["nulls"]) if row["nulls"] else 0,
            }
            msg = f"Basic numeric summary for '{column}'"
            return self._success_response(
                message=msg,
                involved_cols=[column],
                result=summary,
            )
        except Exception as e:
            return self._error_response(f"numeric_basic_summary error: {str(e)}", [column])

    async def data_quality_missing_values(
        self, table: str, schema: str, columns: List[str]
    ) -> Dict[str, Any]:
        try:
            q = self._qualified_table(table, schema)
            total = await self._fetchval(f'SELECT COUNT(*) FROM {q}')
            result = {}
            for col in columns:
                safe_col = SQLIdentifierSanitizer.sanitize(col)
                non_null = await self._fetchval(f'SELECT COUNT("{safe_col}") FROM {q}')
                missing = total - non_null
                result[col] = {"total": total, "non_null": non_null, "missing": missing,
                               "missing_pct": (missing/total*100) if total else 0}
            high_missing = [c for c, v in result.items() if v["missing_pct"] > 50]
            msg = (f"Missing value analysis: {len(columns)} columns, "
                   f"{len(high_missing)} columns over 50% missing")
            return self._success_response(message=msg, involved_cols=columns, result=result)
        except Exception as e:
            return self._error_response(str(e), columns)

    async def data_quality_completeness_score(
        self, table: str, schema: str, columns: List[str]
    ) -> Dict[str, Any]:
        try:
            q = self._qualified_table(table, schema)
            total = await self._fetchval(f'SELECT COUNT(*) FROM {q}')
            scores = {}
            for col in columns:
                safe_col = SQLIdentifierSanitizer.sanitize(col)
                non_null = await self._fetchval(f'SELECT COUNT("{safe_col}") FROM {q}')
                scores[col] = {"completeness": (non_null/total*100) if total else 0}
            avg_comp = sum(v["completeness"] for v in scores.values()) / len(scores) if scores else 0
            msg = f"Completeness scores: {len(columns)} columns, average {avg_comp:.1f}%"
            return self._success_response(message=msg, involved_cols=columns, result=scores)
        except Exception as e:
            return self._error_response(str(e), columns)

    async def comprehensive_numeric_summary(
        self, table: str, schema: str, columns: List[str]
    ) -> Dict[str, Any]:
        try:
            summaries = {}
            for col in columns[:20]:  # performance limit
                res = await self.numeric_basic_summary(table, schema, col)
                if not res["is_error"]:
                    summaries[col] = res["result"]
            msg = f"Comprehensive numeric summary for {len(summaries)} columns"
            return self._success_response(message=msg, involved_cols=columns[:20], result=summaries)
        except Exception as e:
            return self._error_response(str(e), columns)

    async def statistical_profile_report(
        self, table: str, schema: str, columns: List[str]
    ) -> Dict[str, Any]:
        try:
            comp = await self.data_quality_completeness_score(table, schema, columns)
            num = await self.comprehensive_numeric_summary(table, schema, columns)
            msg = f"Statistical profile for '{table}': {len(columns)} columns"
            return self._success_response(message=msg, involved_cols=columns, result={"completeness": comp, "numeric": num})
        except Exception as e:
            return self._error_response(str(e), columns)

    async def dataframe_full_table(self, table: str, schema: str, columns: Optional[List[str]] = None, chunk_size: Optional[int] = None, **kwargs) -> Dict[str, Any]:
        try:
            table = SQLIdentifierSanitizer.sanitize(table)
            qualified = self._qualified_table(table, schema)
            column_types = await self._get_column_types(table, schema)

            if columns:
                selected = [c for c in columns if c in column_types]
                if not selected:
                    selected = list(column_types.keys())
            else:
                selected = list(column_types.keys())

            if selected:
                sanitized = [SQLIdentifierSanitizer.sanitize(c) for c in selected]
                column_clause = ", ".join([f'"{c}"' for c in sanitized])
            else:
                column_clause = "*"
                selected = list(column_types.keys())

            if chunk_size is not None:
                if not isinstance(chunk_size, int) or chunk_size <= 0:
                    return self._error_response("chunk_size must be a positive integer")

                async def iterator():
                    offset = 0
                    while True:
                        df = await self.db.fetch_table(
                            f"SELECT {column_clause} FROM {qualified} {self._limit_offset(chunk_size, offset)}"
                        )
                        if df.empty:
                            break
                        yield await self._normalize_frame_by_type(df, table, schema)
                        offset += chunk_size

                return self._success_response(
                    message=f"Streaming full table '{table}'",
                    involved_cols=selected,
                    result=None,
                    iterator=iterator(),
                    chunk_size=chunk_size,
                )

            df = await self.db.fetch_table(
                f"SELECT {column_clause} FROM {qualified}"
            )
            df = await self._normalize_frame_by_type(df, table, schema)

            msg = f"Returned full table '{table}' with {len(df)} rows"
            if selected and len(selected) < 20:
                msg += f" (columns: {', '.join(selected)})"

            return self._success_response(
                involved_cols=selected,
                message=msg,
                result=df,
                result_metadata={"row_count": len(df), "full_table": True},
            )
        except Exception as e:
            return self._error_response(f"dataframe_full_table error: {str(e)}\n{traceback.format_exc()}")

    # ------------------------------------------------------------------
    # Additional DataFrame Operations
    # ------------------------------------------------------------------
    async def dataframe_astype(self, table: str, schema: str, dtype_map: Dict[str, str], **kwargs) -> Dict[str, Any]:
        try:
            table = SQLIdentifierSanitizer.sanitize(table)
            qualified = self._qualified_table(table, schema)

            if not dtype_map:
                return self._error_response("dtype_map cannot be empty")

            column_types = await self._get_column_types(table, schema)
            actual_columns = set(column_types.keys())

            translation = self._dtype_translation_map()

            normalized_map = {}
            requested_dtype_map = {}

            for col, dtype in dtype_map.items():
                if col not in actual_columns:
                    return self._error_response(f"Column '{col}' does not exist")

                dtype_lower = dtype.lower()

                if dtype_lower not in translation:
                    return self._error_response(f"Unsupported dtype '{dtype}'")

                normalized_map[col] = translation[dtype_lower]
                requested_dtype_map[col] = dtype_lower

            select_parts = []
            for col, dtype in normalized_map.items():
                col_safe = SQLIdentifierSanitizer.sanitize(col)
                select_parts.append(
                    self._cast_expr(col_safe, dtype, column_types[col].lower(), requested_dtype_map[col])
                )

            query = f"SELECT {', '.join(select_parts)} FROM {qualified}"

            rows = await self._fetch(query)
            records = self._rows_to_records(rows)
            records = await self._normalize_records_by_type(records, table, schema)
            df = TableData.from_records(records)

            return self._success_response(
                message=f"Returned casted columns from '{table}'",
                involved_cols=list(normalized_map.keys()),
                generated_cols=list(normalized_map.keys()),
                result=df,
                result_metadata={
                    "row_count": len(df),
                    "casted_columns": normalized_map
                },
            )
        except Exception as e:
            return self._error_response(str(e))

    async def dataframe_insert(self, table: str, schema: str, column: str, value: Any, **kwargs) -> Dict[str, Any]:
        try:
            table = SQLIdentifierSanitizer.sanitize(table)
            column = SQLIdentifierSanitizer.sanitize(column)
            qualified = self._qualified_table(table, schema)

            total_rows = int(
                await self._fetchval(f"SELECT COUNT(*) FROM {qualified}") or 0
            )
            values, is_scalar = self._coerce_assignment(value)
            if not is_scalar and len(values) != total_rows:
                return self._error_response(
                    f"Length mismatch: Expected {total_rows}, got {len(values)}"
                )

            column_types = await self._get_column_types(table, schema)
            if not is_scalar and total_rows and MF_IDX not in column_types:
                return self._error_response(
                    "Active table has no immutable row index; re-upload or "
                    "activate the dataset first."
                )

            sql_type = self._sql_type_for_values(
                [value] if is_scalar else values
            )
            col_q = self.db.quote_identifier(column)
            created = column not in column_types
            if created:
                await self._exec(
                    f"ALTER TABLE {qualified} ADD COLUMN {col_q} {sql_type}"
                )

            if total_rows:
                if is_scalar:
                    await self._exec(
                        self._update_stmt(
                            qualified,
                            f"{col_q} = {self.db.placeholder(1)}",
                        ),
                        self._assignment_param(value),
                    )
                else:
                    params = [self._assignment_param(v) for v in values]
                    await self._exec(
                        self._update_stmt(
                            qualified,
                            f"{col_q} = {self._assignment_values_expr(sql_type)}",
                        ),
                        params,
                    )

            sql = f"SELECT * FROM {qualified}"
            limit = getattr(self.db, "preview_rows", None)
            if limit:
                sql += f" LIMIT {int(limit)}"
            rows = await self._fetch(sql)
            records = self._rows_to_records(rows)
            records = await self._normalize_records_by_type(records, table, schema)
            current_df = TableData.from_records(records)

            action = "created" if created else "updated"
            return self._success_response(
                message=(
                    f"Column '{column}' {action} successfully with "
                    f"{total_rows} values"
                ),
                involved_cols=[],
                generated_cols=[column],
                result=current_df,
                new_table=table,
                cache_kind="ref",
                ref_schema=schema,
                ref_table=table,
                result_cols=[column],
                mutates=True,
            )
        except Exception as e:
            return self._error_response(str(e))

    async def dataframe_adopt_column(
        self, table: str, schema: str, source: str, target: str,
        copy: bool = False, **kwargs,
    ) -> Dict[str, Any]:
        """Name a generated column, or copy it to an additional name."""
        try:
            table = SQLIdentifierSanitizer.sanitize(table)
            source = SQLIdentifierSanitizer.sanitize(source)
            target = SQLIdentifierSanitizer.sanitize(target)
            if target == MF_IDX or source == MF_IDX:
                return self._error_response(
                    f"'{MF_IDX}' is a reserved internal column"
                )
            qualified = self._qualified_table(table, schema)
            column_types = await self._get_column_types(table, schema)
            src_type = column_types.get(source)
            if src_type is None:
                return self._error_response(
                    f"Generated column '{source}' was not found"
                )

            mutated = True
            if target == source:
                mutated = False
            elif copy:
                if target not in column_types:
                    await self._exec(
                        f"ALTER TABLE {qualified} ADD COLUMN "
                        f"{self.db.quote_identifier(target)} {src_type}"
                    )
                await self._exec(
                    self._update_stmt(
                        qualified,
                        f"{self.db.quote_identifier(target)} = "
                        f"{self.db.quote_identifier(source)}",
                    )
                )
            elif target in column_types:
                await self._exec(
                    self._update_stmt(
                        qualified,
                        f"{self.db.quote_identifier(target)} = "
                        f"{self.db.quote_identifier(source)}",
                    )
                )
                await self._exec(
                    f"ALTER TABLE {qualified} DROP COLUMN "
                    f"{self.db.quote_identifier(source)}"
                )
            else:
                await self._exec(
                    f"ALTER TABLE {qualified} RENAME COLUMN "
                    f"{self.db.quote_identifier(source)} TO "
                    f"{self.db.quote_identifier(target)}"
                )

            current_df = await self._get_table_dataframe(table, schema)
            return self._success_response(
                message=f"Column '{source}' assigned to '{target}'",
                involved_cols=[source],
                generated_cols=[target],
                result=current_df,
                new_table=table,
                cache_kind="ref",
                ref_schema=schema,
                ref_table=table,
                result_cols=[target],
                mutates=mutated,
            )
        except Exception as e:
            return self._error_response(str(e))

    async def dataframe_drop_columns(
        self, table: str, schema: str, columns: List[str], **kwargs,
    ) -> Dict[str, Any]:
        """Best-effort in-place removal of generated columns."""
        try:
            table = SQLIdentifierSanitizer.sanitize(table)
            qualified = self._qualified_table(table, schema)
            dropped = []
            for column in columns:
                safe = SQLIdentifierSanitizer.sanitize(column)
                if safe == MF_IDX:
                    continue
                await self._exec(
                    f"ALTER TABLE {qualified} DROP COLUMN IF EXISTS "
                    f"{self.db.quote_identifier(safe)}"
                )
                dropped.append(safe)
            current_df = await self._get_table_dataframe(table, schema)
            return self._success_response(
                message=f"Dropped generated columns: {dropped}",
                result=current_df,
                new_table=table,
                mutates=bool(dropped),
            )
        except Exception as e:
            return self._error_response(str(e))

    async def dataframe_map(self, table: str, schema: str, func: str, na_action: Optional[str] = None, columns: Optional[List[str]] = None, datetime_action: str = "skip", **kwargs) -> Dict[str, Any]:
        try:
            table = SQLIdentifierSanitizer.sanitize(table)
            qualified = self._qualified_table(table, schema)

            if not isinstance(func, str):
                return self._error_response("func must be a SQL expression string using 'x' as placeholder")

            column_types = await self._get_column_types(table, schema)

            numeric_types = [
                "integer", "bigint", "smallint", "decimal", "numeric",
                "real", "double", "double precision", "float", "float8", "float4",
                "int", "int4", "int8"
            ]

            string_types = [
                "text", "varchar", "char", "character varying", "string"
            ]

            datetime_types = [
                "date",
                "timestamp",
                "timestamp without time zone",
                "timestamp with time zone",
                "datetime"
            ]

            boolean_types = ["boolean", "bool"]

            if columns is None or columns == "*" or columns == ["*"]:
                target_columns = list(column_types.keys())
            else:
                target_columns = [c for c in columns if c in column_types]

            if not target_columns:
                return self._error_response("No valid columns selected")

            select_parts = []
            applied_cols = []
            skipped_cols = []

            for col in target_columns:
                col_safe = SQLIdentifierSanitizer.sanitize(col)
                dtype = column_types[col].lower()

                expr = _apply_map_placeholder(func, f'"{col_safe}"')

                if any(nt in dtype for nt in numeric_types):
                    final_expr = expr

                elif any(st in dtype for st in string_types):
                    if any(fn in func.upper() for fn in ["UPPER", "LOWER", "LENGTH", "TRIM"]):
                        final_expr = expr
                    else:
                        skipped_cols.append(col)
                        continue

                elif any(bt in dtype for bt in boolean_types):
                    if any(op in func for op in ["*", "+", "-", "/", "%"]):
                        expr = _apply_map_placeholder(func, f'CAST("{col_safe}" AS INTEGER)')
                        final_expr = expr
                    else:
                        skipped_cols.append(col)
                        continue

                elif any(dt in dtype for dt in datetime_types):

                    if datetime_action == "skip":
                        skipped_cols.append(col)
                        continue

                    elif datetime_action == "keep":
                        select_parts.append(f'"{col_safe}"')
                        applied_cols.append(col)
                        continue

                    elif datetime_action == "cast_string":
                        expr = _apply_map_placeholder(func, f'CAST("{col_safe}" AS TEXT)')
                        final_expr = expr

                    elif datetime_action == "extract_epoch":
                        expr = _apply_map_placeholder(func, f'EXTRACT(EPOCH FROM "{col_safe}")')
                        final_expr = expr

                    elif datetime_action == "error":
                        return self._error_response(
                            f"Datetime column '{col}' not allowed with current expression"
                        )

                    else:
                        return self._error_response(
                            f"Invalid datetime_action '{datetime_action}'"
                        )

                else:
                    skipped_cols.append(col)
                    continue

                if na_action == "ignore":
                    final_expr = f'CASE WHEN "{col_safe}" IS NULL THEN NULL ELSE {final_expr} END'

                select_parts.append(f'{final_expr} AS "{col_safe}"')
                applied_cols.append(col)

            if not select_parts:
                return self._error_response("No columns compatible with the given expression")

            query = f"SELECT {', '.join(select_parts)} FROM {qualified}"
            limit = getattr(self.db, "preview_rows", None)
            if limit:
                query += f" LIMIT {int(limit)}"

            rows = await self._fetch(query)
            records = self._rows_to_records(rows)
            records = await self._normalize_records_by_type(records, table, schema)
            df = TableData.from_records(records)

            return self._success_response(
                message=f"Applied map on {len(applied_cols)} columns, skipped {len(skipped_cols)}",
                involved_cols=target_columns,
                generated_cols=applied_cols,
                result=df,
                result_metadata={
                    "row_count": len(df),
                    "column_count": len(df.columns),
                    "applied_columns": applied_cols,
                    "skipped_columns": skipped_cols,
                    "expression": func,
                    "datetime_action": datetime_action,
                    "na_action": na_action,
                },
            )
        except Exception as e:
            return self._error_response(
                f"dataframe_map error: {str(e)}\n{traceback.format_exc()}"
            )

    async def dataframe_rename(self, table: str, schema: str, columns: Dict[str, str], **kwargs) -> Dict[str, Any]:
        try:
            table = SQLIdentifierSanitizer.sanitize(table)
            qualified = self._qualified_table(table, schema)

            for old, new in columns.items():
                old_safe = SQLIdentifierSanitizer.sanitize(old)
                new_safe = SQLIdentifierSanitizer.sanitize(new)
                await self._exec(
                    f'ALTER TABLE {qualified} RENAME COLUMN "{old_safe}" TO "{new_safe}"'
                )

            current_df = await self.dataframe_head(table, schema)

            return self._success_response(
                message="Columns renamed",
                involved_cols=list(columns.keys()),
                generated_cols=list(columns.values()),
                result=current_df,
                column_mapping=columns,
            )
        except Exception as e:
            return self._error_response(str(e))

    async def dataframe_update(self, table: str, schema: str, other_table: str, other_schema: str, on: str, overwrite: bool = True, errors: str = "ignore", **kwargs) -> Dict[str, Any]:
        try:
            table = SQLIdentifierSanitizer.sanitize(table)
            other_table = SQLIdentifierSanitizer.sanitize(other_table)
            on = SQLIdentifierSanitizer.sanitize(on)

            t1 = self._qualified_table(table, schema)
            t2 = self._qualified_table(other_table, other_schema)

            if errors not in ["ignore", "raise"]:
                return self._error_response("errors must be 'ignore' or 'raise'")

            target_cols = await self._get_column_types(table, schema)
            source_cols = await self._get_column_types(other_table, other_schema)

            common_cols = [c for c in target_cols if c in source_cols and c != on]

            if not common_cols:
                return self._success_response(
                    message="No overlapping columns to update",
                    involved_cols=[],
                    generated_cols=[]
                )

            if errors == "raise":
                for col in common_cols:
                    conflict = await self._fetchval(f"""
                        SELECT COUNT(*)
                        FROM {t1}
                        JOIN {t2} ON {t1}."{on}" = {t2}."{on}"
                        WHERE {t1}."{col}" IS NOT NULL AND {t2}."{col}" IS NOT NULL
                    """)
                    if conflict > 0:
                        return self._error_response(
                            f"Conflict detected in column '{col}'"
                        )

            assignments = []

            for col in common_cols:
                col_safe = SQLIdentifierSanitizer.sanitize(col)

                if overwrite:
                    expr = f"""
                    "{col_safe}" = CASE
                        WHEN {t2}."{col_safe}" IS NOT NULL THEN {t2}."{col_safe}"
                        ELSE {t1}."{col_safe}"
                    END
                    """
                else:
                    expr = f"""
                    "{col_safe}" = CASE
                        WHEN {t1}."{col_safe}" IS NULL AND {t2}."{col_safe}" IS NOT NULL
                        THEN {t2}."{col_safe}"
                        ELSE {t1}."{col_safe}"
                    END
                    """

                assignments.append(expr)

            assignment_sql = ", ".join(assignments)

            await self._exec(f"""
                UPDATE {t1}
                SET {assignment_sql}
                FROM {t2}
                WHERE {t1}."{on}" = {t2}."{on}"
            """)

            sample_rows = await self._fetch(f"""
                SELECT *
                FROM {t1}
                LIMIT 10
            """)

            records = self._rows_to_records(sample_rows)
            records = await self._normalize_records_by_type(records, table, schema)
            sample_df = TableData.from_records(records)
            return self._success_response(
                result=sample_df,
                message=f"Table '{table}' updated using '{other_table}'",
                involved_cols=[on] + common_cols,
                generated_cols=common_cols,
                mutates=True,
                result_metadata={
                    "updated_columns": common_cols,
                    "overwrite": overwrite,
                    "errors": errors
                }
            )
        except Exception as e:
            return self._error_response(str(e))

    # ------------------------------------------------------------------
    # Metadata / Info Methods
    # ------------------------------------------------------------------
    # ponytail: resample moved to DatetimeOps (ctx.dt.resample) — time-bucketed
    # aggregation belongs to the datetime domain, not inspection.
    async def dataframe_columns(self, table: str, schema: str, **kwargs) -> Dict[str, Any]:
        try:
            cols = visible_columns((await self._get_column_types(table, schema)).keys())
            return self._success_response(result=list(cols))
        except Exception as e:
            return self._error_response(str(e))

    async def dataframe_dtypes(self, table: str, schema: str, **kwargs) -> Dict[str, Any]:
        try:
            col_types = await self._get_column_types(table, schema)
            return self._success_response(
                result={k: v for k, v in col_types.items() if str(k) not in HIDDEN_COLUMNS}
            )
        except Exception as e:
            return self._error_response(str(e))

    async def dataframe_shape(self, table: str, schema: str, **kwargs) -> Dict[str, Any]:
        try:
            rows = await self._fetchval(
                f"SELECT COUNT(*) FROM {self._qualified_table(table, schema)}"
            )
            cols = len(visible_columns(await self._get_column_types(table, schema)))
            return self._success_response(result={"shape": (rows, cols)})
        except Exception as e:
            return self._error_response(str(e))

    async def dataframe_values(self, table: str, schema: str, **kwargs) -> Dict[str, Any]:
        try:
            cols = visible_columns((await self._get_column_types(table, schema)).keys())
            col_clause = ", ".join(self.db.quote_identifier(str(c)) for c in cols)
            rows = await self._fetch(
                f"SELECT {col_clause} FROM {self._qualified_table(table, schema)}"
            )
            values = [list(row.values()) for row in rows]
            return self._success_response(result={"values": values})
        except Exception as e:
            return self._error_response(str(e))

    # ------------------------------------------------------------------
    # Iterator Methods (async generators)
    # ------------------------------------------------------------------
    async def dataframe_items(self, table: str, schema: str, chunk_size: int = 1000, **kwargs):
        try:
            table = SQLIdentifierSanitizer.sanitize(table)
            qualified = self._qualified_table(table, schema)

            cols = await self._get_column_types(table, schema)

            async def item_generator():
                for col in cols:
                    col_safe = SQLIdentifierSanitizer.sanitize(col)

                    async def column_generator():
                        async for row in self.db.fetch_iter(
                            f'SELECT "{col_safe}" FROM {qualified}',
                            chunk_size=chunk_size
                        ):
                            yield self._row_value(row, col_safe, [col_safe])

                    yield col, column_generator()

            return self._success_response(
                message="Streaming column-wise generator (no full materialization)",
                result=item_generator(),
                result_metadata={
                    "column_count": len(cols),
                    "mode": "streaming"
                }
            )
        except Exception as e:
            return self._error_response(str(e))

    async def dataframe_iterrows(self, table: str, schema: str, chunk_size: int = 1000, **kwargs):
        try:
            table = SQLIdentifierSanitizer.sanitize(table)
            qualified = self._qualified_table(table, schema)

            columns = list((await self._get_column_types(table, schema)).keys())

            async def row_generator():
                idx = 0

                async for row in self.db.fetch_iter(
                    f"SELECT * FROM {qualified}",
                    chunk_size=chunk_size
                ):
                    row_dict = self._row_to_dict(row, columns)

                    yield idx, row_dict
                    idx += 1

            return self._success_response(
                message="Streaming iterrows generator",
                result=row_generator(),
                result_metadata={
                    "mode": "streaming",
                    "column_count": len(columns)
                }
            )
        except Exception as e:
            return self._error_response(str(e))

    async def dataframe_itertuples(self, table: str, schema: str, index: bool = True, name: Optional[str] = "ITER_TUPLES", chunk_size: int = 1000, **kwargs):
        try:
            table = SQLIdentifierSanitizer.sanitize(table)
            qualified = self._qualified_table(table, schema)

            columns = visible_columns(
                (await self._get_column_types(table, schema)).keys()
            )
            col_clause = (
                ", ".join(
                    self.db.quote_identifier(SQLIdentifierSanitizer.sanitize(c))
                    for c in columns
                )
                if columns else "*"
            )

            if name is not None:
                fields = ["Index"] + columns if index else columns
                RowTuple = namedtuple(name, fields)
            else:
                RowTuple = None

            async def tuple_generator():
                idx = 0

                async for row in self.db.fetch_iter(
                    f"SELECT {col_clause} FROM {qualified}",
                    chunk_size=chunk_size
                ):
                    values = self._row_to_list(row, columns)

                    if index:
                        values = [idx] + values

                    if RowTuple:
                        yield RowTuple(*values)
                    else:
                        yield tuple(values)

                    idx += 1

            return self._success_response(
                message="Streaming itertuples generator",
                result=tuple_generator(),
                result_metadata={
                    "mode": "streaming",
                    "column_count": len(columns),
                    "index": index,
                    "namedtuple": name is not None
                }
            )
        except Exception as e:
            return self._error_response(str(e))

    # ------------------------------------------------------------------
    # GroupBy Methods
    # ------------------------------------------------------------------
    def _build_groupby_context(self, table: str, schema: str, group_cols: List[str],
                               series_col: Optional[str] = None) -> Dict[str, Any]:
        return {
            "table": SQLIdentifierSanitizer.sanitize(table),
            "schema": schema,
            "group_cols": [SQLIdentifierSanitizer.sanitize(c) for c in group_cols],
            "series_col": SQLIdentifierSanitizer.sanitize(series_col) if series_col else None,
        }
