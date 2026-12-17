import traceback
from datetime import date, datetime
from typing import Any, Dict, Optional

from memframe.core.analytix.cleaning.base import DataCleaningOps
from memframe.utils.helper import SQLIdentifierSanitizer
from memframe.core.analytix._response import fail, ok


class PostgresCleaningOps(DataCleaningOps):
    """PostgreSQL backend.

    Inherits the shared cleaning operations from base, overriding the
    dialect hooks (ctid row id, MAX/MIN window fills, ::TEXT casts, ~ regex)
    plus the two datetime fillna methods whose FFILL/BFILL strategy rebuilds
    the table ordered by ctid (DuckDB uses UPDATE ... FROM with rowid).
    """

    def _numeric_target_for(self, pg_type: str) -> str:
        return {
            "SMALLINT": "SMALLINT",
            "INTEGER": "INTEGER",
            "BIGINT": "BIGINT",
            "FLOAT": "DOUBLE PRECISION",
        }.get(pg_type, "NUMERIC")

    def _rowid_expr(self) -> str:
        return "ctid"

    def _double_cast(self, expr: str) -> str:
        return f"CAST({expr} AS DOUBLE PRECISION)"

    def _ffill_fn(self, col: str) -> str:
        # PG has no IGNORE NULLS window functions; MAX/MIN approximate
        return f'MAX("{col}")'

    def _bfill_fn(self, col: str) -> str:
        return f'MIN("{col}")'

    def _text_expr(self, col: str) -> str:
        return f'"{col}"::TEXT'

    def _regex_match(self, expr: str, pattern: str) -> str:
        return f"{expr} ~ '{pattern}'"

    # ------------------------------------------------------------------
    # Datetime (PG rebuilds the table for FFILL/BFILL — see class docstring)
    # ------------------------------------------------------------------
    async def datetime_fillna(
        self,
        table: str,
        schema: str,
        column: str,
        mode: str = "mean",
        value: Optional[Any] = None,
        backend=None,
        data_id: Optional[str] = None,
        new_table: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            original = table
            table = await self._prepare_column_operation_table(
                table, schema, [column], backend=backend, data_id=data_id, new_table=new_table,
            )
            mode = mode.upper()

            valid_modes = {"CONSTANT", "MIN", "MAX", "MEAN", "MEDIAN", "MODE", "NOW", "FFILL", "BFILL"}
            if mode not in valid_modes:
                return fail(f"Unsupported mode: {mode}")

            suffix_map = {
                "CONSTANT": "constant_filled",
                "MIN": "min_filled",
                "MAX": "max_filled",
                "MEAN": "mean_filled",
                "MEDIAN": "median_filled",
                "MODE": "mode_filled",
                "NOW": "now_filled",
                "BFILL": "bfill_filled",
                "FFILL": "ffill_filled"
            }

            new_col = self._generate_cleaned_column_name(column, suffix_map[mode])
            await self._add_new_column(table, schema, new_col, "TIMESTAMP")

            qualified = self._qualified_table(table, schema)
            safe_col = SQLIdentifierSanitizer.sanitize(column)
            safe_new = SQLIdentifierSanitizer.sanitize(new_col)

            fill_value = None

            if mode == "CONSTANT" and value is None:
                return fail("Value must be provided for CONSTANT mode")

            async def _apply(tq):
                if mode == "CONSTANT":
                    if hasattr(value, "to_pydatetime"):
                        constant = value.to_pydatetime()
                    elif isinstance(value, datetime):
                        constant = value
                    elif isinstance(value, date):
                        constant = datetime(value.year, value.month, value.day)
                    elif isinstance(value, str):
                        try:
                            text = value.strip()
                            if text.endswith("Z"):
                                text = text[:-1] + "+00:00"
                            constant = datetime.fromisoformat(text)
                        except ValueError:
                            constant = value
                    else:
                        constant = value
                    await self._exec(
                        f'UPDATE {tq} SET "{safe_new}" = COALESCE("{safe_col}", $1::TIMESTAMP)',
                        constant,
                    )
                    return value

                elif mode == "NOW":
                    await self._exec(
                        f'UPDATE {tq} SET "{safe_new}" = COALESCE("{safe_col}", CURRENT_TIMESTAMP)'
                    )
                    return "CURRENT_TIMESTAMP"

                elif mode in ["FFILL", "BFILL"]:
                    if mode == "FFILL":
                        window_expr = f'''
                            MAX("{safe_col}") OVER (
                                ORDER BY __idx
                                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                            )
                        '''
                    else:
                        window_expr = f'''
                            MIN("{safe_col}") OVER (
                                ORDER BY __idx
                                ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING
                            )
                        '''

                    temp_table = f"{table}__fill_temp"
                    qualified_temp = self._qualified_table(temp_table, schema)
                    cols = ", ".join(f'"{c}"' for c in [safe_col])
                    bare_name = f"{tq}".split(".", 1)[-1]
                    await self._exec(f"DROP TABLE IF EXISTS {qualified_temp}")
                    await self._exec(f"""
                        CREATE TABLE {qualified_temp} AS
                        SELECT {cols}, COALESCE("{safe_col}", filled_val) AS "{safe_new}"
                        FROM (
                            WITH base AS (
                                SELECT *,
                                    ROW_NUMBER() OVER (ORDER BY ctid) AS __idx
                                FROM {tq}
                            ),
                            filled AS (
                                SELECT *, {window_expr} AS filled_val
                                FROM base
                            )
                            SELECT * FROM filled
                        ) sub
                        ORDER BY __idx
                    """)
                    await self._exec(f"DROP TABLE {tq}")
                    await self._exec(f"ALTER TABLE {qualified_temp} RENAME TO {bare_name}")

                    return mode

                else:
                    stat_map = {
                        "MIN": f'MIN("{safe_col}")',
                        "MAX": f'MAX("{safe_col}")',
                        "MEAN": f'TO_TIMESTAMP(AVG(EXTRACT(EPOCH FROM "{safe_col}")))',
                        "MEDIAN": f'''
                            TO_TIMESTAMP(
                                PERCENTILE_CONT(0.5)
                                WITHIN GROUP (ORDER BY EXTRACT(EPOCH FROM "{safe_col}"))
                            )
                        ''',
                        "MODE": f"""
                            (
                                SELECT "{safe_col}"
                                FROM {tq}
                                WHERE "{safe_col}" IS NOT NULL
                                GROUP BY "{safe_col}"
                                ORDER BY COUNT(*) DESC
                                LIMIT 1
                            )
                        """,
                    }

                    stat_expr = stat_map[mode]

                    await self._exec(f"""
                        WITH stat_val AS (
                            SELECT {stat_expr} AS val
                            FROM {tq}
                            WHERE "{safe_col}" IS NOT NULL
                        )
                        UPDATE {tq}
                        SET "{safe_new}" = COALESCE("{safe_col}", (SELECT val FROM stat_val))
                    """)

                    return await self._fetchval(f"""
                        SELECT {stat_expr}
                        FROM {tq}
                        WHERE "{safe_col}" IS NOT NULL
                    """)

            fill_value = await _apply(qualified)

            # Mirror the new column onto the original table (in-place mutation)
            await self._add_new_column_if_not_exists(original, schema, new_col, "TIMESTAMP")
            await _apply(self._qualified_table(original, schema))

            null_count = await self._fetchval(
                f'SELECT COUNT(*) FROM {qualified} WHERE "{safe_col}" IS NULL'
            ) or 0

            await self._exec(f"DROP TABLE IF EXISTS {qualified}")
            sample = await self._fetch_data(original, schema, columns=[safe_col, safe_new])
            msg = f"Filled {null_count} null values in '{column}' using {mode} ({fill_value})"

            return ok(
                msg, [column], [new_col], sample, fill_mode=mode, fill_value=fill_value, new_table=original,
            )

        except Exception as e:
            return fail(
                f"datetime_fillna error: {str(e)}\n{traceback.format_exc()}", [column], [],
            )

