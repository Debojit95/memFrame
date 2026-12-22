from .base import DatetimeOps
from memframe.utils.helper import SQLIdentifierSanitizer


class DuckDBDatetimeOps(DatetimeOps):
    """DuckDB backend — inherits the DuckDB-flavoured defaults from base."""

    async def days_in_month(
        self, table: str, schema: str, column: str,
        backend=None, data_id=None, new_table=None,
    ):
        """DuckDB requires LAST_DAY(); multi-unit interval strings are unsupported."""
        try:
            working_table = table
            new_col = self._generate_cleaned_column_name(column, "days_in_month")
            await self._add_new_column_if_not_exists(
                working_table, schema, new_col, "INTEGER"
            )
            q = self._qualified_table(working_table, schema)
            c = SQLIdentifierSanitizer.sanitize(column)
            n = SQLIdentifierSanitizer.sanitize(new_col)
            await self._exec(
                f'UPDATE {q} SET "{n}" = EXTRACT(DAY FROM LAST_DAY("{c}"))'
            )
            sample = await self._fetch_sample(working_table, schema, [c, n])
            return self._success_response(
                "Computed days_in_month", [column], [new_col], sample,
                new_table=working_table,
            )
        except Exception as e:
            return self._error_response(str(e), [column])
