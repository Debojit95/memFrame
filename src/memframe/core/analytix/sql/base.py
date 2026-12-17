"""Raw SQL execution against the active backend."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence

from memframe.core.table import TableData
from memframe.core.analytix._response import fail, ok

READ_ONLY_KEYWORDS = {"SELECT", "WITH", "SHOW", "DESCRIBE", "EXPLAIN", "VALUES"}
VALID_SHAPES = {"auto", "df", "scalar", "list"}
TABLE_PLACEHOLDER = "{table}"
# Six characters: PostgreSQL's cache registry uses data_id CHAR(6).
SQL_CACHE_SCOPE = "__sql_"


# ---------------------------------------------------------------------------
# SQL text helpers
# ---------------------------------------------------------------------------
def _mask_sql(sql: str) -> str:
    """Blank out quoted strings, comments, and dollar-quoted strings.

    The returned string has the same length as ``sql`` so callers can search
    for tokens and map matches back to the original text.
    """
    out = list(sql)
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        if ch in ("'", '"', "`"):
            quote = ch
            j = i + 1
            while j < n:
                if sql[j] == quote:
                    if j + 1 < n and sql[j + 1] == quote:
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            for k in range(i, min(j, n)):
                if out[k] != "\n":
                    out[k] = " "
            i = j
        elif ch == "-" and i + 1 < n and sql[i + 1] == "-":
            j = sql.find("\n", i)
            j = n if j == -1 else j
            for k in range(i, j):
                out[k] = " "
            i = j
        elif ch == "/" and i + 1 < n and sql[i + 1] == "*":
            j = sql.find("*/", i + 2)
            j = n if j == -1 else j + 2
            for k in range(i, j):
                if out[k] != "\n":
                    out[k] = " "
            i = j
        elif ch == "$":
            match = re.match(r"\$[A-Za-z_][A-Za-z0-9_]*\$|\$\$", sql[i:])
            if match:
                tag = match.group(0)
                end = sql.find(tag, i + len(tag))
                end = n if end == -1 else end + len(tag)
                for k in range(i, end):
                    if out[k] != "\n":
                        out[k] = " "
                i = end
            else:
                i += 1
        else:
            i += 1
    return "".join(out)


def replace_table_placeholder(sql: str, table_expr: str) -> str:
    """Replace ``{table}`` outside strings/comments with ``table_expr``."""
    if TABLE_PLACEHOLDER not in sql:
        return sql
    masked = _mask_sql(sql)
    parts: List[str] = []
    last = 0
    for match in re.finditer(re.escape(TABLE_PLACEHOLDER), masked):
        parts.append(sql[last:match.start()])
        parts.append(table_expr)
        last = match.end()
    parts.append(sql[last:])
    return "".join(parts)


def first_keyword(sql: str) -> str:
    masked = _mask_sql(sql)
    match = re.match(r"\s*([A-Za-z_]+)", masked)
    return match.group(1).upper() if match else ""


def assert_single_statement(sql: str) -> Optional[str]:
    stripped = sql.strip()
    while stripped.endswith(";"):
        stripped = stripped[:-1].rstrip()
    if ";" in _mask_sql(stripped):
        return "Only one SQL statement is allowed"
    return None


# ---------------------------------------------------------------------------
# Result shaping
# ---------------------------------------------------------------------------
def _python_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, float) and math.isnan(value):
        return None
    try:
        if value != value:
            return None
    except (TypeError, ValueError):
        pass
    return value


def shape_result(df: Optional[TableData], shape: str) -> Any:
    if df is None:
        return None
    df = TableData.from_arrow(df.arrow)
    if shape == "df":
        return df
    if df.empty:
        if shape == "scalar":
            raise ValueError("Expected exactly one row and one column")
        if shape == "list":
            return []
        return df
    if shape == "scalar":
        if df.shape != (1, 1):
            raise ValueError("Expected exactly one row and one column")
        return _python_value(df.rows[0][0])
    if shape == "list":
        if df.shape[1] != 1:
            raise ValueError("Expected exactly one column")
        return [_python_value(v) for v in df.column(0)]
    if df.shape == (1, 1):
        return _python_value(df.rows[0][0])
    if df.shape[1] == 1:
        return [_python_value(v) for v in df.column(0)]
    return df


# ---------------------------------------------------------------------------
# Backend execution
# ---------------------------------------------------------------------------
class DataSqlOps:
    """Execute one SQL statement and shape its result."""

    def __init__(self, db):
        self.db = db

    async def run(
        self,
        sql: str,
        params: Optional[Sequence[Any]] = None,
        shape: str = "auto",
        allow_write: bool = False,
    ) -> Dict[str, Any]:
        sql = sql.strip()
        if not sql:
            return fail("SQL query is empty")
        if shape not in VALID_SHAPES:
            return fail(
                f"Unsupported shape {shape!r}; choose from "
                f"{', '.join(sorted(VALID_SHAPES))}"
            )
        error = assert_single_statement(sql)
        if error:
            return fail(error)
        if not allow_write:
            keyword = first_keyword(sql)
            if keyword not in READ_ONLY_KEYWORDS:
                return fail(
                    "Only read-only SQL is allowed by default; "
                    f"pass allow_write=True for {keyword or 'this statement'}"
                )
        if params is None:
            params = ()
        elif isinstance(params, dict) or not isinstance(
            params, (list, tuple)
        ):
            return fail("params must be a list or tuple")

        if allow_write:
            await self.db.execute(sql, *params)
            return ok("SQL executed", result=None, mutates=True)

        table = await self.db.fetch_table(sql, *params)
        try:
            shaped = shape_result(table, shape)
        except ValueError as exc:
            return fail(str(exc))
        return ok(
            "SQL executed",
            result=shaped,
            columns=list(table.columns) if table is not None else [],
        )


def make_sql_ops(db) -> DataSqlOps:
    return DataSqlOps(db)
