from __future__ import annotations

from typing import Any, Dict, List, Optional

from memframe.core.analytix.index.base import DataIndexOps


class PostgresIndexOps(DataIndexOps):
    """PostgreSQL native indexes via CREATE/DROP INDEX and pg_index."""

    backend = "postgres"
    index_name_limit = 63
    default_index_type = "btree"
    index_types = {
        "btree": {
            "supports": [
                "unique", "expression", "where", "include", "concurrently",
                "analyze",
            ],
            "default": True,
        },
        "hash": {"supports": ["expression", "where", "concurrently"]},
        "gin": {"supports": ["expression", "where", "concurrently"]},
        "gist": {"supports": ["expression", "where", "include", "concurrently"]},
        "spgist": {"supports": ["expression", "where", "include", "concurrently"]},
        "brin": {"supports": ["expression", "where", "concurrently"]},
    }
    features = {
        "secondary_index": True,
        "unique": True,
        "expression": True,
        "partial": True,
        "covering": True,
        "concurrently": True,
        "data_skipping": False,
        "projection": False,
        "physical_order_by": False,
        "zonemap_automatic": False,
    }
    notes = (
        "PostgreSQL secondary indexes; use BRIN for large append-only data "
        "and GIN for JSON/array/full-text predicates."
    )
    _METHODS = {"btree", "hash", "gin", "gist", "spgist", "brin"}
    _INCLUDE_METHODS = {"btree", "gist", "spgist"}

    async def _catalog(
        self, schema: str, table: Optional[str] = None, name: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        sql = """
            SELECT i.relname AS index_name,
                   t.relname AS table_name,
                   ix.indisunique AS is_unique,
                   ix.indisvalid AS is_valid,
                   am.amname AS method,
                   pg_get_indexdef(ix.indexrelid) AS definition,
                   pg_get_expr(ix.indexprs, ix.indrelid) AS expression,
                   con.contype AS constraint_type,
                   (SELECT array_agg(a.attname ORDER BY k.ord)
                      FROM unnest(ix.indkey) WITH ORDINALITY AS k(attnum, ord)
                      JOIN pg_attribute a
                        ON a.attrelid = ix.indrelid AND a.attnum = k.attnum
                     WHERE k.ord <= ix.indnkeyatts) AS key_columns,
                   (SELECT array_agg(a.attname ORDER BY k.ord)
                      FROM unnest(ix.indkey) WITH ORDINALITY AS k(attnum, ord)
                      JOIN pg_attribute a
                        ON a.attrelid = ix.indrelid AND a.attnum = k.attnum
                     WHERE k.ord > ix.indnkeyatts) AS include_columns
            FROM pg_index ix
            JOIN pg_class i ON i.oid = ix.indexrelid
            JOIN pg_class t ON t.oid = ix.indrelid
            JOIN pg_namespace n ON n.oid = t.relnamespace
            JOIN pg_am am ON am.oid = i.relam
            LEFT JOIN pg_constraint con ON con.conindid = ix.indexrelid
            WHERE n.nspname = $1
        """
        args: List[Any] = [schema]
        if table is not None:
            sql += " AND t.relname = $2"
            args.append(table)
        if name is not None:
            sql += f" AND i.relname = ${len(args) + 1}"
            args.append(name)
        sql += " ORDER BY i.relname"
        try:
            return await self.db.fetch(sql, *args)
        except Exception:
            return []

    @staticmethod
    def _row(row: Dict[str, Any], schema: str) -> Dict[str, Any]:
        constraint = row.get("constraint_type")
        return {
            "name": row["index_name"],
            "schema": schema,
            "table": row["table_name"],
            "backend": "postgres",
            "index_type": row["method"],
            "columns": row.get("key_columns") or None,
            "expression": row.get("expression"),
            "include": list(row.get("include_columns") or []),
            "unique": bool(row["is_unique"]),
            "valid": bool(row["is_valid"]),
            "method": row["method"],
            "definition": row["definition"],
            "source": "constraint" if constraint else "index",
            "constraint_type": constraint,
            "droppable": constraint is None,
        }

    async def create_index(
        self,
        table: str,
        schema: str,
        columns: Optional[List[str]] = None,
        name: Optional[str] = None,
        unique: bool = False,
        if_not_exists: bool = True,
        method: Optional[str] = None,
        expression: Optional[str] = None,
        where: Optional[str] = None,
        include: Optional[List[str]] = None,
        concurrently: bool = False,
        analyze: bool = False,
        **options: Any,
    ) -> Dict[str, Any]:
        unsupported = {
            "granularity": options.get("granularity") not in (None, 1),
            "materialize": options.get("materialize") not in (None, True),
        }
        for key, is_set in unsupported.items():
            if is_set:
                return self._error(f"PostgreSQL does not support '{key}' for indexes")

        expr = (expression or "").strip() or None
        cols = self._as_columns(columns)
        if expr and cols:
            return self._error("Pass either `columns` or `expression`, not both")
        available = await self._available_columns(table, schema)
        if expr is None:
            invalid = self._validate_columns(cols, available)
            if invalid:
                return invalid

        method_value, error = self._normalize_index_type(
            options.get("index_type"), method
        )
        if error:
            return error
        method_sql = (method_value or "").strip().lower()
        if method_sql not in self._METHODS:
            return self._unsupported_index_type(method_sql)
        if unique and method_sql and method_sql != "btree":
            return self._error(
                "UNIQUE indexes require the btree method; "
                f"'{method_sql}' cannot enforce uniqueness"
            )

        include_cols = self._as_columns(include) if include is not None else []
        if include_cols:
            missing = [c for c in include_cols if c not in available]
            if missing:
                return self._error(f"INCLUDE columns not found: {missing}", missing)
            if method_sql and method_sql not in self._INCLUDE_METHODS:
                return self._error(
                    f"INCLUDE is not supported by the '{method_sql}' method; "
                    f"choose from {', '.join(sorted(self._INCLUDE_METHODS))}"
                )

        index_name = self._resolve_name(name, table, cols, expr)
        existing = await self._catalog(schema, name=index_name)
        if existing:
            row = existing[0]
            if row["table_name"] == table and if_not_exists:
                return self._ok(
                    f"Index '{index_name}' already exists",
                    self._row(row, schema),
                )
            if row["table_name"] != table:
                return self._error(
                    f"Index '{index_name}' already exists on table "
                    f"'{row['table_name']}' in schema '{schema}'"
                )
            return self._error(
                f"Index '{index_name}' already exists on '{table}'"
            )

        unique_sql = "UNIQUE " if unique else ""
        conc_sql = "CONCURRENTLY " if concurrently else ""
        if_not = "IF NOT EXISTS " if if_not_exists else ""
        using_sql = f"USING {method_sql} " if method_sql else ""
        key_sql = ", ".join(self._q(c) for c in cols) if cols else str(expr)
        include_sql = (
            f" INCLUDE ({', '.join(self._q(c) for c in include_cols)})"
            if include_cols else ""
        )
        where_sql = f" WHERE {where}" if where else ""
        # PostgreSQL forbids a schema-qualified index name in CREATE INDEX;
        # the index is created in the table's schema.
        sql = (
            f"CREATE {unique_sql}INDEX {conc_sql}{if_not}"
            f"{self._q(index_name)} "
            f"ON {self._qualified(table, schema)} {using_sql}"
            f"({key_sql}){include_sql}{where_sql}"
        )
        try:
            await self.db.execute(sql)
        except Exception as exc:
            return self._error(f"create_index error: {exc}")

        analyzed = False
        analyze_error = None
        if analyze:
            try:
                await self.db.execute(
                    f"ANALYZE {self._qualified(table, schema)}"
                )
                analyzed = True
            except Exception as exc:
                analyze_error = str(exc)

        refreshed = await self._catalog(schema, name=index_name)
        if refreshed:
            payload = self._row(refreshed[0], schema)
        else:
            payload = {
                "name": index_name,
                "schema": schema,
                "table": table,
                "backend": "postgres",
                "index_type": method_sql or "btree",
                "columns": cols or None,
                "expression": expr,
                "include": include_cols,
                "unique": unique,
                "valid": True,
                "method": method_sql or "btree",
                "definition": sql,
                "source": "index",
                "droppable": True,
            }
        payload["analyzed"] = analyzed
        if analyze_error:
            payload["analyze_error"] = analyze_error
        return self._ok(
            f"Created index '{index_name}' on '{table}'", payload
        )

    async def drop_index(
        self,
        table: str,
        schema: str,
        name: str,
        if_exists: bool = True,
        concurrently: bool = False,
        **options: Any,
    ) -> Dict[str, Any]:
        index_name = self._fit_name(name)
        rows = await self._catalog(schema, name=index_name)
        if not rows:
            if if_exists:
                return self._ok(
                    f"Index '{index_name}' does not exist",
                    {"name": index_name, "dropped": False},
                )
            return self._error(f"Index '{index_name}' does not exist")
        row = rows[0]
        if row["table_name"] != table:
            return self._error(
                f"Index '{index_name}' belongs to table '{row['table_name']}', "
                f"not '{table}'"
            )
        if row.get("constraint_type"):
            return self._error(
                f"Index '{index_name}' backs a constraint and cannot be dropped "
                "with DROP INDEX; drop the constraint instead"
            )

        conc_sql = "CONCURRENTLY " if concurrently else ""
        sql = (
            f"DROP INDEX {conc_sql}IF EXISTS "
            f"{self._q(schema)}.{self._q(index_name)}"
        )
        try:
            await self.db.execute(sql)
        except Exception as exc:
            return self._error(f"drop_index error: {exc}")
        return self._ok(
            f"Dropped index '{index_name}'",
            {"name": index_name, "table": table, "schema": schema, "dropped": True},
        )

    async def list_indexes(self, table: str, schema: str) -> Dict[str, Any]:
        rows = await self._catalog(schema, table=table)
        return self._ok(
            f"Indexes on '{table}'",
            [self._row(row, schema) for row in rows],
        )

    @staticmethod
    def _error(message: str) -> Dict[str, Any]:
        from memframe.core.analytix._response import fail

        return fail(message)
