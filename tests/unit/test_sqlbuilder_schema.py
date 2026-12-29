"""Schema, assignment, and update projections compile to read-only SQL."""

import pytest

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from tests.unit.sqlbuilder_helpers import FakeContextManager


def test_schema_operations_registered():
    assert all(
        dispatch.is_registered(name)
        for name in ("rename", "astype", "insert", "update")
    )


def test_rename_sql_and_validation():
    ctx = FakeContextManager()
    renamed = ctx.rename({"x": "z"})
    assert '"_src"."x" AS "z"' in renamed
    assert renamed.startswith('SELECT "id", "grp", "z"')

    with pytest.raises(OperationError, match="mapping"):
        ctx.rename(["x"])
    with pytest.raises(OperationError, match="not found"):
        ctx.rename({"missing": "z"})
    with pytest.raises(OperationError, match="Duplicate"):
        ctx.rename({"x": "grp"})
    with pytest.raises(OperationError, match="reserved"):
        ctx.rename({"x": "_mf_idx"})


def test_astype_sql_dialects_and_validation():
    ctx = FakeContextManager()
    casted = ctx.astype(dtype_map={"x": "int", "grp": "text"})
    assert casted.startswith('SELECT CAST("_src"."x" AS INTEGER) AS "x"')
    assert 'CAST("_src"."grp" AS TEXT) AS "grp"' in casted

    paired = ctx.astype(columns=["id"], dtypes=["float64"])
    assert 'CAST("_src"."id" AS DOUBLE) AS "id"' in paired

    pg = FakeContextManager(dialect="postgres")
    pg_sql = pg.astype(columns=["x"], dtypes=["double"])
    assert 'AS "x"' in pg_sql and "DOUBLE PRECISION" in pg_sql

    ch = FakeContextManager(dialect="clickhouse")
    ch_num = ch.astype(columns=["grp"], dtypes=["int"])
    assert "toInt64OrNull(" in ch_num
    ch_text = ch.astype(columns=["id"], dtypes=["str"])
    assert "toString(" in ch_text
    ch_nonstring = ch.astype(columns=["x"], dtypes=["float64"])
    assert "Nullable(Float64)" in ch_nonstring

    with pytest.raises(OperationError, match="dtype_map"):
        ctx.astype()
    with pytest.raises(OperationError, match="length"):
        ctx.astype(columns=["x"], dtypes=["int", "str"])
    with pytest.raises(OperationError, match="Unsupported dtype"):
        ctx.astype(dtype_map={"x": "weird"})
    with pytest.raises(OperationError, match="not found"):
        ctx.astype(dtype_map={"missing": "int"})
    with pytest.raises(OperationError, match="cannot be empty"):
        ctx.astype(dtype_map={})


def test_insert_scalar_and_sequence_sql():
    ctx = FakeContextManager()
    scalar = ctx.insert("flag", 1)
    assert '1 AS "flag"' in scalar
    assert scalar.startswith('SELECT "id"')

    overwritten = ctx.insert("x", 9.5)
    assert '9.5 AS "x"' in overwritten
    assert overwritten.count('"x"') >= 2

    sequence = ctx.insert("weight", [0.5, 1.5])
    assert 'WHEN "_src"."_mf_idx" = 0 THEN 0.5' in sequence
    assert 'WHEN "_src"."_mf_idx" = 1 THEN 1.5' in sequence
    assert "ELSE NULL END" in sequence

    with pytest.raises(OperationError, match="unordered"):
        ctx.insert("x", {1, 2})
    with pytest.raises(OperationError, match="Unsupported value type"):
        ctx.insert("x", {"a": 1})
    with pytest.raises(OperationError, match="cannot be empty"):
        ctx.insert("x", [])
    with pytest.raises(OperationError, match="reserved"):
        ctx.insert("_mf_idx", 1)


def test_update_sql_and_validation():
    ctx = FakeContextManager()
    original_get_types = ctx._adapter.get_column_types
    right_types = {"id": "INTEGER", "x": "DOUBLE PRECISION", "z": "DOUBLE PRECISION"}

    async def get_types(table, schema):
        ctx._adapter.calls.append(("get_column_types", table, schema))
        if table == "updates":
            return dict(right_types)
        return await original_get_types(table, schema)

    ctx._adapter.get_column_types = get_types

    updated = ctx.update("id", "updates", other_schema="main")
    assert 'LEFT JOIN "main"."updates" AS "r"' in updated
    assert 'ON "l"."id" = "r"."id"' in updated
    assert (
        'CASE WHEN "r"."x" IS NOT NULL THEN "r"."x" ELSE "l"."x" END AS "x"'
    ) in updated
    assert '"l"."y" AS "y"' in updated and 'AS "z"' not in updated

    preserve = ctx.update(
        "id", "updates", other_schema="main", overwrite=False
    )
    assert 'WHEN "l"."x" IS NULL AND "r"."x" IS NOT NULL' in preserve

    with pytest.raises(OperationError, match="data scan"):
        ctx.update("id", "updates", other_schema="main", errors="raise")
    with pytest.raises(OperationError, match="errors"):
        ctx.update("id", "updates", other_schema="main", errors="bad")
    with pytest.raises(OperationError, match="not found"):
        ctx.update("missing", "updates", other_schema="main")
    assert all(
        call[0] == "get_column_types" for call in ctx._adapter.calls
    )


def test_schema_operations_metadata_only():
    ctx = FakeContextManager()
    ctx.rename({"x": "z"})
    ctx.astype(dtype_map={"x": "int"})
    ctx.insert("flag", 1)
    assert all(call[0] == "get_column_types" for call in ctx._adapter.calls)
    assert len(ctx._adapter.calls) == 3
