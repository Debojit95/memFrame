"""Selection operations compile to standalone, ordered SELECT queries."""

import datetime

import pytest

from memframe.exceptions import OperationError
from tests.unit.sqlbuilder_helpers import FakeContextManager


def test_head_compiles_ordered_limit_with_projection():
    ctx = FakeContextManager()
    sql = ctx.head(2, columns=["ID", "x"])
    assert sql == (
        'SELECT "id", "x" FROM (SELECT "_mf_idx", "id", "grp", "x", "y", '
        '"created_at" FROM "main"."sales") AS "_src" '
        'ORDER BY "_src"."_mf_idx" ASC LIMIT 2'
    )


def test_head_default_and_validation():
    ctx = FakeContextManager()
    sql = ctx.head()
    assert sql.endswith('ORDER BY "_src"."_mf_idx" ASC LIMIT 10')
    with pytest.raises(OperationError, match="non-negative"):
        ctx.head(-1)
    with pytest.raises(OperationError, match="not found"):
        ctx.head(2, columns=["missing"])


def test_tail_uses_window_row_number_and_total():
    ctx = FakeContextManager()
    sql = ctx.tail(2, columns=["id", "x"])
    assert sql.startswith('SELECT "_tail"."id", "_tail"."x" FROM (')
    assert 'ROW_NUMBER() OVER (ORDER BY "_mf_idx" ASC)' in sql
    assert 'COUNT(*) OVER () AS "_mf_total"' in sql
    assert 'WHERE "_tail"."_mf_rn" > ("_tail"."_mf_total" - 2)' in sql
    assert sql.endswith('ORDER BY "_tail"."_mf_rn" ASC')
    with pytest.raises(OperationError, match="non-negative"):
        ctx.tail(True)


def test_sample_random_and_deterministic_variants():
    ctx = FakeContextManager()
    assert ctx.sample(3).endswith('ORDER BY RANDOM() LIMIT 3')
    seeded = ctx.sample(3, random_state=7)
    assert 'md5(CAST("_src"."_mf_idx" AS VARCHAR) || \':7\')' in seeded
    assert seeded.endswith("LIMIT 3")

    ch = FakeContextManager(dialect="clickhouse")
    assert ch.sample(2).endswith("ORDER BY rand() LIMIT 2")
    ch_seeded = ch.sample(2, random_state=7)
    assert "cityHash64(concat(toString(`_src`.`_mf_idx`), ':7'))" in ch_seeded

    with pytest.raises(OperationError, match="random_state"):
        ctx.sample(2, random_state="seed")


def test_select_dtypes_include_exclude_and_errors():
    ctx = FakeContextManager()
    assert ctx.select_dtypes(include="numeric") == (
        'SELECT "id", "x", "y" FROM (SELECT "_mf_idx", "id", "grp", "x", '
        '"y", "created_at" FROM "main"."sales") AS "_src" '
        'ORDER BY "_src"."_mf_idx" ASC'
    )
    assert "created_at" in ctx.select_dtypes(include="timestamp")
    assert ctx.select_dtypes(exclude="categorical").startswith(
        'SELECT "created_at", "id", "x", "y"'
    )
    with pytest.raises(OperationError, match="include"):
        ctx.select_dtypes()
    with pytest.raises(OperationError, match="No columns"):
        ctx.select_dtypes(include="boolean")
    with pytest.raises(OperationError, match="chunk_size"):
        ctx.select_dtypes(include="numeric", chunk_size=5)


def test_get_selects_present_and_defaults_missing_columns():
    ctx = FakeContextManager()
    sql = ctx.get(["id", "missing"], default=-1)
    assert sql == (
        'SELECT "_src"."id" AS "id", -1 AS "missing" FROM '
        '(SELECT "_mf_idx", "id", "grp", "x", "y", "created_at" '
        'FROM "main"."sales") AS "_src" '
        'ORDER BY "_src"."_mf_idx" ASC'
    )
    only = ctx.get("only")
    assert only.startswith('SELECT NULL AS "only" FROM (')
    assert only.endswith('ORDER BY "_src"."_mf_idx" ASC')
    with pytest.raises(OperationError, match="reserved"):
        ctx.get("_mf_idx")
    with pytest.raises(OperationError, match="at least one"):
        ctx.get([])


def test_at_uses_default_or_explicit_index_column():
    ctx = FakeContextManager()
    sql = ctx.at(2, "x")
    assert sql == (
        'SELECT "x" FROM (SELECT "_mf_idx", "id", "grp", "x", "y", '
        '"created_at" FROM "main"."sales") AS "_src" '
        'WHERE "_src"."id" = 2 LIMIT 1'
    )
    custom = ctx.at("o'brien", "x", index_column="grp")
    assert "WHERE \"_src\".\"grp\" = 'o''brien' LIMIT 1" in custom
    with pytest.raises(OperationError, match="not found"):
        ctx.at(1, "missing")
    with pytest.raises(OperationError, match="not found"):
        ctx.at(1, "x", index_column="missing")


def test_iat_orders_by_requested_columns_and_position():
    ctx = FakeContextManager()
    sql = ctx.iat(1, "x", ["id", "grp"])
    assert sql.startswith('SELECT "_mf_value" AS "x" FROM (')
    assert 'ROW_NUMBER() OVER (ORDER BY "_iat_src"."id", "_iat_src"."grp")' in sql
    assert 'WHERE "_iat"."_mf_rn" = 2' in sql
    with pytest.raises(OperationError, match="non-negative"):
        ctx.iat(-1, "x", "id")
    with pytest.raises(OperationError, match="not found"):
        ctx.iat(0, "missing", "id")


def test_asof_compiles_union_with_exact_null_fallback():
    ctx = FakeContextManager()
    sql = ctx.asof(["2024-01-01", "2020-01-01"], on="created_at", subset=["x"])
    assert sql.startswith('SELECT "_asof"."id", "_asof"."grp"')
    assert "UNION ALL" in sql
    assert 'CAST(NULL AS INTEGER) AS "id"' in sql
    assert 'CAST(NULL AS TIMESTAMP) AS "created_at"' in sql
    assert "TIMESTAMP '2024-01-01 00:00:00'" in sql
    assert 'ORDER BY "_asof"."_mf_ord" ASC' in sql
    assert '"x" IS NOT NULL' in sql
    assert "ORDER BY \"_src\".\"created_at\" DESC LIMIT 1" in sql
    with pytest.raises(OperationError, match="chunk_size"):
        ctx.asof("2024-01-01", "created_at", chunk_size=2)
    with pytest.raises(OperationError, match="cannot be empty"):
        ctx.asof([], "created_at")
    with pytest.raises(OperationError, match="not found"):
        ctx.asof("2024-01-01", "missing")
    with pytest.raises(OperationError, match="not found"):
        ctx.asof("2024-01-01", "created_at", subset=["missing"])


def test_asof_clickhouse_nullable_casts_and_postgres_plain_casts():
    ch = FakeContextManager(dialect="clickhouse")
    ch_sql = ch.asof("2024-01-01", "created_at", subset=["x"])
    assert "CAST(NULL AS Nullable(INTEGER)) AS `id`" in ch_sql
    pg = FakeContextManager(dialect="postgres")
    pg_sql = pg.asof(datetime.date(2024, 1, 1), "created_at")
    assert "TIMESTAMP '2024-01-01 00:00:00'" in pg_sql
    assert 'CAST(NULL AS INTEGER) AS "id"' in pg_sql


def test_iloc_scalar_negative_and_slice():
    ctx = FakeContextManager()
    scalar = ctx.iloc(row_indexer=1, col_indexer=[0, 2])
    assert 'ROW_NUMBER() OVER (ORDER BY "_mf_base"."_mf_idx" ASC) - 1' in scalar
    assert 'WHERE "_mf_pos" = 1' in scalar
    assert 'ORDER BY "_mf_pos_src"."_mf_pos" ASC' in scalar

    negative = ctx.iloc(row_indexer=-1, col_indexer=0)
    assert 'WHERE "_mf_pos" = "_mf_total" + (-1)' in negative

    sliced = ctx.iloc(row_indexer=slice(1, 4), col_indexer=[0, 2])
    assert 'WHERE "_mf_pos" >= 1 AND "_mf_pos" < 4' in sliced
    assert 'ORDER BY "_mf_pos_src"."_mf_pos" ASC' in sliced

    reverse = ctx.iloc(row_indexer=slice(None, None, -1), col_indexer=0)
    assert 'WHERE "_mf_pos" <= ("_mf_total" - 1)' in reverse
    assert 'ORDER BY "_mf_pos_src"."_mf_pos" DESC' in reverse

    with pytest.raises(OperationError, match="step"):
        ctx.iloc(row_indexer=slice(None, None, 0))


def test_iloc_boolean_mask_list_order_where_and_labels():
    ctx = FakeContextManager()
    mask = ctx.iloc(row_indexer=[True, False, True])
    assert 'WHERE "_mf_total" = 3 AND "_mf_pos" IN (0, 2)' in mask

    listed = ctx.iloc(row_indexer=[2, 0], col_indexer=[2, 0])
    assert listed.startswith('SELECT "_iloc"."x", "_iloc"."id" FROM (')
    assert "UNION ALL" in listed
    assert 'WHERE "_mf_pos" = 2' in listed
    assert 'WHERE "_mf_pos" = 0' in listed
    assert 'ORDER BY "_iloc"."_mf_ord" ASC' in listed

    where = ctx.iloc(row_indexer="id = 1")
    assert 'WHERE id = 1' in where
    with pytest.raises(OperationError, match="cannot contain"):
        ctx.iloc(row_indexer="id = 1; DROP TABLE x")

    labels = ctx.iloc(row_indexer=["1", "3"], index_column="id", col_indexer=0)
    assert 'WHERE "_src"."id" IN (\'1\', \'3\')' in labels


def test_iloc_columns_named_tuple_and_validation():
    ctx = FakeContextManager()
    named = ctx.iloc(row_indexer=slice(0, 2), columns=["id", "x"])
    assert named.startswith('SELECT "_mf_pos_src"."id", "_mf_pos_src"."x" FROM (')
    with pytest.raises(OperationError, match="either"):
        ctx.iloc(row_indexer=(0, 1), columns=["id", "x"])
    with pytest.raises(OperationError, match="two items"):
        ctx.iloc(row_indexer=(0,))
    with pytest.raises(OperationError, match="bounds"):
        ctx.iloc(row_indexer=0, col_indexer=99)
    with pytest.raises(OperationError, match="integers"):
        ctx.iloc(row_indexer=[1.5], col_indexer=0)
    with pytest.raises(OperationError, match="non-empty"):
        ctx.iloc(columns=[""])
    with pytest.raises(OperationError, match="column count"):
        ctx.iloc(col_indexer=[True, False])


def test_selection_only_uses_metadata():
    ctx = FakeContextManager()
    ctx.head(1)
    ctx.tail(1)
    ctx.select_dtypes(include="numeric")
    ctx.at(1, "x")
    ctx.asof("2024-01-01", "created_at")
    ctx.iloc(row_indexer=0)
    assert all(call[0] == "get_column_types" for call in ctx._adapter.calls)
    assert len(ctx._adapter.calls) == 6
