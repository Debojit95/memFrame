"""Merge, join, and concat compile to standalone SELECT queries."""

import pytest

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from tests.unit.sqlbuilder_helpers import FakeContextManager


def _pair(right_types=None, dialect="duckdb", left_types=None):
    left = FakeContextManager(dialect=dialect)
    right = FakeContextManager(dialect=dialect, table="customers")
    base_types = dict(left_types or left._adapter.column_types)
    left._adapter.column_types = base_types
    right_types = dict(
        right_types
        or {
            "_mf_idx": "BIGINT",
            "id": "INTEGER",
            "grp": "VARCHAR",
            "z": "DOUBLE PRECISION",
        }
    )

    async def get_types(table, schema):
        left._adapter.calls.append(("get_column_types", table, schema))
        return dict(right_types if table == "customers" else base_types)

    left._adapter.get_column_types = get_types
    return left, right


def test_merging_operations_registered():
    assert all(
        dispatch.is_registered(name)
        for name in ("merge", "join", "concat")
    )


def test_merge_join_sql_and_suffixes():
    left, right = _pair()

    merged = left.merge(right, how="left", on="id")
    assert 'FROM (SELECT' in merged
    assert 'LEFT JOIN "main"."customers" AS "r"' in merged
    assert 'ON "l"."id" = "r"."id"' in merged
    assert 'AS "id_x"' in merged and 'AS "id_y"' in merged
    assert 'AS "grp_x"' in merged and 'AS "grp_y"' in merged
    assert 'AS "z"' in merged

    custom = left.merge(right, on="id", suffixes=("_l", "_r"))
    assert 'AS "id_l"' in custom and 'AS "id_r"' in custom

    joined = left.join(right, on="id")
    assert 'LEFT JOIN "main"."customers" AS "r"' in joined
    assert 'AS "id"' in joined and 'AS "id_right"' in joined
    assert 'AS "grp"' in joined and 'AS "grp_right"' in joined

    custom_join = left.join(right, on="id", lsuffix="_l", rsuffix="_r")
    assert 'AS "id_l"' in custom_join and 'AS "id_r"' in custom_join
    assert 'AS "z"' in custom_join


def test_merge_keys_anti_and_cross_sql():
    left, right = _pair()
    split = left.merge(right, left_on="id", right_on="z")
    assert 'ON "l"."id" = "r"."z"' in split

    left_anti = left.merge(right, how="left_anti", on="id")
    assert 'WHERE "r"."id" IS NULL' in left_anti
    right_anti = left.merge(right, how="right_anti", on="id")
    assert 'WHERE "l"."id" IS NULL' in right_anti

    cross = left.merge(right, how="cross", on="id")
    assert "CROSS JOIN" in cross and " ON " not in cross

    common = left.join(right)
    assert 'ON "l"."id" = "r"."id"' in common

    with pytest.raises(OperationError, match="Unsupported join type"):
        left.merge(right, how="weird", on="id")
    with pytest.raises(OperationError, match="Must provide"):
        left.merge(right)
    with pytest.raises(OperationError, match="match length"):
        left.merge(right, left_on=["id"], right_on=["id", "grp"])
    disjoint, disjoint_right = _pair(right_types={"unrelated": "INTEGER"})
    with pytest.raises(OperationError, match="No common"):
        disjoint.join(disjoint_right)
    with pytest.raises(OperationError, match="chunk_size"):
        left.merge(right, on="id", chunk_size=2)
    with pytest.raises(OperationError, match="context"):
        left.merge("other", on="id")


def test_merge_clickhouse_autocast_and_metadata_only():
    left, right = _pair(
        right_types={"k": "Date", "v": "INTEGER"},
        left_types={"_mf_idx": "UInt64", "k": "DateTime"},
        dialect="clickhouse",
    )
    merged = left.merge(right, on="k")
    assert 'CAST(`l`.`k` AS Date) = `r`.`k`' in merged
    assert "INNER JOIN `main`.`customers`" in merged
    assert all(call[0] == "get_column_types" for call in left._adapter.calls)


def test_concat_axis0_and_axis1_sql():
    left, right = _pair()

    outer = left.concat([right], axis=0, join="outer")
    assert "UNION ALL" in outer
    assert 'NULL AS "z"' in outer
    assert 'NULL AS "x"' in outer
    assert "ORDER BY" not in outer

    inner = left.concat([right], axis=0, join="inner")
    assert inner.startswith('SELECT "grp", "id" FROM')
    assert 'SELECT "grp", "id" FROM "main"."customers"' in inner

    indexed = left.concat([right], axis=0, ignore_index=True)
    assert 'ROW_NUMBER() OVER () AS "__index__"' in indexed

    cols = left.concat([right], axis=1, join="outer")
    assert "FULL OUTER JOIN" in cols
    assert '__memframe_concat_rn' in cols
    assert 'AS "id"' in cols and 'AS "id_1"' in cols
    assert 'AS "grp"' in cols and 'AS "grp_1"' in cols

    inner_cols = left.concat([right], axis=1, join="inner")
    assert "FULL OUTER JOIN" not in inner_cols
    assert "INNER JOIN" in inner_cols

    with pytest.raises(OperationError, match="at least 2"):
        left.concat([])
    with pytest.raises(OperationError, match="axis"):
        left.concat([right], axis=2)
    with pytest.raises(OperationError, match="join"):
        left.concat([right], join="left")
    with pytest.raises(OperationError, match="chunk_size"):
        left.concat([right], chunk_size=2)
    disjoint, disjoint_right = _pair(right_types={"only_right": "INTEGER"})
    with pytest.raises(OperationError, match="No columns available"):
        disjoint.concat([disjoint_right], axis=0, join="inner")
