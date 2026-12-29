"""Row-level cleaning operations compile to SQL."""

import pytest

from memframe.exceptions import OperationError
from tests.unit.sqlbuilder_helpers import FakeContextManager


def test_dropna_any_all_thresh_sql():
    ctx = FakeContextManager()
    any_sql = ctx.dropna()
    assert 'IS NOT NULL' in any_sql
    assert ' AND ' in any_sql
    assert 'WHERE ' in any_sql
    all_sql = ctx.dropna(how="all")
    assert ' OR ' in all_sql
    thresh = ctx.dropna(thresh=2)
    assert "CASE WHEN" in thresh and ">= 2" in thresh
    with pytest.raises(OperationError, match="axis=1"):
        ctx.dropna(axis=1)
    with pytest.raises(OperationError, match="thresh"):
        ctx.dropna(thresh=0)
    with pytest.raises(OperationError, match="Invalid 'how'"):
        ctx.dropna(how="weird")


def test_drop_rows_and_columns_sql():
    ctx = FakeContextManager()
    rows = ctx.drop(index=[0, 2])
    assert "ROW_NUMBER() OVER () - 1" in rows
    assert 'NOT IN (0, 2)' in rows
    cols = ctx.drop(axis=1, columns=["grp"])
    assert cols.startswith('SELECT "id", "x", "y", "created_at" FROM (')
    with pytest.raises(OperationError, match="Cannot drop all columns"):
        ctx.drop(axis=1, columns=["id", "grp", "x", "y", "created_at"])
    with pytest.raises(OperationError, match="index"):
        ctx.drop()


def test_isna_notna_sql():
    ctx = FakeContextManager()
    isna = ctx.isna()
    assert 'SELECT "_src"."id" IS NULL AS "id"' in isna
    notna = ctx.notna()
    assert 'SELECT "_src"."id" IS NOT NULL AS "id"' in notna
    assert "grp" in isna and "created_at" in notna


def test_drop_duplicates_and_duplicated_sql():
    ctx = FakeContextManager()
    first = ctx.drop_duplicates(subset=["grp"], keep="first")
    assert "ROW_NUMBER() OVER (PARTITION BY" in first
    assert '"_dup_rn" = 1' in first
    last = ctx.drop_duplicates(keep="last")
    assert "DESC" in last
    none = ctx.drop_duplicates(keep=False)
    assert "COUNT(*) OVER (PARTITION BY" in none

    dup = ctx.duplicated(subset=["grp"])
    assert 'AS "duplicated"' in dup
    assert "ROW_NUMBER() OVER (PARTITION BY" in dup
    none_mask = ctx.duplicated(keep=False)
    assert "COUNT(*) OVER (PARTITION BY" in none_mask
    with pytest.raises(OperationError, match="Invalid 'keep'"):
        ctx.drop_duplicates(keep="middle")
    with pytest.raises(OperationError, match="not found"):
        ctx.drop_duplicates(subset=["missing"])


def test_rows_cleaning_metadata_only():
    ctx = FakeContextManager()
    ctx.dropna()
    ctx.drop_duplicates()
    ctx.duplicated()
    ctx.isna()
    assert all(call[0] == "get_column_types" for call in ctx._adapter.calls)
    assert len(ctx._adapter.calls) == 4
