"""Datetime cleaning operations compile to SQL projections."""

import pytest

from memframe.exceptions import OperationError
from tests.unit.sqlbuilder_helpers import FakeContextManager


def test_fix_dates_and_clip_dates_sql():
    ctx = FakeContextManager()
    fixed = ctx.fix_dates("created_at")
    assert "'0000-00-00'" in fixed
    assert '"cleaned_created_at_fixed"' in fixed

    clipped = ctx.clip_dates("created_at", min_dt="2024-01-01", max_dt="2024-12-31")
    assert 'TIMESTAMP \'2024-01-01 00:00:00\'' in clipped
    assert 'TIMESTAMP \'2024-12-31 00:00:00\'' in clipped
    assert '"cleaned_created_at_range_filtered"' in clipped

    defaulted = ctx.clip_dates("created_at")
    assert "1900-01-01" in defaulted and "2100-01-01" in defaulted


def test_datetime_cleaning_validation():
    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="not found"):
        ctx.fix_dates("missing")
    with pytest.raises(OperationError, match="invalid datetime"):
        ctx.clip_dates("created_at", min_dt="not-a-date")
    with pytest.raises(OperationError, match="reserved"):
        ctx.fix_dates("_mf_idx")


def test_datetime_cleaning_metadata_only():
    ctx = FakeContextManager()
    ctx.fix_dates("created_at")
    ctx.clip_dates("created_at", min_dt="2024-01-01")
    assert all(call[0] == "get_column_types" for call in ctx._adapter.calls)
    assert len(ctx._adapter.calls) == 2
