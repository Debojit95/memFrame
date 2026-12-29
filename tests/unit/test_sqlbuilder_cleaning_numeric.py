"""Numeric cleaning and fill operations compile to SQL projections."""

import pytest

from memframe.exceptions import OperationError
from tests.unit.sqlbuilder_helpers import FakeContextManager


def test_fillna_variants_sql():
    ctx = FakeContextManager()
    mean = ctx.fillna("x", method="mean")
    assert 'COALESCE("_src"."x", AVG("_src"."x") OVER ())' in mean
    assert '"cleaned_x_mean_filled"' in mean
    const = ctx.fillna("grp", value="missing", method="constant")
    assert 'COALESCE("_src"."grp", \'missing\')' in const
    assert '"cleaned_grp_constant_filled"' in const
    mapped = ctx.fillna("grp", method="map", mapping={"a": "A"})
    assert "CASE WHEN" in mapped and "cleaned_grp_mapped" in mapped
    now = ctx.fillna("created_at", method="now")
    assert "CURRENT_TIMESTAMP" in now
    assert '"cleaned_created_at_now_filled"' in now
    ffill = ctx.fillna("x", method="ffill")
    assert "LAST_VALUE(" in ffill
    assert '"cleaned_x_ffill_filled"' in ffill


def test_fillna_validation():
    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="Value must be provided"):
        ctx.fillna("x", method="constant")
    with pytest.raises(OperationError, match="Mapping must be provided"):
        ctx.fillna("x", method="map")
    with pytest.raises(OperationError, match="Unsupported fillna method"):
        ctx.fillna("x", method="nope")
    with pytest.raises(OperationError, match="not valid for categorical"):
        ctx.fillna("grp", method="mean")
    with pytest.raises(OperationError, match="not found"):
        ctx.fillna("missing", method="mean")


def test_interpolate_sql_and_validation():
    ctx = FakeContextManager()
    sql = ctx.interpolate("x")
    assert "ROW_NUMBER() OVER" in sql
    assert '"cleaned_x_interpolated"' in sql
    assert '"_prev_v"' in sql and '"_next_v"' in sql
    ordered = ctx.interpolate("x", order_by="id")
    assert 'ORDER BY "_src"."id"' in ordered
    with pytest.raises(OperationError, match="linear"):
        ctx.interpolate("x", method="quadratic")
    with pytest.raises(OperationError, match="not supported"):
        ctx.interpolate("x", limit=1)
    with pytest.raises(OperationError, match="numeric column"):
        ctx.interpolate("grp")


def test_clip_outliers_and_to_numeric_sql():
    ctx = FakeContextManager()
    clip = ctx.clip("x", lower=10, upper=40)
    assert '"_src"."x" >= 10' in clip
    assert '"_src"."x" <= 40' in clip
    assert '"cleaned_x_range_10_40"' in clip
    with pytest.raises(OperationError, match="bound"):
        ctx.clip("x")

    outlier = ctx.drop_outliers("x", z_thresh=2.0)
    assert "AVG(" in outlier and "STDDEV_POP(" in outlier
    assert '"cleaned_x_zscore_filtered_2_0"' in outlier

    numeric = ctx.to_numeric("grp")
    assert "TRY_CAST" in numeric
    assert "REGEXP_REPLACE" in numeric
    assert "_src" in numeric


def test_numeric_cleaning_metadata_only():
    ctx = FakeContextManager()
    ctx.fillna("x", method="mean")
    ctx.clip("x", lower=0)
    ctx.drop_outliers("x")
    ctx.to_numeric("x")
    assert all(call[0] == "get_column_types" for call in ctx._adapter.calls)
    assert len(ctx._adapter.calls) == 4
