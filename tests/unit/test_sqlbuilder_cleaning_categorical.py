"""Categorical cleaning operations compile to SQL projections."""

import pytest

from memframe.exceptions import OperationError
from tests.unit.sqlbuilder_helpers import FakeContextManager


def test_map_values_filter_valid_and_compress_sql():
    ctx = FakeContextManager()
    mapped = ctx.map_values("grp", {"a": "A", "b": "B"})
    assert 'WHEN "_src"."grp" = \'a\' THEN \'A\'' in mapped
    assert '"cleaned_grp_mapped_a_b"' in mapped

    filtered = ctx.filter_valid("grp", ["a", "b"])
    assert 'CASE WHEN "_src"."grp" IN (\'a\', \'b\') THEN "_src"."grp" ELSE NULL END' in filtered
    assert '"cleaned_grp_valid_values_a_b"' in filtered

    rare = ctx.compress_rare("grp", min_count=2, other_label="other")
    assert 'COUNT(*) OVER (PARTITION BY "_src"."grp") < 2' in rare
    assert '"cleaned_grp_compressed_2_other"' in rare


def test_replace_forms_sql():
    ctx = FakeContextManager()
    scalar = ctx.replace(column="grp", to_replace="a", value="A")
    assert 'WHEN "_src"."grp" = \'a\' THEN \'A\'' in scalar
    assert '"cleaned_grp_replaced"' in scalar

    mapping = ctx.replace(column="grp", to_replace={"a": "A", "b": "B"})
    assert 'WHEN "_src"."grp" = \'a\' THEN \'A\'' in mapping
    assert 'WHEN "_src"."grp" = \'b\' THEN \'B\'' in mapping

    all_cols = ctx.replace(to_replace="a", value="A")
    assert '"cleaned_grp_replaced"' in all_cols
    assert '"cleaned_id_replaced"' in all_cols

    regex = ctx.replace(column="grp", to_replace="^a$", value="A", regex=True)
    assert "REGEXP_REPLACE(" in regex


def test_categorical_validation():
    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="No mapping"):
        ctx.map_values("grp", {})
    with pytest.raises(OperationError, match="No valid_values"):
        ctx.filter_valid("grp", [])
    with pytest.raises(OperationError, match="min_count"):
        ctx.compress_rare("grp", min_count=0)
    with pytest.raises(OperationError, match="to_replace"):
        ctx.replace(column="grp")
    with pytest.raises(OperationError, match="not found"):
        ctx.map_values("missing", {"a": "b"})


def test_categorical_metadata_only():
    ctx = FakeContextManager()
    ctx.map_values("grp", {"a": "b"})
    ctx.filter_valid("grp", ["a"])
    ctx.compress_rare("grp")
    ctx.replace(column="grp", to_replace="a", value="b")
    assert all(call[0] == "get_column_types" for call in ctx._adapter.calls)
    assert len(ctx._adapter.calls) == 4
