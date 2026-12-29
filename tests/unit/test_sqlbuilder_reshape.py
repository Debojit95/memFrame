"""Reshape operations compile to standalone SQL or fail clearly."""

import pytest

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from tests.unit.sqlbuilder_helpers import FakeContextManager


OPS = (
    "explode", "melt", "pivot", "pivot_table", "crosstab",
    "transpose", "rank", "groupby_rank",
)


def test_reshape_operations_registered():
    assert all(dispatch.is_registered(name) for name in OPS)


def test_explode_sql_all_dialects():
    ctx = FakeContextManager()
    exploded = ctx.explode("grp")
    assert "UNNEST(" in exploded and "str_split(" in exploded
    assert "starts_with(trim(" in exploded and "AS \"grp\"" in exploded

    multi = ctx.explode(["grp", "id"])
    assert multi.count("UNNEST(") == 2

    pg = FakeContextManager(dialect="postgres").explode("grp")
    assert "LATERAL" in pg and "string_to_array(" in pg
    assert "ARRAY[]::text[]" in pg

    ch = FakeContextManager(dialect="clickhouse").explode("grp")
    assert "arrayJoin(" in ch and "splitByString(" in ch
    assert "emptyArrayString()" in ch
    assert "AS `grp`" in ch

    with pytest.raises(OperationError, match="chunk_size"):
        ctx.explode("grp", chunk_size=2)
    with pytest.raises(OperationError, match="not found"):
        ctx.explode("missing")


def test_melt_sql_and_validation():
    ctx = FakeContextManager()
    melted = ctx.melt(id_vars=["id"], value_vars=["x", "y"])
    assert "UNION ALL" in melted
    assert "'x' AS \"variable\"" in melted
    assert "'y' AS \"variable\"" in melted
    assert 'AS "value"' in melted
    assert '"_src"."id"' in melted

    all_values = ctx.melt(id_vars=["id"], value_vars=None)
    assert '"x"' in all_values and '"y"' in all_values
    assert "'_mf_idx' AS \"variable\"" not in all_values

    custom = ctx.melt(
        id_vars=["id"],
        value_vars=["x"],
        var_name="metric",
        value_name="amount",
    )
    assert "'x' AS \"metric\"" in custom
    assert 'AS "amount"' in custom

    with pytest.raises(OperationError, match="value_vars cannot be empty"):
        ctx.melt(id_vars=["id"], value_vars=[])
    with pytest.raises(OperationError, match="not found"):
        ctx.melt(id_vars=["id"], value_vars=["missing"])
    with pytest.raises(OperationError, match="already exists"):
        ctx.melt(id_vars=["id"], value_vars=["x"], value_name="grp")
    with pytest.raises(OperationError, match="chunk_size"):
        ctx.melt(id_vars=["id"], value_vars=["x"], chunk_size=2)


def test_rank_and_groupby_rank_sql():
    ctx = FakeContextManager()
    ranked = ctx.rank("x", method="min", ascending=False)
    assert '"x_rank"' in ranked
    assert "RANK() OVER (ORDER BY" in ranked
    assert "DESC" in ranked and "CASE WHEN" in ranked

    dense = ctx.rank(["x"], method="dense", na_option="top")
    assert "DENSE_RANK() OVER" in dense and "NULLS FIRST" in dense
    first = ctx.rank("x", method="first", na_option="bottom")
    assert "ROW_NUMBER() OVER" in first and "NULLS LAST" in first
    max_rank = ctx.rank("x", method="max")
    assert "COUNT(*) OVER (PARTITION BY" in max_rank
    avg = ctx.rank("x", method="average", pct=True)
    assert "/ 2.0" in avg and "CAST(" in avg and "NULLIF(COUNT(*) OVER ()" in avg

    grouped = ctx.groupby_rank("grp", ["x"], method="dense", pct=True)
    assert '"x_rank"' in grouped
    assert "PARTITION BY \"_src\".\"grp\"" in grouped
    assert "DENSE_RANK() OVER (PARTITION BY" in grouped
    assert "CAST(" in grouped

    ch = FakeContextManager(dialect="clickhouse").groupby_rank(
        "grp", ["x"], pct=True
    )
    assert "toFloat64(" in ch

    with pytest.raises(OperationError, match="Unsupported method"):
        ctx.rank("x", method="nonsense")
    with pytest.raises(OperationError, match="na_option"):
        ctx.rank("x", na_option="nonsense")
    with pytest.raises(OperationError, match="chunk_size"):
        ctx.rank("x", chunk_size=2)
    with pytest.raises(OperationError, match="not found"):
        ctx.groupby_rank("missing", ["x"])


def test_dynamic_shape_reshape_operations_fail():
    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="sql_builder"):
        ctx.pivot(index="id", columns="grp", values="x")
    with pytest.raises(OperationError, match="sql_builder"):
        ctx.pivot_table(index="id", values="x")
    with pytest.raises(OperationError, match="sql_builder"):
        ctx.crosstab(index="id", columns="grp")
    with pytest.raises(OperationError, match="sql_builder"):
        ctx.transpose()


def test_reshape_metadata_only():
    ctx = FakeContextManager()
    ctx.explode("grp")
    ctx.melt(id_vars=["id"], value_vars=["x"])
    ctx.rank("x")
    ctx.groupby_rank("grp", "x")
    assert all(call[0] == "get_column_types" for call in ctx._adapter.calls)
    assert len(ctx._adapter.calls) == 4
