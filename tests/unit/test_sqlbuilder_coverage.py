"""Cross-family SQL builder guards: read-only statements and loud failures."""

import asyncio
import re

import pytest

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from tests.unit.sqlbuilder_helpers import FakeContextManager

_MUTATION_SQL = re.compile(
    r"\b(CREATE\s+TABLE|ALTER\s+TABLE|DROP\s+TABLE|TRUNCATE|"
    r"INSERT\s+INTO|DELETE\s+FROM|UPDATE\s+\S+\s+SET)\b",
    re.IGNORECASE,
)


def _representative_queries(ctx):
    return [
        ctx.head(3),
        ctx.filter("x >= 20"),
        ctx.sort_values("x", ascending=False),
        ctx.fillna("x", value=0, method="constant"),
        ctx.mean("x"),
        ctx.add("x", "y"),
        ctx.compare("x", "y", ">"),
        ctx.cumsum("x"),
        ctx.dt.year("created_at"),
        ctx.scale("x"),
        ctx.bin("x", bins=2),
        ctx.ordinal_encode("grp"),
        ctx.map("x * 2", columns=["x"]),
        ctx.poly("x", degree=2),
        ctx.groupby("grp").mean("x"),
        ctx.melt(id_vars=["id"], value_vars=["x", "y"]),
        ctx.rank("x"),
        ctx.describe(),
        ctx.info(),
        ctx.null_analysis(),
        ctx.rename({"grp": "group"}),
        ctx.astype(dtype_map={"x": "int", "id": "str"}),
        ctx.insert("flag", 1),
        ctx.insert("weight", [0.5, 1.5]),
    ]


def test_representative_queries_are_single_read_only_statements():
    ctx = FakeContextManager()
    for sql in _representative_queries(ctx):
        assert isinstance(sql, str) and sql.strip()
        assert sql.count(";") == 0
        assert not _MUTATION_SQL.search(sql), sql
    assert all(
        call[0] in {"get_column_types", "table_exists"}
        for call in ctx._adapter.calls
    )


def test_registered_operations_are_callable_and_unique():
    keys = list(dispatch._COMPILERS)
    assert len(keys) == len(set(keys))
    assert all(callable(fn) for fn in dispatch._COMPILERS.values())
    assert all(
        isinstance(ns, str) and isinstance(name, str) and ns and name
        for ns, name in keys
    )


def test_unsupported_surfaces_fail_clearly_and_metadata_only():
    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="sql_builder"):
        ctx.filter("x >= 20", create_flag=True)
    with pytest.raises(OperationError, match="sql_builder"):
        ctx.full_table(chunk_size=2)
    with pytest.raises(OperationError, match="sql_builder"):
        ctx.transpose()
    with pytest.raises(OperationError, match="sql_builder"):
        ctx.onehot("grp")
    with pytest.raises(OperationError, match="sql_builder"):
        ctx.pivot(index="id", columns="grp", values="x")
    with pytest.raises(OperationError, match="sql_builder"):
        ctx.items()
    with pytest.raises(OperationError, match="sql_builder"):
        ctx.create_index("id")
    with pytest.raises(OperationError, match="sql_builder"):
        ctx.bar(column="x")
    assert len(ctx._adapter.calls) == 5
    assert all(
        call[0] in {"get_column_types", "table_exists"}
        for call in ctx._adapter.calls
    )


def test_builder_blocks_in_place_assignment_and_cache_admin():
    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="sql_builder"):
        ctx["new_col"] = [1, 2]
    with pytest.raises(OperationError, match="sql_builder"):
        asyncio.run(ctx.aset("new_col", [1, 2]))
    with pytest.raises(OperationError, match="sql_builder"):
        asyncio.run(ctx.aclear_cache())
    assert ctx._adapter.calls == []
