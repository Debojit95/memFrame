"""Lazy dt and groupby builder proxies for sql_builder mode."""

import asyncio

import pytest

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.builders import BuilderDT, BuilderGroupBy
from memframe.sqlbuilder.query import Relation, select_expressions
from tests.unit.sqlbuilder_helpers import FakeContextManager


def _register_dt_year(monkeypatch, calls):
    def compile_year(state, column):
        calls.append(
            {
                "namespace": state.namespace,
                "column": column,
                "relation": state.relation,
            }
        )
        generated = f"dt_{column}_year"
        expression = f'EXTRACT(YEAR FROM "_src"."{column}") AS "{generated}"'
        output = list(state.relation.visible_columns) + [generated]
        return select_expressions(
            state.relation,
            [f'"_src"."{name}"' for name in state.relation.visible_columns]
            + [expression],
            columns=output,
        )

    monkeypatch.setitem(
        dispatch._COMPILERS, ("dt", "year"), compile_year
    )


def _register_groupby_mean(monkeypatch, calls, marker="GRP"):
    def compile_mean(state, column, map_feature=False):
        calls.append(
            {
                "namespace": state.namespace,
                "column": column,
                "map_feature": map_feature,
                "group_cols": state.group_cols,
                "window": dict(state.window) if state.window else None,
                "relation": state.relation,
            }
        )
        group_expr = ", ".join(
            f'"_src"."{name}"' for name in state.group_cols
        )
        generated = f"{column}_mean"
        sql = (
            f'SELECT {group_expr}, AVG("_src"."{column}") AS "{generated}" '
            f"FROM ({state.relation.sql}) AS \"_src\" "
            f"GROUP BY {group_expr}"
        )
        return Relation(
            sql,
            columns=tuple(state.group_cols) + (generated,),
            dialect=state.context.dialect,
        )

    monkeypatch.setitem(
        dispatch._COMPILERS, ("groupby", "mean"), compile_mean
    )


def test_dt_proxy_compiles_sync_and_async_operations(monkeypatch):
    calls = []
    _register_dt_year(monkeypatch, calls)
    ctx = FakeContextManager()

    proxy = ctx.dt
    assert isinstance(proxy, BuilderDT)

    sync_sql = proxy.year("created_at")
    assert sync_sql.startswith(
        'SELECT "_src"."id", "_src"."grp", "_src"."x", "_src"."y", '
        '"_src"."created_at", '
    )
    assert '"dt_created_at_year"' in sync_sql
    assert 'FROM (SELECT "_mf_idx", "id"' in sync_sql
    assert sync_sql.count("_mf_idx") == 1

    async_sql = asyncio.run(proxy.ayear("created_at"))
    assert async_sql == sync_sql
    assert [call["column"] for call in calls] == ["created_at", "created_at"]
    assert all(call["namespace"] == "dt" for call in calls)
    assert all(call["relation"].columns[0] == "_mf_idx" for call in calls)

    adapter = ctx._adapter
    assert adapter.calls == [
        ("get_column_types", "sales", "main"),
        ("get_column_types", "sales", "main"),
    ]


def test_dt_proxy_rejects_unknown_attributes_and_unregistered_ops(monkeypatch):
    ctx = FakeContextManager()
    with pytest.raises(AttributeError):
        ctx.dt.not_a_datetime_method

    monkeypatch.delitem(dispatch._COMPILERS, ("dt", "year"))
    with pytest.raises(OperationError, match="sql_builder"):
        ctx.dt.year("created_at")


def test_groupby_proxy_compiles_sync_and_async_operations(monkeypatch):
    calls = []
    _register_groupby_mean(monkeypatch, calls)
    ctx = FakeContextManager()

    grouped = ctx.groupby("grp")
    assert isinstance(grouped, BuilderGroupBy)
    assert grouped.group_cols == ("grp",)

    sql = grouped.mean("x")
    assert sql.startswith('SELECT "_src"."grp", AVG("_src"."x") AS "x_mean"')
    assert '"main"."sales"' in sql
    assert '"_mf_idx"' not in sql.split(" FROM ", 1)[0]
    assert '"x_mean"' in sql

    async_sql = asyncio.run(ctx.groupby("grp").amean("x"))
    assert async_sql == sql
    assert len(calls) == 2
    assert calls[0]["namespace"] == "groupby"
    assert calls[0]["column"] == "x"
    assert calls[0]["window"] is None
    assert calls[0]["group_cols"] == ("grp",)
    assert calls[1]["relation"].dialect == "duckdb"


def test_groupby_window_builder_captures_window_state(monkeypatch):
    calls = []
    _register_groupby_mean(monkeypatch, calls)
    ctx = FakeContextManager()

    ctx.groupby("grp").rolling(3, order_by="id").mean("x")
    ctx.groupby("grp", "id").expanding(min_periods=2).mean("x")
    ctx.groupby("grp").ewm(span=4, adjust=False).mean("x")

    assert calls[0]["window"] == {
        "kind": "rolling",
        "args": (3,),
        "kwargs": {"order_by": "id"},
    }
    assert calls[1]["group_cols"] == ("grp", "id")
    assert calls[1]["window"] == {
        "kind": "expanding",
        "args": (),
        "kwargs": {"min_periods": 2},
    }
    assert calls[2]["window"] == {
        "kind": "ewm",
        "args": (),
        "kwargs": {"span": 4, "adjust": False},
    }


def test_groupby_rejects_unknown_empty_and_unregistered(monkeypatch):
    ctx = FakeContextManager()
    with pytest.raises(ValueError, match="at least one group-by"):
        ctx.groupby()
    with pytest.raises(AttributeError):
        ctx.groupby("grp").not_a_groupby_method
    monkeypatch.delitem(dispatch._COMPILERS, ("groupby", "mean"))
    with pytest.raises(OperationError, match="sql_builder"):
        ctx.groupby("grp").mean("x")


def test_context_and_builder_namespaces_do_not_collide(monkeypatch):
    calls = []
    _register_groupby_mean(monkeypatch, calls)

    def compile_mean(state, column):
        return Relation(
            f'SELECT AVG("{column}") FROM {state.context.qualified_table()}',
            columns=(f"{column}_mean",),
            dialect=state.context.dialect,
        )

    monkeypatch.setitem(dispatch._COMPILERS, ("context", "mean"), compile_mean)
    ctx = FakeContextManager()

    assert ctx.mean("x") == 'SELECT AVG("x") FROM "main"."sales"'
    assert ctx.groupby("grp").mean("x").startswith(
        'SELECT "_src"."grp", AVG'
    )
    assert len(calls) == 1


def test_builder_proxy_helpers_are_non_private_and_repr_friendly():
    ctx = FakeContextManager()
    assert "year" in dir(ctx.dt)
    groupby = ctx.groupby("grp", "id")
    assert "grp" in repr(groupby)
    with pytest.raises(AttributeError):
        groupby.__private_lookup__


def test_builder_compile_never_executes_adapter_calls(monkeypatch):
    calls = []
    _register_groupby_mean(monkeypatch, calls)
    _register_dt_year(monkeypatch, calls)
    ctx = FakeContextManager()

    ctx.dt.year("created_at")
    ctx.groupby("grp").mean("x")

    assert all(call[0] == "get_column_types" for call in ctx._adapter.calls)
    assert len(ctx._adapter.calls) == 2
