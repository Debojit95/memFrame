"""Mode flag and sql_builder dispatch skeleton."""

import asyncio

import pytest

from memframe import MemFrame
from memframe.db_manager.context import ContextManager
from memframe.exceptions import (
    ConfigurationError,
    ConnectionNotReady,
    OperationError,
)
from memframe.sqlbuilder import dispatch


def _memframe(**kwargs):
    return MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
        **kwargs,
    )


def test_sql_builder_defaults_off():
    mf = _memframe()
    assert mf.sql_builder is False


def test_sql_builder_flag_is_read_only():
    mf = _memframe(sql_builder=True)
    assert mf.sql_builder is True
    with pytest.raises(AttributeError):
        mf.sql_builder = False


def test_sql_builder_must_be_boolean():
    with pytest.raises(ConfigurationError, match="sql_builder"):
        _memframe(sql_builder="yes")


def test_builder_context_routes_sync_and_async_methods(monkeypatch):
    calls = []

    def fake_compiler(ctx, *args, **kwargs):
        calls.append((ctx, args, kwargs))
        return "SELECT 1"

    monkeypatch.setitem(dispatch._COMPILERS, "mean", fake_compiler)

    mf = _memframe(sql_builder=True)
    ctx = ContextManager(mf)

    assert ctx.mean("x") == "SELECT 1"
    assert calls[-1][0] is ctx
    assert calls[-1][1] == ("x",)
    assert calls[-1][2] == {}

    assert asyncio.run(ctx.amean("x")) == "SELECT 1"
    assert calls[-1][0] is ctx
    assert calls[-1][1] == ("x",)


def test_builder_a_prefixed_operation_names_do_not_strip_real_names(monkeypatch):
    seen = []

    def fake_compiler(ctx, *args, **kwargs):
        seen.append(args)
        return "SELECT 1"

    monkeypatch.setitem(dispatch._COMPILERS, "asin", fake_compiler)
    ctx = ContextManager(_memframe(sql_builder=True))

    assert ctx.asin("ratio") == "SELECT 1"
    assert asyncio.run(ctx.aasin("ratio")) == "SELECT 1"
    assert seen == [("ratio",), ("ratio",)]


def test_unregistered_builder_operation_fails_loudly():
    ctx = ContextManager(_memframe(sql_builder=True))

    with pytest.raises(OperationError, match="sql_builder"):
        ctx.mean("x")
    with pytest.raises(OperationError, match="sql_builder"):
        asyncio.run(ctx.amean("x"))


def test_unknown_attribute_still_raises_attribute_error():
    ctx = ContextManager(_memframe(sql_builder=True))
    with pytest.raises(AttributeError):
        ctx.not_a_real_operation


def test_builder_mode_blocks_unimplemented_surfaces():
    ctx = ContextManager(_memframe(sql_builder=True))

    with pytest.raises(OperationError, match="sql_builder"):
        ctx.columns
    with pytest.raises(OperationError, match="sql_builder"):
        ctx.dt
    with pytest.raises(OperationError, match="sql_builder"):
        ctx.groupby("grp")
    with pytest.raises(OperationError, match="sql_builder"):
        ctx.chain()


def test_raw_sql_execution_is_passthrough(monkeypatch):
    def should_not_run(*args, **kwargs):
        raise AssertionError("run_sql was routed through the builder compiler")

    monkeypatch.setitem(dispatch._COMPILERS, "run_sql", should_not_run)
    ctx = ContextManager(_memframe(sql_builder=True))

    # Passthrough reaches the real SQL wrapper, which then notes there is no
    # live connection instead of calling the builder compiler.
    with pytest.raises(ConnectionNotReady):
        ctx.run_sql("SELECT 1")


def test_dispatch_registry_and_unsupported_error():
    operation = "_unit_test_operation"
    assert not dispatch.is_registered(operation)

    async def compiler(ctx, value):
        return f"SELECT {value}"

    dispatch.register_operation(operation)(compiler)
    try:
        assert dispatch.is_registered(operation)
        assert operation in dispatch.registered_operations()
        ctx = object()
        assert dispatch.compile_operation(ctx, operation, 7) == "SELECT 7"
        assert asyncio.run(
            dispatch.acompile_operation(ctx, operation, 8)
        ) == "SELECT 8"
        with pytest.raises(OperationError, match="sql_builder"):
            asyncio.run(
                dispatch.acompile_operation(ctx, "_missing_operation")
            )
    finally:
        dispatch._COMPILERS.pop(operation, None)

    with pytest.raises(OperationError, match="sql_builder"):
        dispatch.compile_operation(object(), "_missing_operation")


def test_make_operation_callable_metadata():
    callable_ = dispatch.make_operation_callable(
        object(), "demo", is_async=False
    )
    assert callable_.__name__ == "demo"
    async_callable = dispatch.make_operation_callable(
        object(), "ademo", is_async=True
    )
    assert async_callable.__name__ == "ademo"
