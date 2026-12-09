import asyncio

import pandas as pd
import pytest

from memframe.exceptions import ConfigurationError
from memframe import MemFrame
from memframe.db_manager.context import _is_table, _public_value
from memframe.utils.render import (
    RENDERERS,
    render_iterator,
    render_table,
    to_polars,
    validate_renderer,
)


def _df():
    return pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})


def test_validate_renderer_accepts_known_values_and_normalizes_case():
    for name in RENDERERS:
        assert validate_renderer(name) == name
    assert validate_renderer("POLARS") == "polars"


def test_validate_renderer_rejects_unknown_value():
    with pytest.raises(ConfigurationError):
        validate_renderer("excel")


def test_render_table_pandas_and_inline_are_identity():
    df = _df()
    assert render_table(df, "pandas") is df
    assert render_table(df, "inline") is df


def test_render_table_non_table_values_pass_through():
    for value in (1, 1.5, "x", [1, 2], {"a": 1}, pd.Series([1, 2])):
        assert render_table(value, "polars") is value


def test_render_table_polars():
    pl = pytest.importorskip("polars")
    out = render_table(_df(), "polars")
    assert isinstance(out, pl.DataFrame)
    assert out.to_pandas().equals(_df())


def test_to_polars_empty_frame():
    pl = pytest.importorskip("polars")
    assert isinstance(to_polars(pd.DataFrame()), pl.DataFrame)


def test_render_iterator_sync_generator():
    pl = pytest.importorskip("polars")

    def chunks():
        yield _df()
        yield _df()

    out = list(render_iterator(chunks(), "polars"))
    assert len(out) == 2
    assert all(isinstance(chunk, pl.DataFrame) for chunk in out)


def test_render_iterator_async_generator():
    pl = pytest.importorskip("polars")

    async def chunks():
        yield _df()
        yield _df()

    async def collect():
        return [chunk async for chunk in render_iterator(chunks(), "polars")]

    out = asyncio.run(collect())
    assert len(out) == 2
    assert all(isinstance(chunk, pl.DataFrame) for chunk in out)


def test_render_iterator_pandas_passthrough():
    async def chunks():
        yield _df()

    gen = chunks()
    assert render_iterator(gen, "inline") is gen


def test_memframe_renderer_defaults_to_inline():
    assert MemFrame().renderer == "inline"


def test_memframe_renderer_polars():
    pytest.importorskip("polars")
    assert MemFrame(renderer="polars").renderer == "polars"


def test_memframe_renderer_rejects_unknown_value():
    with pytest.raises(ConfigurationError):
        MemFrame(renderer="excel")


def test_memframe_renderer_polars_requires_dependency(monkeypatch):
    import memframe.utils.render as render

    def missing():
        raise ConfigurationError("polars is not installed")

    monkeypatch.setattr(render, "_import_polars", missing)
    with pytest.raises(ConfigurationError, match="polars"):
        MemFrame(renderer="polars")


def _envelope(result=_df, generated=None):
    return {
        "is_error": False,
        "message": "ok",
        "result": result() if callable(result) else result,
        "generated_cols": generated or [],
    }


def test_public_value_inline_returns_pandas_with_metadata():
    df = _public_value(_envelope(), renderer="inline", owner=MemFrame())
    assert isinstance(df, pd.DataFrame)
    assert df.attrs["memframe_op"]["generated_cols"] == []


def test_public_value_polars_returns_polars_and_remembers_metadata():
    pytest.importorskip("polars")
    mf = MemFrame(renderer="polars")
    out = _public_value(_envelope(generated=["a"]), renderer="polars", owner=mf)
    assert not isinstance(out, pd.DataFrame)
    assert out.to_pandas().equals(_df())
    assert mf._pop_result_meta(out)["generated_cols"] == ["a"]
    assert mf._pop_result_meta(out) is None


def test_public_value_leaves_scalars_lists_and_dicts_untouched():
    for value in (3, "x", [1, 2], {"k": 1}):
        out = _public_value(_envelope(value), renderer="polars", owner=MemFrame())
        assert out == value


def test_public_value_converts_iterator_chunks():
    pl = pytest.importorskip("polars")

    async def chunks():
        yield _df()

    envelope = {"is_error": False, "message": "ok", "result": None, "iterator": chunks()}
    out = _public_value(envelope, renderer="polars", owner=MemFrame(renderer="polars"))

    async def collect():
        return [chunk async for chunk in out]

    rendered = asyncio.run(collect())
    assert len(rendered) == 1
    assert isinstance(rendered[0], pl.DataFrame)


def test_is_table_detects_pandas_and_polars():
    pytest.importorskip("polars")
    import polars as pl

    assert _is_table(_df())
    assert _is_table(pl.DataFrame({"a": [1]}))
    assert not _is_table([1, 2])
    assert not _is_table({"a": 1})


