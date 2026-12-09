import asyncio

import pandas as pd
import pytest

from memframe.exceptions import ConfigurationError
from memframe import MemFrame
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

