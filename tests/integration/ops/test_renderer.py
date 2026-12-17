import asyncio

import pytest

from memframe import MemFrame


@pytest.fixture(scope="function")
def polars_memframe(backend_config, sample_df):
    mf = MemFrame(
        connection_type=backend_config["connection_type"],
        connection_params=backend_config.get("params", {}),
        deep_cache=True,
        renderer="polars",
    )
    asyncio.run(mf.aconnect())
    try:
        yield mf, mf.upload_df(sample_df, filename="renderer_dataset")
    finally:
        asyncio.run(mf.aclose())


@pytest.fixture(scope="function")
def inline_memframe(backend_config, sample_df):
    mf = MemFrame(
        connection_type=backend_config["connection_type"],
        connection_params=backend_config.get("params", {}),
        deep_cache=True,
        renderer="inline",
    )
    asyncio.run(mf.aconnect())
    try:
        yield mf, mf.upload_df(sample_df, filename="inline_renderer_dataset")
    finally:
        asyncio.run(mf.aclose())


def test_inline_renderer_returns_ascii_preview_including_cache_hits(inline_memframe):
    from memframe.utils.render import InlineTable

    _, ctx = inline_memframe
    first = ctx.sort_values(by="a")
    second = ctx.sort_values(by="a")

    for out in (first, second):
        assert isinstance(out, InlineTable)
        assert not hasattr(out, "iloc")
        assert "+" in out and "|" in out
        assert "IDX" not in out  # hidden internal index is not displayed
        assert "_mf_idx" not in out

    assert first._repr_html_().startswith("<pre")
    assert ctx.shape == (4, 5)
    assert isinstance(ctx.columns, list)


def test_inline_assignment_metadata_survives(inline_memframe):
    _, ctx = inline_memframe
    ctx["half"] = ctx.div("a", 2)
    assert "half" in ctx.columns
    out = ctx.head(5)
    assert "half" in out


def test_table_results_are_polars_including_cache_hits(polars_memframe):
    import polars as pl

    _, ctx = polars_memframe

    first = ctx.sort_values(by="a")
    second = ctx.sort_values(by="a")

    for out in (first, second):
        assert isinstance(out, pl.DataFrame)
        assert out["a"].to_list() == [10, 20, 30, 40]


def test_non_table_results_are_untouched(polars_memframe):
    _, ctx = polars_memframe
    assert ctx.shape == (4, 5)
    assert isinstance(ctx.columns, list)


def test_assignment_accepts_polars_result(polars_memframe):
    _, ctx = polars_memframe
    ctx["half"] = ctx.div("a", 2)
    assert "half" in ctx.columns
    assert ctx.head(5).to_pandas()["half"].tolist() == [5.0, 10.0, 15.0, 20.0]

