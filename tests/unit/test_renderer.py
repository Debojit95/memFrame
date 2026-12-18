import asyncio

import pandas as pd
import pytest

from memframe import MemFrame
from memframe.core.table import TableData
from memframe.db_manager.context import _is_table, _public_value
from memframe.exceptions import ConfigurationError
from memframe.utils.render import (
    RENDERERS,
    InlineTable,
    format_text_table,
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


def test_inline_table_is_plain_text_for_terminal_and_jupyter():
    table = InlineTable("+---+\n| a |\n+---+")
    assert isinstance(table, str)
    assert str(table) == "+---+\n| a |\n+---+"
    assert repr(table) == "+---+\n| a |\n+---+"
    html = table._repr_html_()
    assert html.startswith("<pre")
    assert "+---+" in html
    assert "&lt;" in InlineTable("<x>")._repr_html_()


def test_inline_table_escapes_html():
    assert "&lt;a&gt;" in InlineTable("<a>")._repr_html_()


def test_format_text_table_ascii_and_alignment():
    table = TableData.from_records(
        [{"name": "alice", "score": 1}, {"name": "bob", "score": 20}]
    )
    assert format_text_table(table) == (
        "+-------+-------+\n"
        "| name  | score |\n"
        "+-------+-------+\n"
        "| alice |     1 |\n"
        "| bob   |    20 |\n"
        "+-------+-------+"
    )


def test_format_text_table_preserves_index_and_multiline_cells():
    df = pd.DataFrame({"value": ["a\nb"]}, index=pd.Index([7], name="row"))
    text = format_text_table(df)
    assert "| row | value |" in text
    assert "| 7   | a\\nb  |" in text


def test_format_text_table_caps_rows_columns_and_width():
    table = TableData.from_records(
        [{"a": i, "b": f"value-{i}", "c": i * 2, "d": i * 3} for i in range(10)]
    )
    text = format_text_table(
        table, max_rows=4, max_cols=4, max_colwidth=6
    )
    lines = text.splitlines()
    assert "..." in text
    assert "val..." in text
    assert len(lines) == 8  # border + header + border + 4 rows + border
    assert "| ... |" in text


def test_format_text_table_empty_and_no_columns():
    assert format_text_table(TableData.empty_table(["a", "b"])) == (
        "+---+---+\n| a | b |\n+---+---+\n+---+---+"
    )
    assert format_text_table(TableData.from_arrow(__import__("pyarrow").table({}))) == (
        "(empty table)"
    )


def test_format_text_table_none_nan_and_dates():
    import datetime

    table = TableData.from_records(
        [
            {"a": None, "b": float("nan"), "c": datetime.date(2026, 1, 2)},
            {"a": 1.5, "b": 2.0, "c": None},
        ]
    )
    text = format_text_table(table)
    assert "NaN" in text
    assert "2026-01-02" in text
    assert "None" not in text


def test_render_table_inline_returns_text_not_dataframe():
    out = render_table(_df(), "inline")
    assert isinstance(out, InlineTable)
    assert not isinstance(out, pd.DataFrame)
    assert not hasattr(out, "columns")
    assert "| a | b |" in out


def test_render_table_pandas_and_polars():
    import polars as pl

    df = _df()
    assert render_table(df, "pandas") is df
    out = render_table(df, "polars")
    assert isinstance(out, pl.DataFrame)
    assert out.to_pandas().equals(df)
    assert isinstance(to_polars(TableData.from_pandas(df)), pl.DataFrame)


def test_render_table_accepts_table_data():
    table = TableData.from_records([{"a": 1, "b": "x"}])
    assert isinstance(render_table(table, "inline"), InlineTable)
    assert isinstance(render_table(table, "pandas"), pd.DataFrame)
    import polars as pl

    assert isinstance(render_table(table, "polars"), pl.DataFrame)


def test_render_table_transitional_polars_input():
    import polars as pl

    df = pl.DataFrame({"a": [1, 2]})
    out = render_table(df, "inline")
    assert isinstance(out, InlineTable)
    assert "| a |" in out


def test_render_table_non_table_values_pass_through():
    for value in (1, 1.5, "x", [1, 2], {"a": 1}, pd.Series([1, 2])):
        assert render_table(value, "inline") is value
        assert render_table(value, "pandas") is value
        assert render_table(value, "polars") is value


def test_render_iterator_wraps_all_renderers():
    import polars as pl

    def chunks():
        yield _df()
        yield _df()

    inline_chunks = list(render_iterator(chunks(), "inline"))
    assert len(inline_chunks) == 2
    assert all(isinstance(chunk, InlineTable) for chunk in inline_chunks)

    pandas_chunks = list(render_iterator(chunks(), "pandas"))
    assert all(isinstance(chunk, pd.DataFrame) for chunk in pandas_chunks)

    polars_chunks = list(render_iterator(chunks(), "polars"))
    assert all(isinstance(chunk, pl.DataFrame) for chunk in polars_chunks)


def test_render_iterator_async_generator():
    import polars as pl

    async def chunks():
        yield _df()
        yield _df()

    async def collect():
        return [chunk async for chunk in render_iterator(chunks(), "polars")]

    out = asyncio.run(collect())
    assert len(out) == 2
    assert all(isinstance(chunk, pl.DataFrame) for chunk in out)


def test_render_iterator_non_iterator_passthrough():
    value = _df()
    assert render_iterator(value, "inline") is value


def test_memframe_renderer_defaults_to_inline():
    assert MemFrame().renderer == "inline"


def test_memframe_renderer_polars():
    assert MemFrame(renderer="polars").renderer == "polars"


def test_memframe_renderer_rejects_unknown_value():
    with pytest.raises(ConfigurationError):
        MemFrame(renderer="excel")


def _envelope(result=_df, generated=None):
    return {
        "is_error": False,
        "message": "ok",
        "result": result() if callable(result) else result,
        "generated_cols": generated or [],
    }


def test_public_value_inline_returns_text_and_remembers_metadata():
    mf = MemFrame()
    out = _public_value(_envelope(generated=["a"]), renderer="inline", owner=mf)
    assert isinstance(out, InlineTable)
    assert not isinstance(out, pd.DataFrame)
    assert mf._pop_result_meta(out)["generated_cols"] == ["a"]
    assert mf._pop_result_meta(out) is None


def test_public_value_accepts_neutral_table_data():
    table = TableData.from_records([{"a": 1}])
    out = _public_value(_envelope(table), renderer="inline", owner=MemFrame())
    assert isinstance(out, InlineTable)
    assert "| a |" in out


def test_public_value_pandas_renderer_returns_dataframe():
    mf = MemFrame(renderer="pandas")
    out = _public_value(_envelope(generated=["a"]), renderer="pandas", owner=mf)
    assert isinstance(out, pd.DataFrame)
    assert out.attrs["memframe_op"]["generated_cols"] == ["a"]


def test_public_value_polars_returns_polars_and_remembers_metadata():
    import polars as pl

    mf = MemFrame(renderer="polars")
    out = _public_value(_envelope(generated=["a"]), renderer="polars", owner=mf)
    assert isinstance(out, pl.DataFrame)
    assert out.to_pandas().equals(_df())
    assert mf._pop_result_meta(out)["generated_cols"] == ["a"]
    assert mf._pop_result_meta(out) is None


def test_async_item_assignment_awaited_result_inline():
    async def run():
        mf = MemFrame(
            connection_type="local",
            connection_params={"db_path": ":memory:"},
        )
        await mf.aconnect()
        try:
            ctx = await mf.aupload_df(_df(), filename="async_item_inline")
            ctx["twice"] = await ctx.aadd("a", "a")
            return await ctx.ahead(10)
        finally:
            await mf.aclose()

    out = asyncio.run(run())
    assert isinstance(out, InlineTable)
    assert "twice" in out


def test_result_metadata_does_not_match_recycled_object_id(monkeypatch):
    import memframe.db_manager.context as context

    class _Carrier:
        pass

    mf = MemFrame()
    original = _Carrier()
    replacement = _Carrier()
    monkeypatch.setattr(
        context,
        "id",
        lambda obj: 424242 if obj in (original, replacement) else id(obj),
        raising=False,
    )
    mf._remember_result_meta(original, {"generated_cols": ["stale"]})
    assert mf._pop_result_meta(replacement) is None


def test_public_value_leaves_scalars_lists_and_dicts_untouched():
    for value in (3, "x", [1, 2], {"k": 1}):
        out = _public_value(_envelope(value), renderer="inline", owner=MemFrame())
        assert out == value


def test_public_value_converts_iterator_chunks():
    import polars as pl

    async def chunks():
        yield _df()

    envelope = {"is_error": False, "message": "ok", "result": None, "iterator": chunks()}
    out = _public_value(envelope, renderer="polars", owner=MemFrame(renderer="polars"))

    async def collect():
        return [chunk async for chunk in out]

    rendered = asyncio.run(collect())
    assert len(rendered) == 1
    assert isinstance(rendered[0], pl.DataFrame)


def test_public_value_inline_iterator_chunks_are_text():
    async def chunks():
        yield _df()

    envelope = {"is_error": False, "message": "ok", "result": None, "iterator": chunks()}
    out = _public_value(envelope, renderer="inline", owner=MemFrame())

    async def collect():
        return [chunk async for chunk in out]

    rendered = asyncio.run(collect())
    assert len(rendered) == 1
    assert isinstance(rendered[0], InlineTable)


def test_is_table_detects_pandas_polars_and_table_data():
    import polars as pl

    assert _is_table(_df())
    assert _is_table(pl.DataFrame({"a": [1]}))
    assert _is_table(TableData.from_records([{"a": 1}]))
    assert not _is_table([1, 2])
    assert not _is_table({"a": 1})
    assert not _is_table(InlineTable("table"))
