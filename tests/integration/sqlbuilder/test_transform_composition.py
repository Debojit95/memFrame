"""Compiled composition transforms roundtrip through run_sql."""

import math

import pytest


def _composition_ctx(mf):
    return mf.DataFrame(
        {
            "id": [1, 2, 3],
            "grp": ["a", "b", None],
            "x": [2.0, 3.0, None],
            "y": [10.0, 20.0, 30.0],
        },
        filename="sqlbuilder_transform_composition",
    )


def test_composition_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _composition_ctx(mf)
    tables_before = mf.list_tables()

    poly = mf.run_sql(ctx.poly("x", degree=3)).sort_values("id")
    assert poly["transformed_x_pow2"].tolist()[:2] == pytest.approx([4.0, 9.0])
    assert poly["transformed_x_pow3"].tolist()[:2] == pytest.approx([8.0, 27.0])
    assert math.isnan(poly["transformed_x_pow2"].tolist()[2])

    interact = mf.run_sql(ctx.interact("x", "y")).sort_values("id")
    values = interact["transformed_x_y_interaction"].tolist()
    assert values[:2] == pytest.approx([20.0, 60.0])
    assert math.isnan(values[2])

    mapped = mf.run_sql(ctx.map("x * 2", columns=["x"])).sort_values("id")
    values = mapped["mapped_x"].tolist()
    assert values[:2] == pytest.approx([4.0, 6.0])
    assert math.isnan(values[2])

    text = mf.run_sql(
        ctx.map("UPPER(x)", columns=["grp"])
    ).sort_values("id")
    assert text["mapped_grp"].tolist()[:2] == ["A", "B"]
    assert mf.list_tables() == tables_before
