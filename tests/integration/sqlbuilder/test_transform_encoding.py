"""Compiled encoding transforms roundtrip through run_sql."""

import math
from datetime import datetime

import pytest


def _encoding_ctx(mf):
    return mf.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "grp": ["a", "b", "b", "c", None],
            "x": [1.0, 2.0, 3.0, 4.0, None],
            "y": [10.0, 20.0, 30.0, 40.0, 50.0],
            "created_at": [
                datetime(2024, 1, 15),
                datetime(2024, 2, 15),
                datetime(2024, 3, 15),
                datetime(2024, 4, 15),
                None,
            ],
        },
        filename="sqlbuilder_transform_encoding",
    )


def test_categorical_encoding_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _encoding_ctx(mf)
    tables_before = mf.list_tables()

    ordinal = mf.run_sql(ctx.ordinal_encode("grp")).sort_values("id")[
        "transformed_grp_ordinal"
    ].tolist()
    assert ordinal[:4] == [0.0, 1.0, 1.0, 2.0]
    assert math.isnan(ordinal[4])

    label = mf.run_sql(ctx.label_encode("grp")).sort_values("id")[
        "transformed_grp_label"
    ].tolist()
    assert label[:4] == [1.0, 0.0, 0.0, 2.0]
    assert math.isnan(label[4])

    freq = mf.run_sql(ctx.frequency_encode("grp")).sort_values("id")[
        "transformed_grp_freq"
    ].tolist()
    assert freq[:4] == pytest.approx([0.25, 0.5, 0.5, 0.25])
    assert math.isnan(freq[4])

    target = mf.run_sql(ctx.target_encode("grp", "y")).sort_values("id")[
        "transformed_grp_target"
    ].tolist()
    assert target[:4] == pytest.approx(
        [310 / 11, 350 / 12, 350 / 12, 340 / 11]
    )
    assert math.isnan(target[4])

    binarized = mf.run_sql(ctx.binarize("grp", value="b")).sort_values("id")
    assert binarized["transformed_grp_is_b"].tolist() == [0, 1, 1, 0, 0]

    conditioned = mf.run_sql(ctx.binarize("x", condition="> 2")).sort_values("id")
    cond_col = next(c for c in conditioned.columns if c.startswith("transformed_x_"))
    assert conditioned[cond_col].tolist() == [0, 0, 1, 1, 0]

    cycled = mf.run_sql(
        ctx.cyclical_encode("created_at", features=["month", "dow"])
    ).sort_values("id")
    months = [1, 2, 3, 4]
    sin_values = cycled["transformed_created_at_month_sin"].tolist()
    cos_values = cycled["transformed_created_at_month_cos"].tolist()
    assert sin_values[:4] == pytest.approx(
        [math.sin(2 * math.pi * m / 12) for m in months]
    )
    assert cos_values[:4] == pytest.approx(
        [math.cos(2 * math.pi * m / 12) for m in months]
    )
    assert math.isnan(sin_values[4]) and math.isnan(cos_values[4])
    assert mf.list_tables() == tables_before
