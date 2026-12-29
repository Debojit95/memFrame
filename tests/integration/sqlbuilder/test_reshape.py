"""Compiled reshape queries roundtrip through run_sql."""

import pytest


def _explode_ctx(mf):
    return mf.DataFrame(
        {"id": [1, 2], "tags": ["[a,b]", "[c]"]},
        filename="sqlbuilder_reshape_explode",
    )


def _melt_ctx(mf):
    return mf.DataFrame(
        {"id": [1, 2], "x": [10, 20], "y": [30, 40]},
        filename="sqlbuilder_reshape_melt",
    )


def _rank_ctx(mf):
    return mf.DataFrame(
        {
            "employee": ["Alice", "Bob", "Charlie", "Diana", "Eve", "Frank"],
            "department": ["HR", "HR", "IT", "IT", "IT", "Sales"],
            "score": [85, 92, 78, 88, 92, 80],
        },
        filename="sqlbuilder_reshape_rank",
    )


def test_explode_and_melt_roundtrip(builder_env):
    mf, _ = builder_env
    exploded = mf.run_sql(_explode_ctx(mf).explode("tags"))
    assert exploded["id"].tolist() == [1, 1, 2]
    assert exploded["tags"].tolist() == ["a", "b", "c"]

    melted = mf.run_sql(
        _melt_ctx(mf).melt(id_vars=["id"], value_vars=["x", "y"])
    )
    records = sorted(
        zip(melted["id"], melted["variable"], melted["value"])
    )
    assert records == [
        (1, "x", 10), (1, "y", 30), (2, "x", 20), (2, "y", 40)
    ]


def test_rank_and_groupby_rank_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _rank_ctx(mf)

    ranked = mf.run_sql(
        ctx.rank("score", method="min")
    ).sort_values("employee")
    assert ranked["score_rank"].tolist() == [3, 5, 1, 4, 5, 2]

    grouped = mf.run_sql(
        ctx.groupby_rank(
            "department", "score", method="dense", pct=True
        )
    ).sort_values("employee")
    assert grouped["score_rank"].tolist() == pytest.approx(
        [0.5, 1.0, 1 / 3, 2 / 3, 1.0, 1.0]
    )
