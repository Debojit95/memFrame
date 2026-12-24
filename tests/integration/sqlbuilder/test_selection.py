"""Compiled selection queries roundtrip through run_sql."""

import datetime

import pandas as pd


def test_head_tail_and_sample_roundtrip(builder_env):
    mf, ctx = builder_env
    tables_before = mf.list_tables()

    head = mf.run_sql(ctx.head(2, columns=["id", "x"]))
    assert head["id"].tolist() == [1, 2]
    assert head["x"].tolist() == [10.0, 20.0]

    tail = mf.run_sql(ctx.tail(2, columns=["id", "x"]))
    assert tail["id"].tolist() == [4, 5]
    assert tail["x"].tolist() == [40.0, 50.0]

    sampled = mf.run_sql(ctx.sample(2))
    assert len(sampled) == 2 and set(sampled["id"]).issubset({1, 2, 3, 4, 5})
    seeded_sql = ctx.sample(2, random_state=11)
    first = mf.run_sql(seeded_sql)["id"].tolist()
    second = mf.run_sql(seeded_sql)["id"].tolist()
    assert first == second

    assert mf.list_tables() == tables_before


def test_select_dtypes_and_get_roundtrip(builder_env):
    mf, ctx = builder_env

    numeric = mf.run_sql(ctx.select_dtypes(include="numeric"))
    assert list(numeric.columns) == ["id", "x"]
    assert numeric["id"].tolist() == [1, 2, 3, 4, 5]

    got = mf.run_sql(ctx.get(["id", "missing"], default=-1))
    assert list(got.columns) == ["id", "missing"]
    assert got["id"].tolist() == [1, 2, 3, 4, 5]
    assert got["missing"].tolist() == [-1, -1, -1, -1, -1]


def test_at_and_iat_roundtrip(builder_env):
    mf, ctx = builder_env
    assert mf.run_sql(ctx.at(1, "x")) == 10.0
    assert mf.run_sql(ctx.at("b", "x", index_column="grp")) == 20.0
    assert mf.run_sql(ctx.iat(1, "x", "id")) == 20.0
    assert mf.run_sql(ctx.iat(4, "x", ["id"])) == 50.0


def test_asof_roundtrip_with_missing_branch(builder_env):
    mf, ctx = builder_env
    sql = ctx.asof(
        ["2024-01-03", datetime.date(2020, 1, 1)],
        on="created_at",
        subset=["x"],
    )
    result = mf.run_sql(sql)
    assert len(result) == 2
    assert result.iloc[0]["id"] == 3
    assert result.iloc[0]["x"] == 30.0
    assert result.iloc[0]["created_at"] == pd.Timestamp("2024-01-03")
    assert pd.isna(result.iloc[1]["id"])
    assert pd.isna(result.iloc[1]["x"])
    assert pd.isna(result.iloc[1]["created_at"])


def test_iloc_roundtrip_positions_slices_masks_and_where(builder_env):
    mf, ctx = builder_env

    scalar = mf.run_sql(ctx.iloc(row_indexer=-1, col_indexer=0))
    assert scalar == 5

    sliced = mf.run_sql(
        ctx.iloc(row_indexer=slice(1, 4), col_indexer=[0, 2])
    )
    assert list(sliced.columns) == ["id", "x"]
    assert sliced["id"].tolist() == [2, 3, 4]
    assert sliced["x"].tolist() == [20.0, 30.0, 40.0]

    reversed_rows = mf.run_sql(
        ctx.iloc(row_indexer=slice(None, None, -1), col_indexer=[0])
    )
    assert reversed_rows == [5, 4, 3, 2, 1]

    mask = mf.run_sql(
        ctx.iloc(
            row_indexer=[True, False, True, False, False],
            col_indexer=[0],
        )
    )
    assert mask == [1, 3]

    listed = mf.run_sql(
        ctx.iloc(row_indexer=[2, 0], col_indexer=[0, 2])
    )
    assert list(listed.columns) == ["id", "x"]
    assert listed["id"].tolist() == [3, 1]
    assert listed["x"].tolist() == [30.0, 10.0]

    labels = mf.run_sql(
        ctx.iloc(row_indexer=["1", "3"], index_column="id", col_indexer=[0])
    )
    assert labels == [1, 3]

    where = mf.run_sql(ctx.iloc(row_indexer="id = 4"))
    assert where["id"].tolist() == [4]
