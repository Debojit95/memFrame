"""Compiled merge, join, and concat queries roundtrip through run_sql."""


def _table_ctxs(mf):
    left = mf.DataFrame(
        {
            "id": [1, 2, 3],
            "grp": ["a", "b", "c"],
            "x": [10.0, 20.0, 30.0],
        },
        filename="sqlbuilder_merge_left",
    )
    right = mf.DataFrame(
        {
            "id": [2, 3, 4],
            "grp": ["b", "c", "d"],
            "y": [200.0, 300.0, 400.0],
        },
        filename="sqlbuilder_merge_right",
    )
    return left, right


def test_merge_join_roundtrip(builder_env):
    mf, _ = builder_env
    left, right = _table_ctxs(mf)
    tables_before = mf.list_tables()

    merged = mf.run_sql(left.merge(right, how="inner", on="id")).sort_values("id_x")
    assert merged["id_x"].tolist() == [2, 3]
    assert merged["id_y"].tolist() == [2, 3]
    assert merged["grp_x"].tolist() == ["b", "c"]
    assert merged["grp_y"].tolist() == ["b", "c"]
    assert merged["x"].tolist() == [20.0, 30.0]
    assert merged["y"].tolist() == [200.0, 300.0]

    left_joined = mf.run_sql(left.merge(right, how="left", on="id")).sort_values("id_x")
    assert left_joined["id_x"].tolist() == [1, 2, 3]
    assert left_joined["y"].tolist()[0] != left_joined["y"].tolist()[0]

    joined = mf.run_sql(left.join(right, how="left", on="id")).sort_values("id")
    assert joined["id"].tolist() == [1, 2, 3]
    assert joined["id_right"].tolist()[1:] == [2, 3]
    assert joined["grp_right"].tolist()[1:] == ["b", "c"]

    split = mf.run_sql(
        left.merge(right, left_on="id", right_on="id")
    ).sort_values("id_x")
    assert split["x"].tolist() == [20.0, 30.0]

    outer = mf.run_sql(left.join(right, how="outer", on="id")).sort_values("id")
    assert len(outer) == 4
    assert mf.list_tables() == tables_before


def test_concat_roundtrip(builder_env):
    mf, _ = builder_env
    left, right = _table_ctxs(mf)
    tables_before = mf.list_tables()

    stacked = mf.run_sql(left.concat([right], axis=0, join="outer"))
    assert len(stacked) == 6
    assert set(stacked.columns) == {"id", "grp", "x", "y"}
    assert stacked["x"].notna().sum() == 3
    assert stacked["y"].notna().sum() == 3

    inner = mf.run_sql(left.concat([right], axis=0, join="inner"))
    assert list(inner.columns) == ["grp", "id"]
    assert len(inner) == 6

    indexed = mf.run_sql(left.concat([right], axis=0, ignore_index=True))
    assert "__index__" in indexed.columns

    side = mf.run_sql(left.concat([right], axis=1, join="outer"))
    assert len(side) == 3
    assert {"id", "grp", "x", "id_1", "grp_1", "y"} == set(side.columns)
    assert mf.list_tables() == tables_before
