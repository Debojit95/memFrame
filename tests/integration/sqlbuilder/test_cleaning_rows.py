"""Compiled row cleaning queries roundtrip through run_sql."""


def _row_ctx(mf):
    return mf.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "grp": ["a", "b", "a", "a"],
            "x": [10.0, None, 30.0, 10.0],
            "y": [1.0, 2.0, 3.0, 1.0],
        },
        filename="sqlbuilder_cleaning_rows",
    )


def test_dropna_drop_and_masks_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _row_ctx(mf)
    tables_before = mf.list_tables()

    dropna = mf.run_sql(ctx.dropna())
    assert dropna["id"].tolist() == [1, 3, 4]

    dropped = mf.run_sql(ctx.drop(index=[1]))
    assert dropped["id"].tolist() == [1, 3, 4]

    projected = mf.run_sql(ctx.drop(axis=1, columns=["grp"]))
    assert list(projected.columns) == ["id", "x", "y"]

    mask = mf.run_sql(ctx.isna())
    assert list(mask.columns) == ["id", "grp", "x", "y"]
    assert mask["x"].tolist() == [False, True, False, False]
    assert mf.run_sql(ctx.notna())["x"].tolist() == [True, False, True, True]
    assert mf.list_tables() == tables_before


def test_duplicates_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _row_ctx(mf)

    unique = mf.run_sql(
        ctx.drop_duplicates(subset=["grp"])
    ).sort_values("id")
    assert unique["id"].tolist() == [1, 2]
    last = mf.run_sql(
        ctx.drop_duplicates(subset=["grp"], keep="last")
    ).sort_values("id")
    assert last["id"].tolist() == [2, 4]
    none = mf.run_sql(
        ctx.drop_duplicates(subset=["grp"], keep=False)
    ).sort_values("id")
    assert none["id"].tolist() == [2]

    dup = mf.run_sql(ctx.duplicated(subset=["grp"])).sort_values("id")
    assert dup["duplicated"].tolist() == [False, False, True, True]
