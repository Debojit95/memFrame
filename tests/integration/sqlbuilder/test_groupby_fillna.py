"""Compiled grouped fill-na queries roundtrip through run_sql."""

def test_groupby_fillna_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = mf.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "grp": ["a", "a", "b", "b"],
            "x": [10.0, None, 30.0, 50.0],
            "y": [1.0, None, None, 4.0],
        },
        filename="sqlbuilder_groupby_fillna",
    )
    tables_before = mf.list_tables()

    mean = mf.run_sql(ctx.groupby("grp").fillna("x", method="mean")).sort_values("id")
    assert mean["cleaned_x_mean_filled"].tolist() == [10.0, 10.0, 30.0, 50.0]

    constant = mf.run_sql(
        ctx.groupby("grp").fillna("y", value=-1, method="constant")
    ).sort_values("id")
    assert constant["cleaned_y_constant_filled_-1"].tolist() == [1.0, -1.0, -1.0, 4.0]

    source = ctx.run_sql("SELECT * FROM {table}")
    assert "cleaned_x_mean_filled" not in source.columns
    assert mf.list_tables() == tables_before
