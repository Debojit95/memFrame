"""Compiled binning transforms roundtrip through run_sql."""



def _bin_ctx(mf):
    return mf.DataFrame(
        {"id": [1, 2, 3, 4, 5], "x": [10.0, 20.0, 30.0, 40.0, None]},
        filename="sqlbuilder_transform_binning",
    )


def test_binning_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _bin_ctx(mf)
    tables_before = mf.list_tables()

    uniform = mf.run_sql(ctx.bin("x", bins=2))
    assert uniform["transformed_x_binned"].tolist() == [
        "bin_1", "bin_1", "bin_2", "bin_2", "missing"
    ]

    quantile = mf.run_sql(ctx.qcut("x", bins=2))
    assert quantile["transformed_x_binned"].tolist() == [
        "bin_1", "bin_1", "bin_2", "bin_2", "missing"
    ]
    assert mf.list_tables() == tables_before
