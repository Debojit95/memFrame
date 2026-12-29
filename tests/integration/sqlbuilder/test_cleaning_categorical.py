"""Compiled categorical cleaning queries roundtrip through run_sql."""


def _cat_ctx(mf):
    return mf.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "grp": ["a", "b", "a", "c", "d"],
        },
        filename="sqlbuilder_cleaning_cat",
    )


def test_categorical_operations_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _cat_ctx(mf)
    tables_before = mf.list_tables()

    mapped = mf.run_sql(ctx.map_values("grp", {"a": "A", "b": "B"}))
    assert mapped["cleaned_grp_mapped_a_b"].tolist() == ["A", "B", "A", "c", "d"]

    filtered = mf.run_sql(ctx.filter_valid("grp", ["a", "b"]))
    assert filtered["cleaned_grp_valid_values_a_b"].tolist() == [
        "a", "b", "a", None, None
    ]

    compressed = mf.run_sql(ctx.compress_rare("grp", min_count=2, other_label="other"))
    assert compressed["cleaned_grp_compressed_2_other"].tolist() == [
        "a", "other", "a", "other", "other"
    ]

    replaced = mf.run_sql(ctx.replace(column="grp", to_replace="a", value="A"))
    assert replaced["cleaned_grp_replaced"].tolist() == ["A", "b", "A", "c", "d"]
    assert mf.list_tables() == tables_before
