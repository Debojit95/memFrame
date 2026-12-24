"""Compiled sorting queries roundtrip through run_sql."""


def test_sort_values_directions_and_nulls(builder_env):
    mf, _ = builder_env
    ctx = mf.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "value": [None, 20.0, 10.0, None, 15.0, 10.0],
        },
        filename="sqlbuilder_sorting",
    )
    tables_before = mf.list_tables()

    ascending_first = mf.run_sql(
        ctx.sort_values("value", ascending=True, na_position="first")
    )
    assert ascending_first["id"].tolist() == [1, 4, 3, 6, 5, 2]

    ascending_last = mf.run_sql(ctx.sort_values("value", ascending=True))
    assert ascending_last["id"].tolist() == [3, 6, 5, 2, 1, 4]

    descending_last = mf.run_sql(
        ctx.sort_values("value", ascending=False, na_position="last")
    )
    assert descending_last["id"].tolist() == [2, 5, 3, 6, 1, 4]

    descending_first = mf.run_sql(
        ctx.sort_values("value", ascending=False, na_position="first")
    )
    assert descending_first["id"].tolist() == [1, 4, 2, 5, 3, 6]

    multi = mf.run_sql(
        ctx.sort_values(
            ["value", "id"],
            ascending=[True, False],
            na_position="last",
            columns=["id"],
        )
    )
    assert list(multi.columns) == ["id", "value"]
    assert multi["id"].tolist() == [6, 3, 5, 2, 4, 1]

    assert mf.list_tables() == tables_before
