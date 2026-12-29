"""Compiled schema, assignment, and update queries roundtrip through run_sql."""

import asyncio


def _schema_ctx(mf):
    return mf.DataFrame(
        {
            "id": [1, 2],
            "grp": ["a", "b"],
            "x": [10.0, 20.0],
        },
        filename="sqlbuilder_schema",
    )


def test_rename_astype_insert_roundtrip(builder_env):
    mf, _ = builder_env
    ctx = _schema_ctx(mf)
    tables_before = mf.list_tables()

    renamed = mf.run_sql(ctx.rename({"grp": "group"}))
    assert list(renamed.columns) == ["id", "group", "x"]
    assert sorted(renamed["group"].tolist()) == ["a", "b"]

    casted = mf.run_sql(ctx.astype(dtype_map={"id": "str", "x": "int"}))
    assert list(casted.columns) == ["id", "x"]
    casted = casted.sort_values("x")
    assert casted["id"].tolist() == ["1", "2"]
    assert casted["x"].tolist() == [10, 20]

    paired = mf.run_sql(
        ctx.astype(columns=["id", "x"], dtypes=["str", "float64"])
    )
    assert list(paired.columns) == ["id", "x"]
    assert sorted(paired["x"].tolist()) == [10.0, 20.0]

    scalar = mf.run_sql(ctx.insert("flag", 1)).sort_values("id")
    assert scalar["flag"].tolist() == [1, 1]
    assert sorted(scalar["x"].tolist()) == [10.0, 20.0]

    overwritten = mf.run_sql(ctx.insert("x", 99.0)).sort_values("id")
    assert overwritten["x"].tolist() == [99.0, 99.0]

    weighted = mf.run_sql(ctx.insert("weight", [0.5, 1.5])).sort_values("id")
    assert weighted["weight"].tolist() == [0.5, 1.5]
    assert mf.list_tables() == tables_before

    original = mf.run_sql(ctx.head()).sort_values("id")
    assert list(original.columns) == ["id", "grp", "x"]
    assert original["grp"].tolist() == ["a", "b"]


def test_update_roundtrip(builder_env):
    mf, _ = builder_env
    left = mf.DataFrame(
        {"id": [1, 2, 3], "grp": ["a", "b", "c"], "x": [10.0, 20.0, 30.0]},
        filename="sqlbuilder_update_left",
    )
    updates = mf.DataFrame(
        {"id": [2, 3], "x": [200.0, None], "y": [2.0, 3.0]},
        filename="sqlbuilder_update_right",
    )
    table, schema = asyncio.run(updates._get_active_context())

    updated = mf.run_sql(
        left.update(on="id", other_table=table, other_schema=schema)
    ).sort_values("id")
    assert updated["x"].tolist() == [10.0, 200.0, 30.0]
    assert list(updated.columns) == ["id", "grp", "x"]

    original = mf.run_sql(left.head()).sort_values("id")
    assert original["x"].tolist() == [10.0, 20.0, 30.0]
