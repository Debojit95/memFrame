"""Builder-mode compilation and chaining leave source tables untouched."""

import pytest

from memframe.exceptions import OperationError


def test_compilation_and_chaining_do_not_mutate_source(builder_env):
    mf, _ = builder_env
    ctx = mf.DataFrame(
        {"id": [1, 2, 3], "grp": ["a", "b", "a"], "x": [10.0, 20.0, 30.0]},
        filename="sqlbuilder_side_effects",
    )
    tables_before = mf.list_tables()
    before = mf.run_sql(ctx.head()).sort_values("id").reset_index(drop=True)

    statements = [
        ctx.head(2),
        ctx.filter("x >= 20"),
        ctx.sort_values("x", ascending=False),
        ctx.scale("x"),
        ctx.bin("x", bins=2),
        ctx.ordinal_encode("grp"),
        ctx.map("x * 2", columns=["x"]),
        ctx.poly("x", degree=2),
        ctx.groupby("grp").mean("x"),
        ctx.describe(),
        ctx.info(),
        ctx.null_analysis(),
        ctx.rename({"grp": "group"}),
        ctx.astype(dtype_map={"x": "int", "id": "str"}),
        ctx.insert("flag", 1),
        ctx.insert("weight", [0.5, 1.5, 2.5]),
        ctx.chain().filter("x >= 20").assign("double", "mul", "x", 2).head(2).run(),
    ]
    assert all(isinstance(sql, str) and "SELECT" in sql for sql in statements)
    assert mf.list_tables() == tables_before

    after = mf.run_sql(ctx.head()).sort_values("id").reset_index(drop=True)
    assert list(after.columns) == list(before.columns)
    assert after.to_dict("list") == before.to_dict("list")

    with pytest.raises(OperationError, match="sql_builder"):
        ctx["new_col"] = [1, 2, 3]
    after_assignment = mf.run_sql(ctx.head()).sort_values("id").reset_index(drop=True)
    assert after_assignment.to_dict("list") == before.to_dict("list")
