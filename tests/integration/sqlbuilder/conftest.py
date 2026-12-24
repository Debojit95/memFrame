"""Integration roundtrips for compiled analytics SQL."""

import pytest

from memframe import MemFrame


@pytest.fixture
def builder_env():
    mf = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
        renderer="pandas",
        sql_builder=True,
    )
    mf.connect()
    try:
        ctx = mf.DataFrame(
            {
                "id": [1, 2, 3, 4, 5],
                "grp": ["a", "b", "a", "b", "O'Brien"],
                "x": [10.0, 20.0, 30.0, 40.0, 50.0],
            },
            filename="sqlbuilder_sales",
        )
        yield mf, ctx
    finally:
        mf.close()
