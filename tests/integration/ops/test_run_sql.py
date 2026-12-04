if __name__ == "__main__":
    from _bootstrap import direct

    direct(__file__)

import pandas as pd
import pytest

from memframe.exceptions import OperationError


def _ctx(connected_memframe):
    return connected_memframe.upload_df(
        pd.DataFrame(
            {
                "id": [1, 2, 3],
                "name": ["a", "b", "c"],
                "score": [10, 20, 30],
            }
        ),
        filename="run_sql_integration",
    )


def test_run_sql_shapes(connected_memframe, backend_config):
    ctx = _ctx(connected_memframe)
    try:
        assert ctx.run_sql("SELECT count(*) FROM {table}") == 3
        assert ctx.run_sql("SELECT id FROM {table} ORDER BY id") == [1, 2, 3]
        frame = ctx.run_sql("SELECT id, name FROM {table} ORDER BY id")
        assert list(frame.columns) == ["id", "name"]
        assert list(frame["id"]) == [1, 2, 3]
        assert ctx.run_sql("SELECT id FROM {table} WHERE 1 = 0").empty
        assert (
            ctx.run_sql(
                "SELECT id FROM {table} WHERE 1 = 0", shape="list"
            )
            == []
        )
    finally:
        connected_memframe.delete_table(filename="run_sql_integration")


def test_run_sql_params(connected_memframe, backend_config):
    ctx = _ctx(connected_memframe)
    placeholder = "$1" if backend_config["backend"] == "postgres" else "?"
    try:
        result = ctx.run_sql(
            f"SELECT name FROM {{table}} WHERE id = {placeholder}",
            params=(2,),
        )
        assert result == "b"
    finally:
        connected_memframe.delete_table(filename="run_sql_integration")


def test_run_sql_write_guard(connected_memframe, backend_config):
    ctx = _ctx(connected_memframe)
    try:
        with pytest.raises(OperationError, match="allow_write"):
            ctx.run_sql("DELETE FROM {table}")
    finally:
        connected_memframe.delete_table(filename="run_sql_integration")


def test_run_sql_write(connected_memframe, backend_config):
    ctx = _ctx(connected_memframe)
    backend = backend_config["backend"]
    try:
        if backend == "clickhouse":
            sql = (
                "ALTER TABLE {table} DELETE WHERE id = 1 "
                "SETTINGS mutations_sync = 1"
            )
        else:
            sql = "DELETE FROM {table} WHERE id = 1"
        ctx.run_sql(sql, allow_write=True)
        assert ctx.run_sql("SELECT count(*) FROM {table}") == 2
    finally:
        connected_memframe.delete_table(filename="run_sql_integration")


def test_run_sql_table_literal_untouched(connected_memframe, backend_config):
    ctx = _ctx(connected_memframe)
    try:
        assert ctx.run_sql("SELECT '{table}' AS s") == "{table}"
    finally:
        connected_memframe.delete_table(filename="run_sql_integration")


def test_root_run_sql(connected_memframe, backend_config):
    assert connected_memframe.run_sql("SELECT 1") == 1


def test_root_rejects_table_placeholder(connected_memframe, backend_config):
    with pytest.raises(OperationError, match="does not bind"):
        connected_memframe.run_sql("SELECT count(*) FROM {table}")
