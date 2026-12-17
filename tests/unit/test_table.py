import pandas as pd
import pytest

from memframe.core.table import TableData


def test_table_data_from_records_and_columns():
    table = TableData.from_records(
        [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}],
        columns=["a", "b"],
    )
    assert table.columns == ("a", "b")
    assert table.shape == (2, 2)
    assert table.rows == ((1, "x"), (2, "y"))
    assert table.column("a") == [1, 2]

    columns = TableData.from_columns({"a": [1, 2], "b": [3, 4]})
    assert columns.columns == ("a", "b")
    assert columns.rows == ((1, 3), (2, 4))


def test_table_data_empty_head_tail_select_drop():
    table = TableData.from_records([{"a": i, "b": i * 2} for i in range(5)])
    assert len(table) == 5
    assert table.head(2).rows == ((0, 0), (1, 2))
    assert table.tail(2).rows == ((3, 6), (4, 8))
    assert table.select(["b"]).columns == ("b",)
    assert table.drop_columns(["a"]).columns == ("b",)
    assert table.drop_columns(["missing"]) is table

    empty = TableData.empty_table(["a", "b"])
    assert empty.shape == (0, 2)
    assert empty.columns == ("a", "b")


def test_table_data_index_and_pandas_roundtrip():
    df = pd.DataFrame(
        {"a": [1, 2], "b": ["x", "y"]},
        index=pd.Index([10, 20], name="row"),
    )
    table = TableData.from_pandas(df)
    assert table.index == ((10,), (20,))
    assert table.index_names == ("row",)
    assert table.shape == (2, 2)

    out = table.to_pandas()
    assert isinstance(out, pd.DataFrame)
    assert out.equals(df)


def test_table_data_multiindex_roundtrip():
    index = pd.MultiIndex.from_tuples(
        [("g1", 1), ("g2", 2)], names=["group", "id"]
    )
    df = pd.DataFrame({"value": [3, 4]}, index=index)
    table = TableData.from_pandas(df)
    assert table.index == (("g1", 1), ("g2", 2))
    assert table.index_names == ("group", "id")
    assert table.to_pandas().equals(df)


def test_table_data_arrow_and_polars_roundtrip():
    import polars as pl

    table = TableData.from_records([{"a": 1, "b": "x"}])
    assert table.to_arrow().num_rows == 1
    assert isinstance(table.to_polars(), pl.DataFrame)
    assert table.to_polars().to_dict(as_series=False) == {"a": [1], "b": ["x"]}


def test_table_data_mixed_values_fall_back_to_text():
    table = TableData.from_records([{"a": 1}, {"a": "x"}])
    assert table.column("a") == ["1", "x"]


def test_table_data_rejects_bad_inputs():
    with pytest.raises(TypeError):
        TableData.from_columns([1, 2])
    with pytest.raises(ValueError):
        TableData.from_records([(1, 2)], columns=["a"])
    with pytest.raises(ValueError):
        TableData.from_columns(["a"], [[1, 2], [1]])
