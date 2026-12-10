from collections import OrderedDict

import pandas as pd
import pytest

from memframe.exceptions import ConfigurationError
from memframe.utils.json_table import normalize_json_table


def _expected():
    return {
        "Name": ["Alice", "Bob", "Charlie", "David"],
        "Age": [24, 27, 22, 32],
        "City": ["New York", "Los Angeles", "Chicago", "Houston"],
    }


@pytest.mark.parametrize(
    "payload",
    [
        {
            "Name": {0: "Alice", 1: "Bob", 2: "Charlie", 3: "David"},
            "Age": {0: 24, 1: 27, 2: 22, 3: 32},
            "City": {0: "New York", 1: "Los Angeles", 2: "Chicago", 3: "Houston"},
        },
        {
            "Name": ["Alice", "Bob", "Charlie", "David"],
            "Age": [24, 27, 22, 32],
            "City": ["New York", "Los Angeles", "Chicago", "Houston"],
        },
        {
            "columns": ["Name", "Age", "City"],
            "data": [
                ["Alice", 24, "New York"],
                ["Bob", 27, "Los Angeles"],
                ["Charlie", 22, "Chicago"],
                ["David", 32, "Houston"],
            ],
        },
        [
            {"Name": "Alice", "Age": 24, "City": "New York"},
            {"Name": "Bob", "Age": 27, "City": "Los Angeles"},
            {"Name": "Charlie", "Age": 22, "City": "Chicago"},
            {"Name": "David", "Age": 32, "City": "Houston"},
        ],
        OrderedDict(
            [
                ("Name", OrderedDict([(0, "Alice"), (1, "Bob")])),
                ("Age", OrderedDict([(0, 24), (1, 27)])),
            ]
        ),
    ],
)
def test_normalize_accepts_json_shapes(payload):
    df = normalize_json_table(payload)
    if isinstance(payload, OrderedDict):
        assert df.to_dict("list") == {"Name": ["Alice", "Bob"], "Age": [24, 27]}
    else:
        assert df.to_dict("list") == _expected()


def test_column_order_is_preserved():
    df = normalize_json_table({"b": [2], "a": [1]})
    assert list(df.columns) == ["b", "a"]


def test_pandas_dataframe_passes_through():
    frame = pd.DataFrame({"a": [1, 2]})
    assert normalize_json_table(frame) is frame


def test_polars_dataframe_converts_to_pandas():
    pl = pytest.importorskip("polars")
    assert normalize_json_table(pl.DataFrame({"a": [1, 2]})).to_dict("list") == {
        "a": [1, 2]
    }


def test_columns_option_selects_and_orders():
    df = normalize_json_table({"a": [1], "b": [2], "c": [3]}, columns=["c", "a"])
    assert list(df.columns) == ["c", "a"]


def test_dtype_and_copy_options():
    df = normalize_json_table({"a": [1, 2]}, dtype="float64", copy=True)
    assert df["a"].tolist() == [1.0, 2.0]


@pytest.mark.parametrize(
    "payload",
    [
        None,
        42,
        "not a table",
        {},
        [],
        pd.DataFrame(),
        [[1, 2], [3, 4]],
        [{"a": 1}, ["not", "a", "record"]],
        {"columns": ["a", "b"], "data": [[1]]},
        {"a": 1},
    ],
)
def test_invalid_shapes_raise(payload):
    with pytest.raises(ConfigurationError):
        normalize_json_table(payload)


def test_empty_split_table_raises():
    with pytest.raises(ConfigurationError):
        normalize_json_table({"columns": [], "data": []})


def test_empty_column_values_raise():
    with pytest.raises(ConfigurationError):
        normalize_json_table({"a": []})
