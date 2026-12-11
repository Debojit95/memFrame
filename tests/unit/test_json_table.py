from collections import OrderedDict

import pandas as pd
import pyarrow as pa
import pytest

from memframe.exceptions import ConfigurationError
from memframe.utils.json_table import json_to_arrow, select_arrow_columns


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
    ],
)
def test_json_to_arrow_accepts_shapes(payload):
    assert json_to_arrow(payload).to_pydict() == _expected()


def test_ordered_dict_order_is_preserved():
    payload = OrderedDict(
        [
            ("Name", OrderedDict([(0, "Alice"), (1, "Bob")])),
            ("Age", OrderedDict([(0, 24), (1, 27)])),
        ]
    )
    table = json_to_arrow(payload)
    assert table.column_names == ["Name", "Age"]
    assert table.to_pydict() == {"Name": ["Alice", "Bob"], "Age": [24, 27]}


def test_column_order_is_preserved():
    table = json_to_arrow({"b": [2], "a": [1]})
    assert table.column_names == ["b", "a"]


def test_columns_option_selects_orders_and_pads_missing():
    table = json_to_arrow({"a": [1], "b": [2]}, columns=["c", "a"])
    assert table.column_names == ["c", "a"]
    assert table.to_pydict() == {"c": [None], "a": [1]}


def test_missing_record_keys_become_nulls():
    table = json_to_arrow([{"a": 1}, {"b": 2}])
    assert table.to_pydict() == {"a": [1, None], "b": [None, 2]}


def test_nested_cells_are_stringified():
    table = json_to_arrow({"meta": [{"x": 1}, [1, 2]]})
    values = table.to_pydict()["meta"]
    assert values[0] == '{"x": 1}'
    assert values[1] == "[1, 2]"


def test_mixed_types_fall_back_to_string():
    table = json_to_arrow({"a": [1, "two", None]})
    assert table.to_pydict() == {"a": ["1", "two", None]}


def test_select_arrow_columns_pads_missing():
    table = pa.table({"a": [1, 2]})
    out = select_arrow_columns(table, ["b", "a"])
    assert out.column_names == ["b", "a"]
    assert out.to_pydict() == {"b": [None, None], "a": [1, 2]}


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
        {"a": {"x": 1}, "b": [2]},
    ],
)
def test_invalid_shapes_raise(payload):
    with pytest.raises(ConfigurationError):
        json_to_arrow(payload)


def test_empty_split_table_raises():
    with pytest.raises(ConfigurationError):
        json_to_arrow({"columns": [], "data": []})


def test_empty_column_values_raise():
    with pytest.raises(ConfigurationError):
        json_to_arrow({"a": []})


def test_uneven_column_values_raise():
    with pytest.raises(ConfigurationError):
        json_to_arrow({"a": [1], "b": [2, 3]})
