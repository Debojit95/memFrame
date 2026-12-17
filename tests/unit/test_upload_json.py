import asyncio
from collections import OrderedDict

import pandas as pd
import pytest

from memframe.client import MemFrame
from memframe.db_manager.context import ContextManager
from memframe.exceptions import ConfigurationError


@pytest.fixture
def mf():
    instance = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
    renderer="pandas")
    asyncio.run(instance.aconnect())
    try:
        yield instance
    finally:
        asyncio.run(instance.aclose())


def _expected():
    return {
        "Name": ["Alice", "Bob", "Charlie", "David"],
        "Age": [24, 27, 22, 32],
        "City": ["New York", "Los Angeles", "Chicago", "Houston"],
    }


SHAPES = [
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
]


@pytest.mark.parametrize("payload", SHAPES)
def test_upload_json_shapes_round_trip(mf, payload):
    ctx = mf.upload_json(payload, filename="json_table")
    assert isinstance(ctx, ContextManager)
    out = ctx.head(n=10).sort_values("Name").reset_index(drop=True)
    assert out.to_dict("list") == _expected()


def test_upload_json_accepts_ordered_dict(mf):
    payload = OrderedDict(
        [
            ("Name", OrderedDict([(0, "Alice"), (1, "Bob")])),
            ("Age", OrderedDict([(0, 24), (1, 27)])),
        ]
    )
    ctx = mf.upload_json(payload)
    assert ctx.head(n=10).to_dict("list") == {
        "Name": ["Alice", "Bob"],
        "Age": [24, 27],
    }


def test_aupload_json_async(mf):
    async def run():
        ctx = await mf.aupload_json({"a": [1, 2]}, filename="async_json")
        return ctx.head(n=10)["a"].tolist()

    assert asyncio.run(run()) == [1, 2]


def test_upload_json_columns_and_dtypes(mf):
    ctx = mf.upload_json(
        {"Name": ["Alice"], "Age": [24], "City": ["New York"]},
        columns=["Age", "Name"],
        dtypes={"Age": "BIGINT"},
    )
    assert list(ctx.columns) == ["Age", "Name"]
    assert ctx.dtypes["Age"] == "BIGINT"


def test_upload_json_dtype_override(mf):
    ctx = mf.upload_json({"id": [1, 2]}, dtypes={"id": "BIGINT"})
    assert ctx.dtypes["id"] == "BIGINT"


@pytest.mark.parametrize(
    "payload",
    [
        None,
        42,
        "not a table",
        [],
        [[1, 2], [3, 4]],
        {"columns": ["a", "b"], "data": [[1]]},
    ],
)
def test_upload_json_invalid_payloads(mf, payload):
    with pytest.raises(ConfigurationError):
        mf.upload_json(payload)


def test_dataframe_uses_json_shapes(mf):
    records = mf.DataFrame([{"a": 1, "b": "x"}, {"a": 2, "b": "y"}])
    assert records.head(n=10)["a"].tolist() == [1, 2]

    split = mf.DataFrame({"columns": ["a", "b"], "data": [[1, "x"], [2, "y"]]})
    assert split.head(n=10)["b"].tolist() == ["x", "y"]

    labelled = mf.DataFrame(
        {"a": {0: 1, 1: 2}, "b": {0: "x", 1: "y"}}
    )
    assert labelled.head(n=10)["b"].tolist() == ["x", "y"]


def test_dataframe_still_rejects_list_of_lists(mf):
    with pytest.raises(ConfigurationError):
        mf.DataFrame([[1, 2], [3, 4]])


def test_dataframe_snapshots_polars_context():
    instance = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
        renderer="polars",
    )
    asyncio.run(instance.aconnect())
    try:
        source = instance.upload_df(pd.DataFrame({"a": [1, 2]}), filename="src")
        copied = instance.DataFrame(source)
        assert copied.head(n=10).to_pandas()["a"].tolist() == [1, 2]
    finally:
        asyncio.run(instance.aclose())


def test_upload_json_dict_skips_pandas_path(mf, monkeypatch):
    from memframe.core.ingestion.upload.strategies.df import DfUploadStrategy

    def boom(*args, **kwargs):
        raise AssertionError("dict upload must not use the pandas path")

    monkeypatch.setattr(DfUploadStrategy, "upload", boom)
    ctx = mf.upload_json({"a": [1, 2]})
    assert ctx.head(n=10)["a"].tolist() == [1, 2]


def test_memframe_data_dict_skips_pandas_path(mf, monkeypatch):
    from memframe.core.ingestion.upload.strategies.df import DfUploadStrategy

    def boom(*args, **kwargs):
        raise AssertionError("dict upload must not use the pandas path")

    monkeypatch.setattr(DfUploadStrategy, "upload", boom)
    ctx = mf.memFrame(data={"a": [1, 2]})
    assert ctx.head(n=10)["a"].tolist() == [1, 2]


def test_context_snapshot_is_server_side(mf, monkeypatch):
    from memframe.wrappers.analytix.inspection import TableOpsWrapper

    source = mf.upload_df(pd.DataFrame({"a": [1, 2]}), filename="snapshot_src")

    def boom(*args, **kwargs):
        raise AssertionError("context snapshot must not fetch the full table")

    monkeypatch.setattr(TableOpsWrapper, "afull_table", boom)
    copied = mf.DataFrame(source, columns=["a"], dtype="float64")
    assert copied._data_id != source._data_id
    assert copied.head(n=10)["a"].tolist() == [1.0, 2.0]

