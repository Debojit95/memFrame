import asyncio

import pandas as pd
import pytest

from memframe.core.analytix.arithmetic import DuckDBArithmeticOps
from memframe.client import MemFrame
from memframe.wrappers.analytix.arithmetic import ArithmeticWrapper


@pytest.fixture
def arithmetic_context():
    memframe = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
    renderer="pandas")
    asyncio.run(memframe.aconnect())
    try:
        yield memframe.upload_df(
            pd.DataFrame({"value": [1.0, 2.0, 3.0]}),
            filename="arithmetic_response",
        )
    finally:
        asyncio.run(memframe.aclose())


def test_arithmetic_success_returns_dataframe_result(arithmetic_context):
    response = ArithmeticWrapper(arithmetic_context).add("value", 2)

    assert response["is_error"] is False
    assert response["error_message"] is None
    assert isinstance(response["result"].to_pandas(), pd.DataFrame)
    assert len(response["generated_cols"]) == 1
    assert response["generated_cols"][0].startswith("value_add")
    assert response["new_table"]
    assert response["expression"]


def test_arithmetic_assignment_uses_target_name(arithmetic_context):
    arithmetic_context["adjusted"] = arithmetic_context.add("value", 2)
    frame = arithmetic_context.head(10)

    assert frame["adjusted"].tolist() == [3.0, 4.0, 5.0]
    assert not [c for c in frame.columns if c.startswith("value_add")]


def test_float_scalar_auto_name_is_a_valid_identifier(arithmetic_context):
    response = ArithmeticWrapper(arithmetic_context).add("value", 1.5)
    generated = response["generated_cols"][0]

    assert response["is_error"] is False
    assert "." not in generated
    assert generated in arithmetic_context.columns


def test_arithmetic_failure_returns_common_error_shape():
    response = asyncio.run(
        DuckDBArithmeticOps(object()).add("table", "schema", "value", 2)
    )

    assert response["is_error"] is True
    assert response["message"] == ""
    assert response["error_message"]
    assert response["result"] is None
    assert response["involved_cols"] == []
    assert response["generated_cols"] == []
