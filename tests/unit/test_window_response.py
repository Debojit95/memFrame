import asyncio

import pandas as pd
import pytest

from memframe.exceptions import OperationError
from memframe.client import MemFrame
from memframe.wrappers.analytix.window import WindowWrapper


@pytest.fixture
def window_context():
    memframe = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
    renderer="pandas")
    asyncio.run(memframe.aconnect())
    try:
        yield memframe.upload_df(
            pd.DataFrame(
                {
                    "sales": [10.0, 20.0, 30.0, 40.0, 50.0],
                    "day": [1, 2, 3, 4, 5],
                    "ts": pd.date_range("2024-01-01", periods=5, freq="D"),
                    "cat": ["a", "b", "c", "d", "e"],
                }
            ),
            filename="window_response",
        )
    finally:
        asyncio.run(memframe.aclose())


def test_rolling_sum_values(window_context):
    response = WindowWrapper(window_context).rolling(
        column="sales", window=3, func="sum", order_by="day", min_periods=1
    )

    assert response["is_error"] is False
    assert isinstance(response["result"].to_pandas(), pd.DataFrame)
    assert response["new_column"] == "sales_rolling_sum_w3"
    assert list(response["result"].to_pandas()["sales_rolling_sum_w3"]) == [
        10.0,
        30.0,
        60.0,
        90.0,
        120.0,
    ]


def test_window_assignment_direct(window_context):
    window_context["roll_sum"] = window_context.rolling(
        column="sales", window=3, func="sum", order_by="day", min_periods=1
    )
    frame = window_context.head(10)

    assert frame["roll_sum"].tolist() == [10.0, 30.0, 60.0, 90.0, 120.0]
    assert "sales_rolling_sum_w3" not in frame.columns


def test_window_builder_assignment(window_context):
    window_context["roll_mean"] = (
        window_context.rolling(column="sales", window=2, min_periods=1)
        .mean(order_by="day")
    )
    frame = window_context.head(10)

    assert frame["roll_mean"].tolist() == [10.0, 15.0, 25.0, 35.0, 45.0]
    assert "sales_rolling_mean_w2" not in frame.columns


def test_rolling_mean_values(window_context):
    response = WindowWrapper(window_context).rolling(
        column="sales", window=2, func="mean", order_by="day", min_periods=1
    )

    assert response["is_error"] is False
    assert list(response["result"].to_pandas()["sales_rolling_mean_w2"]) == [
        10.0,
        15.0,
        25.0,
        35.0,
        45.0,
    ]


def test_rolling_categorical_mean_raises_with_supported_funcs(window_context):
    with pytest.raises(OperationError, match="Supported:"):
        window_context.rolling(
            column="cat", window=3, func="mean", order_by="day"
        )


def test_expanding_categorical_mean_raises(window_context):
    with pytest.raises(OperationError, match="Supported:"):
        window_context.expanding(
            column="cat", func="mean", order_by="day"
        )


def test_rolling_multi_func_chains_single_table(window_context):
    response = WindowWrapper(window_context).rolling(
        column="sales", window=3, func=["sum", "mean"], order_by="day",
        min_periods=1,
    )

    assert response["is_error"] is False
    assert response["new_columns"] == [
        "sales_rolling_sum_w3",
        "sales_rolling_mean_w3",
    ]
    assert response["successful_funcs"] == ["sum", "mean"]
    assert response["new_table"]
    assert list(response["result"].to_pandas()["sales_rolling_sum_w3"]) == [
        10.0,
        30.0,
        60.0,
        90.0,
        120.0,
    ]


def test_rolling_unknown_func_is_canonical_error(window_context):
    response = WindowWrapper(window_context).rolling(
        column="sales", window=3, func="frobnicate", order_by="day"
    )

    assert response["is_error"] is True
    assert response["error_message"]
    assert response.get("result") is None


def test_rolling_sum_on_string_col_unsupported_for_dtype(window_context):
    response = WindowWrapper(window_context).rolling(
        column="cat", window=3, func="sum", order_by="day"
    )

    assert response["is_error"] is True
    assert "categorical" in response["error_message"]


def test_rolling_min_on_datetime_col(window_context):
    response = WindowWrapper(window_context).rolling(
        column="ts", window=2, func="min", order_by="day", min_periods=1
    )

    assert response["is_error"] is False
    dates = list(pd.date_range("2024-01-01", periods=5, freq="D"))
    assert list(response["result"].to_pandas()["ts_rolling_min_w2"]) == [
        dates[0],
        dates[0],
        dates[1],
        dates[2],
        dates[3],
    ]


def test_expanding_sum_values(window_context):
    response = WindowWrapper(window_context).expanding(
        column="sales", func="sum", order_by="day"
    )

    assert response["is_error"] is False
    assert isinstance(response["result"].to_pandas(), pd.DataFrame)
    assert list(response["result"].to_pandas()["sales_expanding_sum"]) == [
        10.0,
        30.0,
        60.0,
        100.0,
        150.0,
    ]


def test_ewm_mean_on_numeric_col(window_context):
    response = WindowWrapper(window_context).ewm(
        column="sales", span=2, func="mean", order_by="day"
    )

    assert response["is_error"] is False
    assert isinstance(response["result"].to_pandas(), pd.DataFrame)
    assert len(response["result"].to_pandas()) == 5


def test_ewm_on_string_col_rejected(window_context):
    response = WindowWrapper(window_context).ewm(
        column="cat", span=2, func="mean", order_by="day"
    )

    assert response["is_error"] is True
    assert "numeric" in response["error_message"]


def test_fluent_builder_rolling_mean(window_context):
    response = (
        WindowWrapper(window_context)
        .on("sales")
        .rolling(2, min_periods=1)
        .mean(order_by="day")
    )

    assert response["is_error"] is False
    assert response["new_column"] == "sales_rolling_mean_w2"
    assert list(response["result"].to_pandas()["sales_rolling_mean_w2"]) == [
        10.0,
        15.0,
        25.0,
        35.0,
        45.0,
    ]


def test_rolling_default_min_periods_is_window(window_context):
    response = WindowWrapper(window_context).rolling(
        column="sales", window=3, func="mean", order_by="day"
    )

    assert response["is_error"] is False
    values = response["result"].to_pandas()["sales_rolling_mean_w3"]
    assert values.iloc[0] != values.iloc[0]  # NaN
    assert values.iloc[1] != values.iloc[1]  # NaN
    assert list(values.iloc[2:]) == [20.0, 30.0, 40.0]


def test_rolling_min_periods_above_window_is_rejected(window_context):
    response = WindowWrapper(window_context).rolling(
        column="sales", window=2, func="mean", order_by="day", min_periods=3
    )

    assert response["is_error"] is True
    assert "min_periods" in response["failed_funcs"]["mean"]
