import asyncio

import pandas as pd
import pytest

from memframe.client import MemFrame
from memframe.exceptions import OperationError
from memframe.wrappers.analytix.transform import TransformWrapper


@pytest.fixture
def transform_context():
    memframe = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
    renderer="pandas")
    asyncio.run(memframe.aconnect())
    try:
        yield memframe.upload_df(
            pd.DataFrame(
                {
                    "age": [20.0, 30.0, 40.0, 50.0],
                    "city": ["a", "b", "a", "c"],
                    "target": [0, 1, 0, 1],
                    "ts": pd.to_datetime(
                        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
                    ),
                }
            ),
            filename="transform_response",
        )
    finally:
        asyncio.run(memframe.aclose())


def test_scale_success_returns_canonical_envelope(transform_context):
    response = TransformWrapper(transform_context).scale("age")

    assert response["is_error"] is False
    assert response["error_message"] is None
    assert response["involved_cols"] == ["age"]
    assert response["generated_cols"] == ["transformed_age_standardized"]
    assert isinstance(response["result"].to_pandas(), pd.DataFrame)
    assert response["new_table"]


def test_onehot_success_returns_generated_cols(transform_context):
    response = TransformWrapper(transform_context).onehot("city", max_categories=2)

    assert response["is_error"] is False
    assert response["involved_cols"] == ["city"]
    assert len(response["generated_cols"]) == 2
    assert isinstance(response["result"].to_pandas(), pd.DataFrame)
    assert response["new_table"]


def test_unknown_strategy_error_has_result_key(transform_context):
    response = TransformWrapper(transform_context).bin("age", bins=2, strategy="bogus")

    assert response["is_error"] is True
    assert response["error_message"] == "Unknown binning strategy: bogus"
    assert response["involved_cols"] == ["age"]
    assert response["result"] is None


def test_robust_scale_returns_canonical(transform_context):
    response = TransformWrapper(transform_context).robust_scale("age")
    assert response["is_error"] is False
    assert response["generated_cols"] == ["transformed_age_robust"]
    assert isinstance(response["result"].to_pandas(), pd.DataFrame)


def test_maxabs_scale_range(transform_context):
    response = TransformWrapper(transform_context).maxabs_scale("age")
    assert response["is_error"] is False
    assert response["generated_cols"] == ["transformed_age_maxabs"]
    assert isinstance(response["result"].to_pandas(), pd.DataFrame)


def test_normalize_sign(transform_context):
    response = TransformWrapper(transform_context).normalize("age")
    assert response["is_error"] is False
    assert response["generated_cols"] == ["transformed_age_normalized"]
    assert isinstance(response["result"].to_pandas(), pd.DataFrame)


def test_log_transform_null_on_nonpositive(transform_context):
    response = TransformWrapper(transform_context).log_transform("age", base="e", epsilon=0)
    assert response["is_error"] is False
    assert response["generated_cols"] == ["transformed_age_log"]
    assert isinstance(response["result"].to_pandas(), pd.DataFrame)


def test_quantile_transform_returns_canonical(transform_context):
    response = TransformWrapper(transform_context).quantile_transform("age")
    assert response["is_error"] is False
    assert response["generated_cols"] == ["transformed_age_quantile"]
    assert isinstance(response["result"].to_pandas(), pd.DataFrame)


def test_power_transform_returns_canonical(transform_context):
    response = TransformWrapper(transform_context).power_transform("age")
    assert response["is_error"] is False
    assert response["generated_cols"] == ["transformed_age_power"]
    assert isinstance(response["result"].to_pandas(), pd.DataFrame)


def test_ordinal_encode_returns_canonical(transform_context):
    response = TransformWrapper(transform_context).ordinal_encode("city")
    assert response["is_error"] is False
    assert response["generated_cols"] == ["transformed_city_ordinal"]
    assert isinstance(response["result"].to_pandas(), pd.DataFrame)


def test_context_exposes_transform_methods(transform_context):
    for name in ("scale", "minmax", "bin", "onehot", "binarize", "robust_scale", "maxabs_scale", "normalize", "log_transform", "quantile_transform", "power_transform", "ordinal_encode"):
        assert hasattr(transform_context, name), name


@pytest.mark.parametrize(
    ("name", "run"),
    [
        ("scale", lambda c: c.scale("age")),
        ("minmax", lambda c: c.minmax("age")),
        ("bin", lambda c: c.bin("age", bins=2)),
        ("interact", lambda c: c.interact("age", "target")),
        ("label_encode", lambda c: c.label_encode("city")),
        ("frequency_encode", lambda c: c.frequency_encode("city")),
        ("target_encode", lambda c: c.target_encode("city", "target")),
        ("ordinal_encode", lambda c: c.ordinal_encode("city")),
        ("binarize", lambda c: c.binarize("age", value=30)),
        ("robust_scale", lambda c: c.robust_scale("age")),
        ("maxabs_scale", lambda c: c.maxabs_scale("age")),
        ("normalize", lambda c: c.normalize("age")),
        ("log_transform", lambda c: c.log_transform("age", epsilon=1)),
        ("quantile_transform", lambda c: c.quantile_transform("age")),
        ("power_transform", lambda c: c.power_transform("age")),
        ("cut", lambda c: c.cut("age", bins=2)),
        ("qcut", lambda c: c.qcut("age", bins=2)),
        ("map", lambda c: c.map("age * 2", columns=["age"])),
    ],
)
def test_single_column_transform_assignment(transform_context, name, run):
    transform_context["out"] = run(transform_context)
    frame = transform_context.head(10)

    assert "out" in frame.columns, name
    assert not [
        c for c in frame.columns if c.startswith(("transformed_", "mapped_"))
    ], name


def test_multi_column_transform_assignment_rolls_back(transform_context):
    before = set(transform_context.head(10).columns)
    cases = [
        lambda c: c.onehot("city", max_categories=2),
        lambda c: c.get_dummies("city"),
        lambda c: c.poly("age", degree=3),
        lambda c: c.cyclical_encode("ts", features=["hour"]),
        lambda c: c.map("age * 2", columns=["age", "target"]),
    ]

    for run in cases:
        with pytest.raises(
            OperationError, match="active dataset|exactly one column"
        ):
            transform_context["out"] = run(transform_context)
        assert set(transform_context.head(10).columns) == before
