import asyncio

import pandas as pd
import pytest

from memframe.client import MemFrame
from memframe.exceptions import OperationError
from memframe.wrappers.analytix.groupby_stats import GroupByStatsWrapper


@pytest.fixture
def groupby_context():
    memframe = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
    renderer="pandas")
    asyncio.run(memframe.aconnect())
    try:
        yield memframe.upload_df(
            pd.DataFrame(
                {
                    "region": ["a", "a", "b", "b"],
                    "sales": [10, 20, 30, 40],
                    "ts": pd.to_datetime(
                        ["2024-01-01", "2024-01-03", "2024-01-01", "2024-01-02"]
                    ),
                }
            ),
            filename="groupby_stats_response",
        )
    finally:
        asyncio.run(memframe.aclose())


def test_groupby_stats_map_feature_assignment(groupby_context):
    groupby_context["x_sum"] = groupby_context.groupby("region").sum(
        "sales", map_feature=True
    )
    frame = groupby_context.head(10)

    assert "x_sum" in frame.columns
    assert "sales_sum" not in frame.columns


def test_groupby_stats_without_map_feature_is_not_assignable(groupby_context):
    with pytest.raises(OperationError):
        groupby_context["x"] = groupby_context.groupby("region").sum("sales")

    assert "x" not in groupby_context.head(10).columns


def test_groupby_stats_multi_agg_assignment_is_rejected(groupby_context):
    with pytest.raises(OperationError):
        groupby_context["x"] = groupby_context.groupby("region").agg(
            {"sales": ["sum", "mean"]}, map_feature=True
        )

    frame = groupby_context.head(10)
    assert "x" not in frame.columns
    assert "sales_sum" not in frame.columns
    assert "sales_mean" not in frame.columns


def test_agg_multi_stat_returns_envelope_with_values(groupby_context):
    response = GroupByStatsWrapper(groupby_context).agg(
        group_cols=["region"], agg_dict={"sales": ["sum", "mean"]}
    )

    assert response["is_error"] is False
    assert response["error_message"] is None
    assert isinstance(response["result"].to_pandas(), pd.DataFrame)
    assert response["new_columns"] == ["sales_sum", "sales_mean"]
    assert response["new_table"] is None
    assert response["cache_kind"] == "actual"
    assert dict(
        zip(response["result"].to_pandas()["region"], response["result"].to_pandas()["sales_sum"])
    ) == {"a": 30, "b": 70}
    assert dict(
        zip(response["result"].to_pandas()["region"], response["result"].to_pandas()["sales_mean"])
    ) == {"a": 15.0, "b": 35.0}


def test_aagg_with_string_group_col(groupby_context):
    response = asyncio.run(
        GroupByStatsWrapper(groupby_context).aagg(
            group_cols="region", agg_dict={"sales": ["max"]}
        )
    )

    assert response["is_error"] is False
    assert response["new_columns"] == ["sales_max"]
    assert list(response["result"].to_pandas()["sales_max"]) == [20, 40]


@pytest.mark.parametrize(
    ("stat", "expected"),
    [
        ("sum", {"a": 30, "b": 70}),
        ("min", {"a": 10, "b": 30}),
        ("max", {"a": 20, "b": 40}),
        ("count", {"a": 2, "b": 2}),
        ("median", {"a": 15.0, "b": 35.0}),
        ("mode", {"a": 10, "b": 30}),
        ("nunique", {"a": 2, "b": 2}),
        ("range", {"a": 10, "b": 10}),
    ],
)
def test_builder_single_stats_exact_values(groupby_context, stat, expected):
    response = GroupByStatsWrapper(groupby_context).groupby("region").agg(
        {"sales": [stat]}
    )

    assert response["is_error"] is False
    assert response["new_columns"] == [f"sales_{stat}"]
    assert response["new_table"] is None
    assert (
        dict(zip(response["result"].to_pandas()["region"], response["result"].to_pandas()[f"sales_{stat}"]))
        == expected
    )


@pytest.mark.parametrize(
    ("stat", "expected"),
    [
        ("mean", {"a": 15.0, "b": 35.0}),
        ("std", {"a": 5.0, "b": 5.0}),
        ("var", {"a": 25.0, "b": 25.0}),
        ("sem", {"a": 3.535534, "b": 3.535534}),
        ("product", {"a": 200.0, "b": 1200.0}),
    ],
)
def test_builder_float_stats_approx_values(groupby_context, stat, expected):
    response = GroupByStatsWrapper(groupby_context).groupby("region").agg(
        {"sales": [stat]}
    )

    assert response["is_error"] is False
    actual = dict(
        zip(response["result"].to_pandas()["region"], response["result"].to_pandas()[f"sales_{stat}"])
    )
    for group, value in expected.items():
        assert actual[group] == pytest.approx(value)


def test_builder_event_rate_shape(groupby_context):
    response = (
        GroupByStatsWrapper(groupby_context).groupby("region").event_rate("ts")
    )

    assert response["is_error"] is False
    assert response["new_columns"] == ["cnt", "event_rate"]
    assert response["new_table"] is None
    assert dict(zip(response["result"].to_pandas()["region"], response["result"].to_pandas()["cnt"])) == {
        "a": 2,
        "b": 2,
    }


def test_groupby_without_columns_raises(groupby_context):
    with pytest.raises(ValueError, match="at least one group-by column"):
        GroupByStatsWrapper(groupby_context).groupby()


def test_agg_missing_column_returns_canonical_error_shape(groupby_context):
    response = GroupByStatsWrapper(groupby_context).agg(
        group_cols=["region"], agg_dict={"missing_col": ["sum"]}
    )

    assert response["is_error"] is True
    assert response["message"] == ""
    assert response["error_message"]
    assert response.get("result") is None


def test_map_feature_adds_columns_to_original(groupby_context):
    wrapper = GroupByStatsWrapper(groupby_context)
    response = wrapper.groupby("region").agg({"sales": ["sum"]}, map_feature=True)

    assert response["is_error"] is False
    assert response["mapped_columns"] == ["sales_sum"]
    assert response["mapped_table"]
    assert dict(
        zip(response["result"].to_pandas()["region"], response["result"].to_pandas()["sales_sum"])
    ) == {"a": 30, "b": 70}

    original = groupby_context.head(n=10)
    assert "sales_sum" in list(original.columns)
    assert dict(zip(original["region"], original["sales_sum"])) == {
        "a": 30,
        "b": 70,
    }


def test_map_feature_identical_rerun_succeeds(groupby_context):
    wrapper = GroupByStatsWrapper(groupby_context)
    first = wrapper.groupby("region").agg({"sales": ["sum"]}, map_feature=True)
    assert first["is_error"] is False

    second = wrapper.groupby("region").agg({"sales": ["sum"]}, map_feature=True)
    assert second["is_error"] is False

    original = groupby_context.head(n=10)
    assert list(original.columns).count("sales_sum") == 1


def test_map_feature_foreign_collision_errors(groupby_context):
    async def _add_foreign_column():
        table, schema = await groupby_context._get_active_context()
        await groupby_context.memframe._backend.execute(
            f'ALTER TABLE {schema}."{table}" ADD COLUMN sales_sum INTEGER'
        )

    asyncio.run(_add_foreign_column())
    response = (
        GroupByStatsWrapper(groupby_context)
        .groupby("region")
        .agg({"sales": ["sum"]}, map_feature=True)
    )

    assert response["is_error"] is True
    assert response["message"] == ""
    assert "already exist" in response["error_message"]
    assert response.get("result") is None


def test_map_feature_direct_agg(groupby_context):
    response = GroupByStatsWrapper(groupby_context).agg(
        group_cols=["region"], agg_dict={"sales": ["mean"]}, map_feature=True
    )

    assert response["is_error"] is False
    assert response["mapped_columns"] == ["sales_mean"]

    original = groupby_context.head(n=10)
    assert dict(zip(original["region"], original["sales_mean"])) == {
        "a": 15.0,
        "b": 35.0,
    }


def test_map_feature_multicolumn_keys(groupby_context):
    response = (
        GroupByStatsWrapper(groupby_context)
        .groupby("region", "ts")
        .agg({"sales": ["sum"]}, map_feature=True)
    )

    assert response["is_error"] is False

    original = groupby_context.head(n=10)
    assert "sales_sum" in list(original.columns)
    # each (region, ts) group holds a single row, so the mapped sum
    # equals the row's own sales regardless of physical row order
    assert sorted(original["sales_sum"]) == [10, 20, 30, 40]
    assert (original["sales_sum"] == original["sales"]).all()


def test_map_feature_second_spec_stacks(groupby_context):
    wrapper = GroupByStatsWrapper(groupby_context)
    assert (
        wrapper.groupby("region").agg({"sales": ["sum"]}, map_feature=True)[
            "is_error"
        ]
        is False
    )
    response = wrapper.groupby("region").agg(
        {"sales": ["mean"]}, map_feature=True
    )
    assert response["is_error"] is False

    original = groupby_context.head(n=10)
    assert dict(zip(original["region"], original["sales_sum"])) == {
        "a": 30,
        "b": 70,
    }
    assert dict(zip(original["region"], original["sales_mean"])) == {
        "a": 15.0,
        "b": 35.0,
    }


def test_builder_sum_map_feature_caches_source_ref(groupby_context):
    mf = groupby_context.memframe
    did = groupby_context._data_id
    wrapper = GroupByStatsWrapper(groupby_context)

    first = wrapper.groupby("region").sum("sales", map_feature=True)
    assert first["cache_kind"] == "ref"
    assert first["new_table"] == f"{did}__base"
    assert len(first["result"].to_pandas()) == len(groupby_context.head(n=10))
    assert "sales_sum" in groupby_context.head(n=10).columns

    second = wrapper.groupby("region").sum("sales", map_feature=True)
    assert second["result_metadata"]["from_cache"] is True
    pd.testing.assert_frame_equal(first["result"].to_pandas(), second["result"].to_pandas())

    row = asyncio.run(mf._backend.fetch_row(
        f"SELECT cache_kind, ref_table, generated_cols "
        f"FROM {mf._backend.cache_registry_table} "
        f"WHERE data_id = {mf._backend.placeholder(1)} "
        "AND operation_type = 'method_call' ORDER BY opidx DESC LIMIT 1",
        did,
    ))
    assert row[0] == "ref"
    assert row[1] == f"{did}__base"
    assert "sales_sum" in row[2]

    orphans = asyncio.run(mf._backend.fetch(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = 'memframe_upload' AND table_name LIKE "
        f"{mf._backend.placeholder(1)}",
        "%__op_%",
    ))
    assert orphans == []


def test_agg_caches_actual_without_intermediate_table(groupby_context):
    mf = groupby_context.memframe
    did = groupby_context._data_id
    wrapper = GroupByStatsWrapper(groupby_context)

    response = wrapper.groupby("region").agg({"sales": ["sum"]})
    assert response["cache_kind"] == "actual"
    assert response["new_table"] is None

    row = asyncio.run(mf._backend.fetch_row(
        f"SELECT cache_kind FROM {mf._backend.cache_registry_table} "
        f"WHERE data_id = {mf._backend.placeholder(1)} "
        "AND operation_type = 'method_call' ORDER BY opidx DESC LIMIT 1",
        did,
    ))
    assert row[0] == "actual"

    orphans = asyncio.run(mf._backend.fetch(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = 'memframe_upload' AND table_name LIKE "
        f"{mf._backend.placeholder(1)}",
        "%__op_%",
    ))
    assert orphans == []

    # A cache hit replays the aggregate payload.
    again = wrapper.groupby("region").agg({"sales": ["sum"]})
    assert again["result"].to_pandas().to_dict("records") == response["result"].to_pandas().to_dict("records")


def test_map_feature_caches_source_ref_without_intermediate_table(groupby_context):
    mf = groupby_context.memframe
    did = groupby_context._data_id
    wrapper = GroupByStatsWrapper(groupby_context)

    response = wrapper.groupby("region").agg(
        {"sales": ["sum"]}, map_feature=True
    )
    assert response["cache_kind"] == "ref"
    assert response["new_table"] == f"{did}__base"
    assert len(response["result"].to_pandas()) == len(groupby_context.head(n=10))

    row = asyncio.run(mf._backend.fetch_row(
        f"SELECT cache_kind, ref_table FROM {mf._backend.cache_registry_table} "
        f"WHERE data_id = {mf._backend.placeholder(1)} "
        "AND operation_type = 'method_call' ORDER BY opidx DESC LIMIT 1",
        did,
    ))
    assert row[0] == "ref"
    assert row[1] == f"{did}__base"

    orphans = asyncio.run(mf._backend.fetch(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = 'memframe_upload' AND table_name LIKE "
        f"{mf._backend.placeholder(1)}",
        "%__op_%",
    ))
    assert orphans == []

    again = wrapper.groupby("region").agg(
        {"sales": ["sum"]}, map_feature=True
    )
    pd.testing.assert_frame_equal(response["result"].to_pandas(), again["result"].to_pandas())
