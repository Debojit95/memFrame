from memframe.db_manager.context import ContextManager


def _rows(ctx):
    return ctx.head(n=10).sort_values("id").reset_index(drop=True).to_dict("list")


def test_upload_json_split_table(connected_memframe):
    ctx = connected_memframe.upload_json(
        {
            "columns": ["id", "name"],
            "data": [[1, "a"], [2, "b"], [3, "c"]],
        },
        filename="json_split",
    )

    assert isinstance(ctx, ContextManager)
    assert _rows(ctx) == {"id": [1, 2, 3], "name": ["a", "b", "c"]}


def test_upload_json_records_and_dataframe_routing(connected_memframe):
    records = [
        {"id": 1, "name": "a"},
        {"id": 2, "name": "b"},
    ]
    uploaded = connected_memframe.upload_json(records, filename="json_records")
    built = connected_memframe.DataFrame(records, filename="json_dataframe")

    assert _rows(uploaded) == {"id": [1, 2], "name": ["a", "b"]}
    assert _rows(built) == {"id": [1, 2], "name": ["a", "b"]}


def test_upload_json_row_labelled_columns(connected_memframe):
    ctx = connected_memframe.upload_json(
        {
            "id": {0: 1, 1: 2},
            "name": {0: "a", 1: "b"},
        },
        filename="json_labelled",
    )

    assert _rows(ctx) == {"id": [1, 2], "name": ["a", "b"]}
