import asyncio
from datetime import date

import pandas as pd


def _frame():
    return pd.DataFrame(
        {
            "id": [1, 2, 3],
            "day": [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)],
            "name": ["a", "b", "c"],
        }
    )


def test_full_table_returns_all_rows(connected_memframe):
    ctx = connected_memframe.upload_df(_frame(), filename="full_table_dataset")

    out = ctx.full_table()

    assert out["id"].tolist() == [1, 2, 3]
    assert out["day"].tolist() == [
        date(2024, 1, 1),
        date(2024, 1, 2),
        date(2024, 1, 3),
    ]
    assert out["name"].tolist() == ["a", "b", "c"]


def test_full_table_chunks(connected_memframe):
    ctx = connected_memframe.upload_df(
        _frame(), filename="full_table_chunk_dataset"
    )
    iterator = ctx.full_table(chunk_size=2)

    async def collect():
        return [chunk async for chunk in iterator]

    chunks = asyncio.run(collect())

    assert len(chunks) == 2
    assert sum(len(chunk) for chunk in chunks) == 3
    assert all(isinstance(chunk, pd.DataFrame) for chunk in chunks)
