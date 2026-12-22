# Index Benefits: Try It Yourself in Jupyter

A database index lets the engine jump straight to matching rows instead of
reading the whole table. memFrame exposes real backend indexes through the
dataset context, with no SQL required.

| Backend | Typical index | Best for |
| --- | --- | --- |
| **DuckDB** | ART | Selective equality lookups such as `invoice_code` |
| **PostgreSQL** | B-tree | Equality, ranges, ordered lookups, and `min`/`max` |
| **ClickHouse** | Projection / skipping index, physical `ORDER BY` | Block pruning and ordered scans |

Run the snippets below top to bottom. Change `BACKEND` and connection details
to use PostgreSQL or ClickHouse; DuckDB runs in memory.

## Connect

```python
import datetime

from memframe import MemFrame

BACKEND = "duckdb"  # "duckdb" | "postgres" | "clickhouse"

PARAMS = {
    "duckdb": {"db_path": ":memory:"},
    "postgres": {
        "backend": "postgres",
        "host": "localhost",
        "port": 5432,
        "user": "postgres",
        "password": "YOUR_PASSWORD",
        "database": "memframe",
    },
    "clickhouse": {
        "backend": "clickhouse",
        "host": "localhost",
        "port": 8123,
        "user": "default",
        "password": "YOUR_PASSWORD",
    },
}

mf = MemFrame(
    connection_type="local" if BACKEND == "duckdb" else "remote",
    connection_params=PARAMS[BACKEND],
    deep_cache=False,
    preview_rows=10,
)
mf.connect()
print("Connected to", BACKEND)
```

## Create the demo table

The sample table is built directly with memFrame's native dict input.

```python
# Sample data: memFrame-native dict input.
ctx = mf.DataFrame(
    {
        "invoice_code": [
            "INV0000001", "INV0000002", "INV0000003", "INV0000004",
            "INV0000005", "INV0000006", "INV0000007", "INV0000008",
        ],
        "store_code": [
            "store_001", "store_002", "store_001", "store_003",
            "store_002", "store_001", "store_003", "store_002",
        ],
        "status": [
            "shipped", "pending", "shipped", "shipped",
            "shipped", "cancelled", "shipped", "shipped",
        ],
        "created_at": [
            datetime.datetime(2024, 1, 5),
            datetime.datetime(2024, 1, 12),
            datetime.datetime(2024, 1, 20),
            datetime.datetime(2024, 2, 2),
            datetime.datetime(2024, 2, 10),
            datetime.datetime(2024, 2, 15),
            datetime.datetime(2024, 3, 1),
            datetime.datetime(2024, 3, 8),
        ],
        "amount": [120.0, 80.0, 240.0, None, 150.0, 60.0, 320.0, 180.0],
    },
    filename="index_benefits_orders",
)
ctx.head()
```

## Work with indexes

```python
ctx.create_index(columns=["invoice_code"], name="idx_invoice_code")
ctx.list_indexes()
ctx.index_capabilities()
```

## One-liner analytics chain

This single chain combines filtering, cleaning, datetime extraction, grouping,
aggregation, sorting, and limiting using memFrame's original operation APIs.

```python
summary = ctx.chain().filter("status == 'shipped'").fillna("amount", method="mean").dt.month("created_at").groupby("store_code").sum("amount").sort_values("amount_sum", ascending=False).head(5).run()
summary
```

## Clean up

```python
ctx.drop_index("idx_invoice_code")
mf.delete_table(filename="index_benefits_orders")
mf.close()
print("Cleanup complete")
```

Dropping the dataset removes its indexes and any remaining backend metadata.
See [Indexing Overview](database-indexes.md) for the full index parameter reference and
per-backend behavior.
