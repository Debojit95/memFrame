# Index Benefits: Try It Yourself in Jupyter

An index is like the index at the back of a book. It helps the database jump
straight to the rows you want — a single order, a store's orders in a date
range, or the newest few orders — instead of reading the whole table. It does
not make "read every row" work (like a full scan or a whole-table total)
faster, and every index adds a little work when data is inserted or updated.

This page is a small, runnable notebook. You create one table, time a few
normal memFrame calls, add indexes with the memFrame API, time the **same**
calls again, and remove everything. You never write SQL: indexing and the
operations that benefit from it both go through `ctx.*` methods.

**Which database?** The same cells work on DuckDB, PostgreSQL, and
ClickHouse. In the first cell, change `BACKEND` and fill in the connection
details for your database. Each cell is meant to be pasted into its own
Jupyter cell and run from top to bottom.

| Backend | What you add in this demo | What to look for |
| --- | --- | --- |
| **DuckDB** | ART index on `invoice_code` | A faster single-invoice lookup. Sorting and ranges do not need an index here; DuckDB's min/max summaries are automatic. |
| **PostgreSQL** | B-tree indexes on `invoice_code`, `(store_code, created_at)`, `created_at` | Faster latest-order time, invoice lookup, store/date filter, and newest-orders query. |
| **ClickHouse** | Skipping indexes (bloom filter, minmax) and a physical `ORDER BY created_at` | Less data read for filters; physical ordering is the big lever for newest/latest queries. The table rebuild costs time. |

## Before you start

- Install once if needed: `pip install memframe` (in Colab: `!pip install -q memframe`).
- Have a PostgreSQL or ClickHouse server running only if you choose those
  backends. DuckDB runs in memory with no server.
- The demo table has `ROWS = 200_000` synthetic orders, which keeps the run
  quick on a laptop. Raise `ROWS` to `1_000_000` (or more) for clearer index
  differences; a 200,000-row table often fits in memory and hides a lot of the
  database work.
- Two settings keep the demo honest:
  - `deep_cache=False` makes every timed call actually run against the
    database. memFrame can replay cached results, which would make both
    "before" and "after" look artificially instant.
  - `preview_rows=10` asks for at most 10 rows back. This keeps notebook output
    small and makes `sort_values` a "newest 10" query, which is what an ordered
    index can speed up.

## Cell 1 — Connect to your database

Change `BACKEND`, and for PostgreSQL/ClickHouse replace the placeholder
password (and host/port/user/database if different).

```python
import statistics
import time

import numpy as np
import pandas as pd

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

RUNS = 5  # timed repeats per operation (after one warm-up)
ROWS = 200_000  # try 1_000_000 for bigger differences

mf = MemFrame(
    connection_type="local" if BACKEND == "duckdb" else "remote",
    connection_params=PARAMS[BACKEND],
    deep_cache=False,
    preview_rows=10,
)
mf.connect()
print("Connected to", BACKEND)
```

## Cell 2 — Upload a demo orders table

`invoice_code` is a unique readable string, `store_code` picks one of 1,000
stores, and `created_at` runs forward by 4 seconds per order. Strings are used
for the lookup/filter columns so every database compares them as text, where
indexes behave consistently.

```python
try:
    mf.delete_table(filename="index_benefits_orders")
except Exception:
    pass  # first run: nothing to delete yet

rng = np.random.default_rng(7)
created_at = pd.Timestamp("2024-03-01") + pd.to_timedelta(
    np.arange(ROWS) * 4, unit="s"
)
orders = pd.DataFrame(
    {
        "invoice_code": [f"INV{i:07d}" for i in range(ROWS)],
        "store_code": [
            f"store_{i:03d}" for i in rng.integers(0, 1000, ROWS)
        ],
        "status": rng.choice(
            ["pending", "shipped", "cancelled"], ROWS, p=[0.1, 0.85, 0.05]
        ),
        "created_at": created_at,
        "amount": rng.uniform(5, 500, ROWS).round(2),
    }
)

ctx = mf.upload_df(orders, filename="index_benefits_orders")
ctx.head(3)
```

## Cell 3 — Define the operations and a small timer

These are ordinary memFrame operations:

- `ctx.max(column="created_at")` returns the latest order time.
- `ctx.filter(...)` keeps rows that match a condition.
- `ctx.sort_values(...)` orders rows; with `preview_rows=10` you get the top 10.

The timer warms up once, runs the operation `RUNS` times, and keeps the median
so a one-off pause does not dominate.

```python
CASES = {
    "latest order time": lambda: ctx.max(column="created_at"),
    "find one invoice": lambda: ctx.filter("invoice_code == 'INV0012345'"),
    "store + date range": lambda: ctx.filter(
        "store_code == 'store_042' "
        "&& created_at >= '2024-03-01' && created_at < '2024-03-10'"
    ),
    "newest 10 orders": lambda: ctx.sort_values(
        by="created_at", ascending=False
    ),
}


def time_case(fn):
    fn()  # warm-up, not timed
    times = []
    last = None
    for _ in range(RUNS):
        started = time.perf_counter()
        last = fn()
        times.append((time.perf_counter() - started) * 1000)
    return statistics.median(times), last


def run_benchmark():
    results = {}
    for name, fn in CASES.items():
        ms, result = time_case(fn)
        fingerprint = (
            result.reset_index(drop=True)
            if isinstance(result, pd.DataFrame)
            else result
        )
        results[name] = (ms, fingerprint)
    return results


def show(before, after=None):
    rows = []
    for name, (before_ms, before_result) in before.items():
        row = {"Operation": name, "Before (ms)": round(before_ms, 2)}
        if after is not None:
            after_ms, after_result = after[name]
            if isinstance(before_result, pd.DataFrame):
                pd.testing.assert_frame_equal(before_result, after_result)
            else:
                assert before_result == after_result
            row["After (ms)"] = round(after_ms, 2)
            row["Speedup"] = (
                round(before_ms / after_ms, 1) if after_ms else None
            )
        rows.append(row)
    return pd.DataFrame(rows)
```

`pd.testing.assert_frame_equal` inside `show` checks that adding an index
never changed the returned rows — a speedup only counts if the answer is the
same.

## Cell 4 — Measure before adding indexes

Ask memFrame what the current backend supports, list the existing indexes
(there should be none), then time the operations.

```python
def show_indexes(label):
    items = [
        (row.get("name") or "<table order>", row.get("source"))
        for row in ctx.list_indexes()
    ]
    print(label, items)


caps = ctx.index_capabilities()
print(
    "Backend:",
    caps["backend"],
    "| index types:",
    ", ".join(sorted(caps["index_types"])),
)
show_indexes("Indexes before:")

before = run_benchmark()
show(before)
```

## Cell 5 — Add indexes with the memFrame API

One cell shows the right kind of index for each database. Build time is
printed too: an index is not free.

```python
created = []


def add_index(**kwargs):
    started = time.perf_counter()
    meta = ctx.create_index(**kwargs)
    elapsed = (time.perf_counter() - started) * 1000
    created.append(meta["name"])
    print(f"created {meta['name']} in {elapsed:.0f} ms")


if BACKEND == "duckdb":
    # DuckDB ART is for selective equality lookups such as invoice_code.
    # Its min/max "zonemaps" are created automatically, and ART does not
    # provide sorting, so no extra indexes are needed for the other cases.
    add_index(columns=["invoice_code"], name="idx_invoice_code")
elif BACKEND == "postgres":
    # PostgreSQL B-trees: invoice lookup, store + time filter, latest/newest.
    add_index(columns=["invoice_code"], name="idx_invoice_code")
    add_index(columns=["store_code", "created_at"], name="idx_store_created")
    add_index(columns=["created_at"], name="idx_created_at")
else:
    # ClickHouse skipping indexes skip whole blocks ("granules") of rows:
    # bloom_filter is for equality checks, minmax for ordered range checks.
    add_index(
        columns=["invoice_code"],
        name="idx_invoice_bloom",
        index_type="bloom_filter",
        granularity=4,
    )
    add_index(
        columns=["store_code"],
        name="idx_store_bloom",
        index_type="bloom_filter",
        granularity=4,
    )
    add_index(
        columns=["created_at"],
        name="idx_created_minmax",
        index_type="minmax",
    )

show_indexes("Indexes after:")
```

## Cell 6 — ClickHouse only: choose the physical order

ClickHouse has no ordinary secondary B-tree. Its strongest tool is the order
in which rows are stored. This cell rebuilds the demo table with
`created_at` as the sort key.

```python
if BACKEND == "clickhouse":
    started = time.perf_counter()
    ctx.set_order_by(columns=["created_at"], dry_run=False)
    elapsed = (time.perf_counter() - started) * 1000
    print(f"reordered ClickHouse table in {elapsed:.0f} ms")
else:
    print("Nothing extra to do for", BACKEND)
```

`set_order_by` is a table rebuild: it makes a new sorted copy, swaps it in,
and drops the old one. That is fine for a 200,000-row demo, but on a real
ClickHouse table it needs roughly twice the disk space and a quiet maintenance
window.

## Cell 7 — Measure again and compare

The same calls run again. `show` checks that the results match the "before"
results and prints the speedup.

```python
after = run_benchmark()
show(before, after)
```

## Cell 8 — Clean up

Drop the indexes created above, delete the demo table, and close the
connection.

```python
for name in created:
    ctx.drop_index(name, if_exists=True)

show_indexes("Indexes left:")
mf.delete_table(filename="index_benefits_orders")
mf.close()
print("Cleanup complete")
```

On ClickHouse, `list_indexes` after dropping still shows a non-droppable
`order_by` entry; it disappears with the dataset when the table is deleted.

## What each database should show

### DuckDB

- `find one invoice` can get slightly faster with the ART index; single-row
  lookups are where ART helps.
- `latest order time`, `store + date range`, and `newest 10 orders` usually
  do **not** change: DuckDB's automatic min/max summaries already help the
  timestamp queries, and ART indexes do not provide an order. Building ART on
  a timestamp column would only add write and build cost.
- Lesson: in DuckDB, add ART for genuinely selective equality lookups only.

### PostgreSQL

- `latest order time` can get much faster: PostgreSQL answers `MIN`/`MAX` from
  the end of a B-tree instead of scanning every row.
- `find one invoice` uses the `invoice_code` B-tree.
- `store + date range` uses the composite `(store_code, created_at)` B-tree.
- `newest 10 orders` can use the `created_at` B-tree; `preview_rows=10` keeps
  it a top-10 query instead of sorting the full table. How much it improves
  depends on the planner and table size.
- Build time is printed per index. On a large write-heavy table, that cost is
  paid again on every insert or update.

### ClickHouse

- Skipping indexes (`bloom_filter`, `minmax`) let ClickHouse skip whole blocks
  of rows for matching filters.
- `set_order_by(columns=["created_at"])` changes the physical sort order. This
  is the biggest lever for range and newest/latest queries, but it is a
  one-time rebuild, not a free index.
- On a small in-memory dataset the millisecond difference can be small, and
  memFrame's fixed per-call bookkeeping can hide it. The point is reading less
  data; on larger tables and colder disks it matters more.

## Why timings can look odd

- **Fixed per-call cost:** memFrame does bookkeeping around each call (column
  metadata, cache registry, selection tables). On a 200,000-row table that
  fixed cost can be larger than the milliseconds an index saves, especially
  for tiny lookup queries. `latest order time` (a single aggregate) and larger
  `ROWS` show the index effect more clearly.
- **Small data:** 200,000 rows often fit in memory. Raise `ROWS` to
  `1_000_000` for a bigger gap.
- **Noise:** use the median of several runs and close other heavy programs.
- **Warm-up:** the first call loads pages and metadata; the timer warms up
  once before recording.
- **Build cost:** creating an index can take longer than the query saves.
  That is why "before" is measured without any index and build times are
  printed separately.
- **Writes:** every index slows down inserts and updates. This demo uploads
  once and indexes once; production tables change.

## What indexes do not fix

- Reading every row for a whole-table total or full scan.
- Low-selectivity filters such as `status == 'shipped'` (most rows match).
- Very small tables, where scanning is already cheaper.
- Joins that a database answers with a hash join.
- Write-heavy workloads where index maintenance outweighs lookup gains.
- ClickHouse does not have unique secondary indexes; use PostgreSQL or DuckDB
  for uniqueness enforcement.

For the full operation-by-operation matrix and the index types each backend
supports, see [Database Indexes](index.md).

## memFrame APIs used

| Call | What it does |
| --- | --- |
| `ctx.index_capabilities()` | Reports the backend's supported index types and features |
| `ctx.create_index(...)` | Creates a backend-native index |
| `ctx.list_indexes()` | Lists indexes on the active table |
| `ctx.drop_index(name)` | Drops an index |
| `ctx.set_order_by(...)` | ClickHouse-only physical `ORDER BY` rebuild |
| `ctx.filter("...")` | Keeps rows matching a condition |
| `ctx.sort_values(...)` | Orders rows (top-N with `preview_rows`) |
| `ctx.max(column=...)` | Returns the largest value (here: latest timestamp) |

Every call has an asynchronous twin: `acreate_index`, `alist_indexes`,
`adrop_index`, `aset_order_by`, `afilter`, `asort_values`, `amax`.

The older SQL-level benchmark harness remains in `scripts/bench_indexes.py`
for maintainers who want raw query timings outside the notebook flow.
