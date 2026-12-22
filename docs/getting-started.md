# Getting Started

## Install

```bash
pip install memframe
# or
uv add memframe

# With the AI agent layer:
pip install "memframe[ai]"
# With the AI agent layer + Logfire observability:
pip install "memframe[logfire]"
```

For local development from this repository:

```bash
git clone https://github.com/Debojit95/memFrame.git
uv build
```

## Check the version

```python
import memframe

print(memframe.__version__)
```

From a shell:

```bash
python -c "import memframe; print(memframe.__version__)"
pip show memframe
# or
uv pip show memframe
```

Running from a source checkout without installed package metadata falls back
to `0.0.0`; the source version is `[project].version` in `pyproject.toml`.

## Quick Start

```python
import asyncio

from memframe import MemFrame


async def main():
    mf = MemFrame(
        connection_type="local",
        connection_params={"db_path": "memframe.duckdb"},
    )
    await mf.aconnect()

    dataset = await mf.aDataFrame(
        {
            "customer_id": [101, 102, 103],
            "region": ["east", "west", "east"],
            "revenue": [1250.0, 980.5, 1430.0],
        },
        filename="customers",
    )

    preview = await dataset.ahead(n=5)
    average = await dataset.amean(column="revenue")

    print(preview)
    print(average)

    await mf.aclose()


asyncio.run(main())
```

`MemFrame` owns the connection. Pass `connection_type` and
`connection_params` to the constructor, call `connect()` or
`await aconnect()` once, then use the same instance. Each upload returns a
`ContextManager` bound to the new dataset. Most operations are available
directly on that dataset:

```python
dataset.head(n=5)
dataset.select_dtypes(include=["numeric"])
dataset.fillna(value=0)
dataset.mean(column="revenue")
dataset.bar(x="region", y="revenue")
```

## Connect

Choose a backend with `connection_type` and `connection_params`.

### DuckDB

```python
from memframe import MemFrame

mf = MemFrame(
    connection_type="local",
    connection_params={"db_path": "memframe.duckdb"},
)
mf.connect()
```

Local mode uses DuckDB. If `db_path` is omitted, memFrame uses
`memFrame_new.duckdb`. For a throwaway, in-memory database, pass
`db_path=":memory:"`; note that an in-memory database lives and dies with the
connection, so nothing is persisted to disk.

Pass `preview_rows=N` to `MemFrame(...)` to cap the rows materialised into
`result` for row-returning operations (sort, filter, window, …); the source
table still holds every row. Default `None` returns the full frame. See the
[Connector](api/connector.md#result-previews) guide.

Table result forms are selected with `renderer`: `"inline"` (default) returns a
plain-text ASCII preview table (`InlineTable`, a `str` subclass; preview only,
terminal/Jupyter friendly, no DataFrame API), `"pandas"` returns a
`pandas.DataFrame`, and `"polars"` returns a `polars.DataFrame` (bundled with
memframe). Scalars, lists, and dicts are returned unchanged. Use
`renderer="pandas"` or `"polars"` when you need to index or chain results. See
the [Result renderer](api/connector.md#result-renderer) guide.

### PostgreSQL

```python
from memframe import MemFrame

mf = MemFrame(
    connection_type="remote",
    connection_params={
        "backend": "postgres",
        "host": "localhost",
        "port": 5432,
        "user": "postgres",
        "password": "secret",
        "database": "memframe",
    },
)
mf.connect()
```

### ClickHouse

```python
from memframe import MemFrame

mf = MemFrame(
    connection_type="remote",
    connection_params={
        "backend": "clickhouse",
        "host": "localhost",
        "port": 8123,
        "user": "default",
        "password": "secret",
        "database": "default",
    },
)
mf.connect()
```

Inside async code, use `await mf.aconnect()` after constructing the instance.
The constructor takes the connection arguments; `connect()` and `aconnect()`
take none.

See the [Connector](api/connector.md) guide for backend-specific connection
parameters.

## Sync Usage

Synchronous methods are available for scripts and notebooks. Connect once, then
use the sync wrappers (`close` and every dataset operation):

```python
from memframe import MemFrame

mf = MemFrame(
    connection_type="local",
    connection_params={"db_path": "memframe.duckdb"},
)
mf.connect()
try:
    dataset = mf.upload_csv("data/sales.csv")
    print(dataset.head(n=5))
    print(mf.list_tables())
finally:
    mf.close()
```

## Upload Data

```python
dataset = await mf.aupload_csv("data/customers.csv")
dataset = await mf.aupload_parquet("data/events.parquet")
dataset = await mf.aDataFrame(
    {"name": ["Alice", "Bob"], "score": [95.5, 82.0]},
    filename="customers",
)
dataset = await mf.aupload_json(payload, filename="customers")
```

Sync forms are also available:

```python
dataset = mf.upload_csv("data/customers.csv")
dataset = mf.upload_parquet("data/events.parquet")
dataset = mf.DataFrame(
    {"name": ["Alice", "Bob"], "score": [95.5, 82.0]},
    filename="customers",
)
dataset = mf.upload_json(payload, filename="customers")
```

`upload_json` accepts a column dict (`{"name": [...], "age": [...]}`), a
row-labelled dict (`{"name": {0: ..., 1: ...}}`), a list of record dicts, or a
split table (`{"columns": [...], "data": [[...], ...]}`). Dict/list payloads
are converted directly to Arrow — no pandas is constructed. See the
[Upload Manager](api/upload-manager.md#upload-json-shaped-data) guide for the
full pattern rules.

### Build from in-memory data

`mf.DataFrame` mirrors `pd.DataFrame` and uploads the result as a new dataset:

```python
dataset = mf.DataFrame({"name": ["Alice", "Bob"], "score": [95.5, 82.0]})
dataset = mf.DataFrame(
    {"name": ["Alice", "Bob"], "score": [95.5, 82.0]},
    columns=["score", "name"],
    dtype="float64",
)
dataset = mf.DataFrame(existing_dataset)   # snapshot into a new dataset
```

`index` is used for pandas alignment only; `filename` and `dtypes` are optional
memFrame extensions.

Each upload creates backend tables and records a six-character `data_id` in the
registry. Dataset management APIs use that `data_id` when listing, activating,
or deleting datasets.

### Sync existing tables

Already have tables in your database? Register them as datasets without
re-uploading — works across DuckDB, PostgreSQL, and ClickHouse:

```python
registered = mf.register_tables()
# {'sales': [{'data_id': 'a1b2c3', 'table_name': 'orders', 'row_count': 100}, ...]}
```

Registered tables act like uploads: activate with `set_active(data_id)`
(returns a dataset `ContextManager`) and query via the returned context or
`memFrame()`. Deleting one only removes memFrame's registry entry; your real
table is left untouched.

### Chain operations

Build a lazy, source-safe chain of transformations and run it once:

```python
result = (
    ctx.chain()
    .filter("score >= 80")
    .head(100)
    .mean("score")
    .run()
)
```

Chains support branching, `run_many()`, group-by and `dt` builders, column
assignment, and persistent results via `collect()`. See
[Chaining](api/chaining.md).

## Next Steps

- [Connector](api/connector.md): configure DuckDB, PostgreSQL, or ClickHouse.
- [Upload Manager](api/upload-manager.md): understand ingestion behavior.
- [Sync Existing Tables](api/syncdb.md): register pre-existing DB tables as datasets.
- [Dataset Operations](api/database.md): list, activate, and delete datasets.
- [Inspect](api/inspect.md), [Cleaning](api/cleaning.md), [Selection](api/selection.md), and [Stats](api/stats.md): work with uploaded data.
- [Merging](api/merging.md): `merge`, `join`, and `concat` datasets.
- [Chaining](api/chaining.md): lazy, source-safe chains, branching, and persistent results.
- [Bar Plots](api/bar.md): create Plotly-backed bar charts.
- [AI Agent](memframe-ai/agent.md): `memframe_ai` for natural-language data work.

## Developer Setup

Clone and install for local development:

```bash
git clone https://github.com/Debojit95/memFrame
cd memFrame
uv sync --extra dev
```

### Running the test suite

All tests run through a single entry point grouped by database backend:

```bash
# Unit tests (fast, no database)
uv run python tests/run_tests.py --scope unit

# Everything against DuckDB (no external services needed)
uv run python tests/run_tests.py --backend duckdb

# Everything against all configured backends, plus tox
uv run python tests/run_tests.py --backend all --tox

# See what would run
uv run python tests/run_tests.py --backend all --dry-run
```

Integration tests need real backends. DuckDB works out of the box; Postgres
and ClickHouse need connection params (see [Testing](testing.md)).

### Before you commit

Local commits run `scripts/run-commit-checks.sh` (full suite + tox). It reports
failures but does not block the commit; bypass it with `git commit --no-verify`.
To prepare `.env.test` for those checks, see the required variables in
[Testing](testing.md).
