<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/memframe-full-logo-dark.png">
    <img src="docs/assets/memframe-full-logo-light.png" alt="memFrame logo" width="720">
  </picture>
</p>

# memFrame

[![PyPI - Version](https://img.shields.io/pypi/v/memframe)](https://pypi.org/project/memframe/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://github.com/Debojit95/memFrame/blob/main/pyproject.toml)
[![CI](https://img.shields.io/github/actions/workflow/status/Debojit95/memFrame/ci.yml?label=ci)](https://github.com/Debojit95/memFrame/actions/workflows/ci.yml)
[![Tox](https://img.shields.io/github/actions/workflow/status/Debojit95/memFrame/ci.yml?label=tox)](https://github.com/Debojit95/memFrame/actions/workflows/ci.yml)
[![License - Apache-2.0](https://img.shields.io/github/license/Debojit95/memFrame)](https://github.com/Debojit95/memFrame/blob/main/LICENSE)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/memframe)](https://pypi.org/project/memframe/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1UtoPjzTmia4Cr6y2btDmV8mINgXaBPGP?usp=sharing)

> *memFrame brings a pandas-like DataFrame API to DuckDB, PostgreSQL, and ClickHouse — async-first, with an optional AI agent for natural-language data work.*

## Features

- Database-backed DataFrame API across DuckDB, PostgreSQL, and ClickHouse — compiles every pandas-style call to backend-native SQL and runs it in-engine, so your data never leaves the database.
- Async-first surface with sync equivalents for every operation.
- Upload from CSV, Parquet, or pandas DataFrame.
- Pandas-style `mf.DataFrame(...)` constructor for dicts, frames, or existing dataset contexts.
- Database-native indexes: DuckDB ART, PostgreSQL B-tree/partial/covering, ClickHouse projection indexes (no full data copy) with explicit skipping-index types, plus a guarded ClickHouse `ORDER BY` rebuild.
- Sync pre-existing DuckDB, PostgreSQL, or ClickHouse tables as datasets — no re-upload.
- Two-level cache: lineage audit + replayable result tables.
- Lazy dataset chaining (`ctx.chain()`) with source-safe intermediate snapshots, branching, column assignment, and persistent `collect()`.
- Compile-only SQL builder mode (`MemFrame(..., sql_builder=True)`) that returns standalone read-only SQL for analytics operations and chains without executing or mutating data.
- Optional AI agent layer (`memframe_ai`) for chatting with your CSV.
- Optional **Logfire observability** for the AI agent layer — traces every agent run, LLM call, and tool call, plus host metrics. Opt-in via `logfire_enabled` (local console needs no token; bring-your-own-key for the cloud).

## Installation

```bash
pip install memframe                      # core
uv add memframe                          # alt: uv
pip install "memframe[ai]"               # + Pydantic AI agent layer
uv add "memframe[ai]"                    # alt: uv
pip install "memframe[logfire]"          # + AI agent layer AND Logfire observability
pip install "memframe[ai,logfire]"       # explicit equivalent of the above
```

Local development from this repository:

```bash
git clone https://github.com/Debojit95/memFrame.git
cd memFrame
uv sync --extra dev --extra ai
uv build
```

## Quick Start

```python
import asyncio

from memframe import MemFrame


async def main():
    mf = MemFrame(
        connection_type="local",
        connection_params={"db_path": "memFrame.duckdb"},
    )
    await mf.aconnect()

    customers = await mf.aDataFrame(
        {
            "id": [101, 102, 103],
            "name": ["Alice", "Bob", "Charlie"],
            "score": [95.5, 82.0, None],
            "active": [True, False, True],
        },
        filename="customers",
    )

    preview = await customers.ahead(n=5)
    print(preview)

    await mf.aclose()


asyncio.run(main())
```

`MemFrame` owns the connection and the dataset API. Pass `connection_type` and
`connection_params` (plus optional `deep_cache` / `preview_rows`) to the
constructor, call `connect()` or `await aconnect()` once, then use the same
instance for uploads (`upload_df`, `list_tables`, `set_active`, `mean`, `chat`,
…). Each upload returns a dataset context; chain inspection, selection,
cleaning, arithmetic, statistics, and plotting on it. Sync methods drop the `a`
prefix (`head`, `iloc`, `fillna`, …).

Build a dataset from in-memory data with the pandas-style constructor:

```python
dataset = mf.DataFrame({"name": ["Alice", "Bob"], "score": [95.5, 82.0]})
dataset = mf.DataFrame(existing_dataset)   # snapshot into a new dataset
```

Already have tables in your database? Register them as datasets without
re-uploading (after connecting):

```python
registered = mf.register_tables()
# {'sales': [{'data_id': 'a1b2c3', 'table_name': 'orders', 'row_count': 100}, ...]}
```

Registered tables act like uploads — activate with `set_active(data_id)` and
query via `memFrame()`. Deleting one only removes memFrame's registry entry;
your real table is left untouched.

## Architecture

Every pandas-style call compiles to backend-native SQL and runs in-engine — your
data never leaves the database. The call path is a four-layer stack (public API →
orchestrator → core SQL engine → backend adapter), with connection, ingestion,
and a two-level cache as cross-cutting subsystems, plus an optional
[`memframe_ai`](docs/architecture.md#optional-ai-layer-memframe_ai) agent layer on top.


See the full [Architecture](docs/architecture.md) page for the component diagram
and a per-layer breakdown.

## AI Agent

`memframe_ai` adds a Pydantic AI agent fleet on top of memFrame. After enabling
it on the `MemFrame` instance, any dataset context can run natural-language
queries that decompose into specialist tools and return typed response blocks.

```python
import asyncio

from memframe import MemFrame


async def main():
    mf = MemFrame(
        connection_type="local",
        connection_params={"db_path": "memFrame.duckdb"},
    )
    await mf.aconnect()

    await mf.aenable_agent(
        provider="openai",
        model="gpt-5.5",
        api_key="sk-...",
    )

    ds = await mf.aDataFrame(
        {
            "name": ["Alice", "Bob", "Charlie"],
            "score": [95.5, 82.0, None],
        },
        filename="customers",
    )

    result = await ds.achat("fill null scores with the mean")
    print(result["answer"])
    print(result["plots"])  # any charts the agent built (id, title, spec_preview)

    await mf.aclose()


asyncio.run(main())
```

The agent supports OpenAI, Anthropic, Google, and Ollama. Pick a provider when
you enable the agent:

```python
await mf.aenable_agent(api_key="sk-...", provider="anthropic", model="claude-...")
```

## Documentation

Full reference lives in [`docs/`](docs/):

- [Getting Started](docs/getting-started.md) — connect, upload, first query.
- [Connector & Connection](docs/api/connector.md) — DuckDB / Postgres / ClickHouse wiring.
- [Upload Manager](docs/api/upload-manager.md) — CSV / Parquet / DataFrame ingestion.
- [Sync Existing Tables](docs/api/syncdb.md) — register pre-existing DB tables as datasets.
- [Dataset Operations](docs/api/database.md) — table and active-dataset management.
- [Inspection](docs/api/inspect.md) · [Selection](docs/api/selection.md) · [Filter](docs/api/filter.md) · [Clean](docs/api/cleaning.md)
- [Statistics](docs/api/stats.md) · [Arithmetic](docs/api/arithmetic.md) · [Comparison](docs/api/comparison.md) · [Cumulative](docs/api/cumulative.md)
- [Sorting](docs/api/sorting.md) · [Indexing](docs/api/database-indexes.md) · [Reshape](docs/api/reshape.md) · [Merge](docs/api/merging.md) · [Transform](docs/api/transform.md)
- [Plotting](docs/api/bar.md) · [Caching](docs/api/caching.md) · [Chaining](docs/api/chaining.md) · [SQL Builder](docs/api/sql-builder.md)

Serve locally:

```bash
mkdocs serve
```