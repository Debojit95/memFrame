# memFrame

> **Example data:** copy the setup cell from [Example Data](example-data.md) into Colab once, then run the examples below. Examples use that `ctx`; local frames are shown inline.

The `memFrame` API is the pandas-style surface you call on a dataset context
returned by an upload (or by `register_tables` / `set_active`). Every method
compiles to backend-native SQL and runs in-engine across DuckDB, PostgreSQL,
and ClickHouse — your data never leaves the database. Each call is recorded in
the cache registry: feature-generating row-preserving ops add their generated
columns to the active source table, while standalone results are stored as
actual payloads (see [Caching](caching.md)).

Every operation has a synchronous and an asynchronous twin: drop the `a`
prefix for sync (`head`) and use `await ctx.ahead(...)` for async. Methods
are dispatched lazily through the `ContextManager`, so you call them directly
on the dataset context:

```python
# ctx is defined in the Example Data setup

preview = ctx.head()
ctx["score_filled"] = ctx.fillna("score", method="mean")
totals = ctx.groupby("region").sum("sales")
ctx["sales_rolling_mean"] = ctx.rolling(column="sales", window=3, func="mean", order_by="date")
```

```python
# ctx is defined in the Example Data setup

preview = await ctx.ahead()
ctx["score_filled"] = await ctx.afillna("score", method="mean")
totals = await ctx.agroupby("region").sum("sales")
ctx["sales_rolling_mean"] = await ctx.arolling(column="sales", window=3, func="mean", order_by="date")
```

## Creating Datasets

`mf.DataFrame(...)` mirrors the `pd.DataFrame` constructor and creates a new
table in the upload schema, returning its dataset context with the full
operation surface:

```python
mf.DataFrame(
    data,            # ContextManager, pd.DataFrame, or dict
    columns=None,    # selection/order, pandas semantics
    dtype=None,      # single dtype, pandas semantics
    copy=None,       # pandas construction semantics
    *,
    filename=None,   # memFrame extension: registry filename
    dtypes=None,     # memFrame extension: per-column overrides
)
```

`data` must be a `ContextManager` (a dataset context), a `pandas.DataFrame`, a
dict in any `upload_json` shape (column lists, row-labelled columns, or
`{"columns": [...], "data": [...]}`), or a list of record dicts. JSON-like
inputs are converted directly to Arrow; pandas is used only for a supplied
`pd.DataFrame`. Other inputs (including a list of lists) raise
`ConfigurationError`. A `ContextManager` is copied server-side into a new
upload dataset (`CREATE TABLE AS SELECT`), leaving the source untouched without
downloading the full table. Async code uses `await mf.aDataFrame(...)` with the
same arguments. The pandas `index` parameter is not supported; dataset tables
are unordered.

```python
people = mf.DataFrame(
    {"name": ["Alice", "Bob"], "score": [95.5, 82.0]},
    filename="people",
)
people.head()

records = mf.DataFrame(
    [{"name": "Alice", "score": 95.5}, {"name": "Bob", "score": 82.0}]
)
split = mf.DataFrame(
    {"columns": ["name", "score"], "data": [["Alice", 95.5], ["Bob", 82.0]]}
)
```

`mf.DataFrame(ctx)` copies the current example table server-side into a new dataset.

!!! note
    `MemFrame` is the connection class; `mf.DataFrame` is the pandas-style
    dataset constructor. Construct a `MemFrame(...)` instance and connect it
    before calling `mf.DataFrame(...)`.

Supported dtypes: integers (`int8`–`int64`, unsigned variants) → integer
columns (`uint64` values past 9.2e18 overflow at insert); `float32`/`float64`,
`bool`, `datetime64` (tz-aware becomes tz-stamped); `str`/`object`/`string`/
`category` → text; `decimal`, `date`, `bytes` map natively. Anything else falls
back to text (lossy). Empty input raises — a table needs typed columns.
`columns=` selects/orders columns at construction; the pandas index is not
persisted (tables are unordered).

## Domains

| Domain | What it covers |
| --- | --- |
| [Inspect](inspect.md) | Shape, dtypes, head/tail, value counts, describe-style summaries, sampling. |
| [Indexing](database-indexes.md) | Database-native indexes (DuckDB ART, PostgreSQL B-tree/partial/covering, ClickHouse skipping indexes) and ClickHouse `ORDER BY` rebuilds. |
| [Clean](cleaning.md) | Null filling (global, group-wise, forward/backward), outlier handling, type conversion, duplicate removal. |
| [Arithmetic](arithmetic.md) | Element-wise arithmetic, rounding, clipping, percentage change, column-to-column operations. |
| [Cumulative](cumulative.md) | Running sum/product/min/max/mean/count/std/var over an ordered column. |
| [Window](window.md) | Rolling, expanding, and exponentially-weighted (EWM) operations, plus a fluent `on(column)` builder. |
| [Selection](selection.md) | Column/row selection, `loc`/`iloc`/`at`, boolean and `where`-style filtering. |
| [Stats](stats.md) | Grouped aggregations, correlation, skew/kurtosis, frequency and cross-tabulation. |
| [Datetime](datetime.md) | Datetime part extraction, flooring/rounding, timezone conversion, date arithmetic. |
| [Sorting](sorting.md) | `sort_values` with multi-column and mixed ascending/descending order. |
| [Reshape](reshape.md) | `explode`, `melt`, `pivot`, `pivot_table`, `crosstab`, `transpose`, rank. |
| [Merge](merging.md) | `merge`/`join`/`concat` across dataset contexts on shared keys. |
| [Transform](transform.md) | Feature engineering: scaling, binning, polynomial/interaction, encodings, cyclical features. |
| [SQL Builder](sql-builder.md) | Compile-only mode returning standalone read-only SQL for analytics operations and chains. |

For charts, see the [Plots](bar.md) pages. For connection, ingestion, and
dataset management, see the [DB Manager](connector.md) pages.

## Return values

On a dataset context, public methods return the resulting table directly.
`MemFrame(renderer=...)` chooses the table form:

- `"inline"` (default): a plain-text ASCII preview table (`InlineTable`, a
  `str` subclass). It prints directly in a terminal and renders as monospace
  text in Jupyter. Preview only — no DataFrame API or chaining.
- `"pandas"`: a `pandas.DataFrame` for programmatic use.
- `"polars"`: a `polars.DataFrame` (bundled with memframe).

Non-table results — scalars, lists, dicts, Series, and plotly figures — are
returned unchanged in every mode. Caches store renderer-neutral tables and
replay in the active renderer's form.

Calling the underlying wrapper classes (or a fluent builder's terminal method)
returns the raw operation envelope instead — `{is_error, result, new_table,
...}` — with table results as renderer-neutral `TableData`. Invalid operations
surface as `OperationError` once the envelope is unwrapped.
