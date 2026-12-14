# GroupBy Stats

> **Example data:** copy the setup cell from [Example Data](../example-data.md) into Colab once, then run the examples below. Examples use that `ctx`; local frames are shown inline.

Source: `src/memframe/wrappers/analytix/groupby_stats.py`

`GroupByStatsWrapper` is the public group-by aggregation interface exposed
through a `ContextManager`. It provides pandas-`groupby().agg()`-like
analytics: pick grouping column(s), map value columns to lists of statistics,
and get one row per group. Every operation compiles to backend-native SQL and
runs in-engine across DuckDB, PostgreSQL, and ClickHouse; each call writes a
new cache table (`<table>__op_<n>`) and the source upload table is never
mutated in place.

Users normally call group-by methods directly on a dataset context returned
by an upload operation. There are two equivalent entry points:

- a direct call — `ctx.agg(group_cols, agg_dict)` — with the grouping
  columns passed as an argument;
- a pandas-style fluent builder — `ctx.groupby("region").sum("sales")`.

```python
# ctx is defined in the Example Data setup

result = ctx.agg(group_cols=["region"], agg_dict={"sales": ["sum", "mean"]})
result = ctx.groupby("region").sum("sales")
```

```python
# ctx is defined in the Example Data setup

result = await ctx.aagg(group_cols="region", agg_dict={"sales": ["sum"]})
result = await ctx.groupby("region").aagg({"sales": ["mean"]})
```

Single-stat grouped aggregations with `map_feature=True` add one column to
the source and can be named with assignment:

```python
ctx["total_sales"] = ctx.groupby("region").sum("sales", map_feature=True)
```

Without `map_feature=True` the result is a grouped table, not a column;
multi-function `.agg(...)` also returns a table. Neither can be assigned.
Without an assignment the generated column uses the automatic
`<column>_<stat>` name. See [Column Assignment](../assignment.md).

`groupby` is top-level (`ctx.groupby`, not `ctx.dt.*`) — `dt` is
reserved for `DateTimeWrapper`.

The lower-level files are implementation details:

- `src/memframe/core/analytix/groupby_stats.py` builds and executes
  backend-specific SQL in a single `GroupByStatsOps` class (`isinstance`
  branches for DuckDB / PostgreSQL / ClickHouse).
- `src/memframe/core/orchestrator/analytix/groupby_stats.py` resolves the
  active dataset context and applies `@record_call`.
- `src/memframe/wrappers/analytix/groupby_stats.py` exposes synchronous and
  asynchronous public methods plus the fluent builder.

## Public API

### Direct

| Synchronous | Asynchronous | Purpose |
| --- | --- | --- |
| `agg(group_cols, agg_dict, new_table=None, map_feature=False)` | `await aagg(...)` | Group-by aggregation over an explicit column mapping |
| `event_rate(group_cols, datetime_col, unit="day", new_table=None)` | `await aevent_rate(...)` | Grouped event rate over a time unit |

`group_cols` accepts a single column name or a list of names. `agg_dict`
maps a value column to a list of statistics, e.g.
`{"sales": ["sum", "mean"]}`.

### Builder

`groupby(*columns)` returns a `GroupByWrapper` holding the group columns.
Each terminal method has a synchronous and asynchronous form:

| Synchronous | Asynchronous | Purpose |
| --- | --- | --- |
| `agg(agg_dict, new_table=None, map_feature=False)` | `await aagg(...)` | Generic — any column → stats mapping |
| `sum(column, map_feature=False)` | `await asum(...)` | Group-wise sum |
| `mean(column, map_feature=False)` | `await amean(...)` | Group-wise mean |
| `min(column, map_feature=False)` | `await amin(...)` | Group-wise minimum |
| `max(column, map_feature=False)` | `await amax(...)` | Group-wise maximum |
| `count(column, map_feature=False)` | `await acount(...)` | Group-wise non-null count |
| `median(column, map_feature=False)` | `await amedian(...)` | Group-wise median |
| `mode(column, map_feature=False)` | `await amode(...)` | Group-wise mode |
| `std(column, map_feature=False)` | `await astd(...)` | Group-wise population standard deviation |
| `var(column, map_feature=False)` | `await avar(...)` | Group-wise population variance |
| `sem(column, map_feature=False)` | `await asem(...)` | Group-wise standard error of the mean |
| `nunique(column, map_feature=False)` | `await anunique(...)` | Group-wise distinct count |
| `range(column, map_feature=False)` | `await arange(...)` | Group-wise range (`max - min`) |
| `product(column, map_feature=False)` | `await aproduct(...)` | Group-wise product |
| `event_rate(datetime_col, unit="day", new_table=None)` | `await aevent_rate(...)` | Grouped event rate |

## Usage Overview

```python
# ctx is defined in the Example Data setup

sample = ctx.agg(group_cols="region", agg_dict={"sales": ["sum", "mean"]})
sample = ctx.groupby("region").agg({"sales": ["sum"], "age": ["max"]})
sample = ctx.groupby("region").mean("sales")
ctx["total_sales"] = ctx.groupby("region").sum("sales", map_feature=True)
```

```python
# ctx is defined in the Example Data setup

sample = await ctx.aagg(group_cols=["region"], agg_dict={"sales": ["sum"]})
sample = await ctx.groupby("region").amean("sales")
```

Multi-column grouping works in both entry points:

```python
result = ctx.agg(
    group_cols=["region", "month"],
    agg_dict={"sales": ["sum"]},
)
result = ctx.groupby("region", "date").sum("sales")
```

With `map_feature=True`, the feature is written back to the source and the
result has one row per source row. On large datasets pass `preview_rows=N` to
`MemFrame(...)` so only a preview is materialized; the full feature column
stays in the database. DuckDB/PostgreSQL update the column in place and
ClickHouse applies a Join-engine mutation, rather than copying the whole
source table.

## Common Parameters

| Parameter | Type | Description |
| --- | --- | --- |
| `group_cols` | `str` or `list[str]` | Column(s) to group by. At least one is required. |
| `agg_dict` / `agg_spec` | `dict[str, list[str]]` | Value column → list of statistics (e.g. `{"sales": ["sum", "mean"]}`). |
| `datetime_col` | `str` | Datetime column for `event_rate`. |
| `unit` | `str` | Rate unit for `event_rate`: `second`, `minute`, `hour`, `day` (default), or `week`. |
| `new_table` | `str` or `None` | Optional explicit name for a result table. When omitted, the temporary group table is dropped and the aggregate is cached as an `actual` payload (or written to the source with `map_feature=True`). |
| `map_feature` | `bool` | When `True` (default `False`), LEFT JOIN the new feature columns back onto the original table — one value per row, matched on the group keys. The intermediate group table is dropped and the envelope is a source ref (`ref_schema` / `ref_table` / `generated_cols`); `result` is the row-aligned source view. Available on `agg` and every convenience statistic (`sum`, `mean`, …); not on `event_rate`. |

## Aggregation Statistics

Result columns are named `<column>_<stat>` (e.g. `sales_sum`):

- `count` → `COUNT(col)`; `sum` → `SUM(col)`; `min` / `max` → `MIN(col)` /
  `MAX(col)`; `avg` and `mean` → `AVG(col)`; `nunique` →
  `COUNT(DISTINCT col)`; `range` → `MAX(col) - MIN(col)`.

```python
result = ctx.groupby("region").agg({"sales": ["sum", "mean", "nunique"]})
```

### Spread: `std`, `var`, `sem`

Population (not sample) statistics: `STDDEV_POP(col)` / `VAR_POP(col)` on
PostgreSQL and DuckDB, `stddevPop(col)` / `varPop(col)` on ClickHouse.
`sem` is `stddev_pop / SQRT(COUNT(col))`.

```python
result = ctx.groupby("region").std("score")
result = ctx.groupby("region").var("score")
result = ctx.groupby("region").sem("score")
```

### `product`

Group-wise product via `EXP(SUM(LN(NULLIF(col, 0))))` (ClickHouse:
`exp(sum(ln(nullIf(col, 0))))`). Zeros are skipped rather than zeroing the
group.

```python
result = ctx.groupby("region").product("sales")
```

### `median`, `mode`

Backend-specific implementations: `median` uses
`PERCENTILE_CONT(0.5) WITHIN GROUP` on PostgreSQL, `MEDIAN(col)` on
DuckDB, and `median(col)` on ClickHouse. `mode` uses `MODE() WITHIN
GROUP` on PostgreSQL, `MODE(col)` on DuckDB, and `topK(1)(col)[1]`
(approximate) on ClickHouse.

```python
result = ctx.groupby("region").mean("sales")
```

## Map Feature Back (`map_feature`)

With `map_feature=True`, the new `<column>_<stat>` columns are LEFT JOINed
back onto the original table — every original row gains its group's value.
Only the feature columns are added; group keys are already on the original
table. The temporary group table is dropped and the result is returned
row-aligned with the source.

The cache stores a source `ref`, not the intermediate group table. Without
`map_feature`, the aggregate is returned as an `actual` payload and no table
is retained.

```python
ctx["sales_sum"] = ctx.groupby("region").agg({"sales": ["sum"]}, map_feature=True)
# original table now has: region, sales, sales_sum

ctx["sales_sum"] = ctx.groupby("region").sum("sales", map_feature=True)
# same row-aligned mapping for a single-statistic builder call
```

```python
result = await ctx.aagg(
    group_cols=["region", "month"],
    agg_dict={"sales": ["sum"], "age": ["max"]},
    map_feature=True,
)
```

Rules:

- A repeated identical call re-runs cleanly (its own columns are dropped and
  re-added). This also holds in non-deep mode, which saves nothing.
- If the column name already exists from anything else, the call fails with
  an error — drop or rename it first.
- Backend swaps keep the original table name: DuckDB `CREATE OR REPLACE`,
  PostgreSQL create-swap-rename, ClickHouse atomic `EXCHANGE TABLES`.

## Event Rate

Grouped event rate per time unit. Returns one row per group with `cnt`
(group size) and `event_rate`. Groups whose timestamps are all identical
(or a single row) yield `0.0` instead of dividing by zero.

```python
result = ctx.groupby("region").event_rate("event_time", unit="day")
result = ctx.aevent_rate(
    group_cols=["region"], datetime_col="event_time", unit="hour"
)
```

!!! note
    A flat `ctx.event_rate(...)` resolves to the ungrouped
    `StatsWrapper.event_rate(column, unit)` (it is registered first). The
    grouped form above is only reachable through the `groupby(...)`
    builder or `GroupByStatsWrapper` directly.

## Return Values and Errors

On a `ContextManager`, public methods return the resulting **DataFrame**
directly. Calling the wrapper class directly (or using a builder's terminal
method) returns the raw operation envelope:

```python
{
    "is_error": False,
    "message": "Group-by aggregation on ['sales']",
    "result": <pandas.DataFrame>,
    "new_table": "ab12CD__op_1",
    "new_columns": ["sales_sum", "sales_mean"],
    "group_cols": ["region"],
    "agg_spec": {"sales": ["sum", "mean"]},
}
```

Invalid operations surface as `OperationError` when the envelope is
unwrapped (e.g. via a `ContextManager`): a missing group-by column, an
empty `agg_dict`, an unknown statistic, or a missing value column. When
inspecting the raw envelope, check `is_error` / `error_message` instead.

## Generated Tables

Every group-by operation is non-destructive to the source upload table. It
creates a new cache table holding one row per group, then returns a
preview of it:

- **PostgreSQL / DuckDB:** `CREATE TABLE … AS SELECT <groups>,
  <aggregates> … GROUP BY …`.
- **ClickHouse:** `CREATE TABLE … ENGINE = MergeTree() ORDER BY tuple() AS
  SELECT … GROUP BY …`.

Output names chain via the cache registry (`<table>__op_<n>`); an
explicit `new_table` is sanitized and deduplicated with a numeric suffix on
collision. Operations apply `@record_call`, so repeat calls are recorded in
the cache registry.

## Backend Behavior

Group-by stats support DuckDB, PostgreSQL, and ClickHouse:

- Identifiers are sanitized and quoted before SQL is generated.
- `group_cols` may be a single column or a list; at least one is required.
- Backend dialect differences (`std`/`var`/`sem`, `product`, `median`,
  `mode`, event-rate epoch extraction) are handled per backend.
- The per-backend SQL is locked by
  `tests/unit/test_groupby_stats_sql_fingerprint.py` (6 scenarios × 3
  backends).

## Errors

Group-by methods raise `OperationError` (once unwrapped) for validation or
backend failures:

- No group-by column, or an empty `agg_dict` / no valid aggregate
  expressions.
- Unknown statistic name.
- Missing group, value, or datetime column.
- Missing `backend` / `data_id` at the ops layer, or an unsupported backend.

## API Reference

::: memframe.wrappers.analytix.groupby_stats.GroupByStatsWrapper
    options:
      show_root_heading: true
      show_root_full_path: true
      members:
        - aagg
        - agg
        - aevent_rate
        - event_rate
        - groupby

::: memframe.wrappers.analytix.groupby_stats.GroupByWrapper
    options:
      show_root_heading: true
      show_root_full_path: true
      members:
        - aagg
        - agg
        - asum
        - sum
        - amean
        - mean
        - amin
        - min
        - amax
        - max
        - acount
        - count
        - amedian
        - median
        - amode
        - mode
        - astd
        - std
        - avar
        - var
        - asem
        - sem
        - anunique
        - nunique
        - arange
        - range
        - aproduct
        - product
        - aevent_rate
        - event_rate
