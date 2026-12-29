# SQL Builder

> **Example data:** the setup block below creates its own in-memory DuckDB
> dataset with memFrame-native dict input, so every example on this page runs
> top to bottom.

`MemFrame(..., sql_builder=True)` switches memFrame into compile-only mode.
Analytics calls return plain, standalone SQL strings instead of executing SQL
or mutating the source dataset. Nothing is written to the source table, cache
registry, or cache schema, and compilation uses only read-only schema/type
metadata — it never scans table data.

The generated SQL is one statement per operation or chain. Paste it directly
into a DuckDB, PostgreSQL, or ClickHouse client, or execute it with
`mf.run_sql(...)` in the active connection.

## Setup

```python
import asyncio
import datetime

from memframe import MemFrame
from memframe.exceptions import OperationError

mf = MemFrame(
    connection_type="local",
    connection_params={"db_path": ":memory:"},
    renderer="pandas",
    sql_builder=True,
)
mf.connect()

ctx = mf.DataFrame(
    {
        "id": [1, 2, 3, 4],
        "grp": ["a", "b", "a", "b"],
        "x": [10.0, 20.0, 30.0, 40.0],
        "y": [1.0, 2.0, 3.0, 4.0],
        "created_at": [
            datetime.datetime(2024, 1, 1),
            datetime.datetime(2024, 1, 15),
            datetime.datetime(2024, 2, 1),
            datetime.datetime(2024, 2, 15),
        ],
    },
    filename="sql_builder_sales",
)
```

## Direct Compilation

Calling an analytics method on `ctx` returns SQL text; it does not return a
DataFrame.

```python
filtered_sql = ctx.filter("x >= 20")
print(filtered_sql)

result = mf.run_sql(filtered_sql)
print(result)
```

`run_sql` stays a raw SQL executor in both modes, so it can execute any
compiled statement:

```python
print(mf.run_sql(ctx.head(2)))
```

## Chaining

`ctx.chain()` records lazy operations and compiles the whole path into one
CTE-based statement. `.to_sql()` and `.ato_sql()` are always available;
`.run()` and `.arun()` also return SQL in builder mode, while `.collect()`
raises an error because it would materialize a dataset.

```python
chain = ctx.chain().filter("x >= 20").bin("x", bins=2).head(2)
chained_sql = chain.to_sql()
print(chained_sql)

print(mf.run_sql(chained_sql))
```

```python
print(chain.run() == chain.to_sql())
print(asyncio.run(chain.arun()) == chain.to_sql())
```

Branches compile to separate standalone statements while sharing the lazy
graph definition:

```python
base = ctx.chain().filter("x >= 20")
branch_sqls = base.run_many(base.head(1), base.head(2))
for sql in branch_sqls:
    print(sql)
```

```python
try:
    base.collect()
except OperationError as exc:
    print(exc)
```

## Supported Operations

All compiled operations are read-only projections or aggregations:

- Selection, filtering, sorting, sampling, slicing, `iloc`/`at`/`iat`, `asof`
- Arithmetic, comparison, cumulative, rolling/expanding/EWM windows
- Cleaning: missing-value filling, outlier/clip handling, type conversion,
  duplicate removal, categorical/datetime cleaning
- Datetime extraction, flooring, offsets, truncated resampling, formatting
- Statistics, grouped aggregates/windows/cumulative/fillna
- Transform scaling, binning, polynomial/interaction composition, label,
  ordinal, frequency, target, binarize, cyclical, and mapped expressions
- Merge/join/concat across dataset contexts
- Reshape `explode`, `melt`, `rank`, and `groupby_rank`
- Inspection summaries: `info`, `describe`, `null_analysis`, data-quality
  reports, `full_table`, `values`
- Read-only projections for `rename`, `astype`, `insert`, and `update`

Operations that normally mutate a table compile to a `SELECT` projection over
the source instead of running DDL or DML:

```python
print(mf.run_sql(ctx.groupby("grp").sum("x")))
print(mf.run_sql(ctx.agg(group_cols="grp", agg_dict={"x": ["sum", "mean"]})))
print(mf.run_sql(ctx.describe()))
print(mf.run_sql(ctx.rename({"grp": "group"})))
print(mf.run_sql(ctx.astype(dtype_map={"x": "int", "id": "str"})))
print(mf.run_sql(ctx.insert("weight", [0.5, 1.5, 2.5, 3.5])))
```

Direct and fluent window entry points both compile:

```python
print(mf.run_sql(ctx.rolling(column="x", window=2, func="mean", order_by="id")))
print(mf.run_sql(ctx.on("x").rolling(2, min_periods=1).sum(order_by="id")))
print(mf.run_sql(ctx.on("x").expanding(min_periods=2).mean(order_by="id")))
print(mf.run_sql(ctx.on("x").ewm(span=2).mean(order_by="id")))
```

```python
other = mf.DataFrame(
    {"grp": ["a", "b"], "quota": [100.0, 200.0]},
    filename="sql_builder_quota",
)
joined_sql = ctx.join(other, on="grp", how="left")
print(mf.run_sql(joined_sql))

melt_sql = ctx.melt(id_vars=["id", "grp"], value_vars=["x", "y"])
print(mf.run_sql(melt_sql))
```

Transform and cleaning calls also return projections without changing the
source columns:

```python
print(mf.run_sql(ctx.fillna("x", value=0, method="constant")))
print(mf.run_sql(ctx.scale("x")))
print(mf.run_sql(ctx.ordinal_encode("grp")))
print(mf.run_sql(ctx.cyclical_encode("created_at", features=["month", "dow"])))
```

## Unsupported Surfaces

Some operations cannot be represented as a static read-only select because
their result shape or validation depends on scanning data, or because they are
administrative/streaming surfaces. These fail with a clear `OperationError`
rather than silently executing:

- Data-dependent column-shaping operations: `onehot`/`get_dummies`, `pivot`,
  `pivot_table`, `crosstab`, `transpose`
- Plots and database index/DDL administration
- Chunked streaming (`chunk_size`), `filter(create_flag=True)`,
  `interpolate` limit options, and time-based windows
- In-place assignment (`ctx["col"] = ...` / `ctx.aset(...)`) and cache
  administration; use `ctx.insert(...)` or `chain().assign(...)` for
  read-only SQL instead
- Chain `.collect()` / materialization

```python
try:
    ctx.onehot("grp")
except OperationError as exc:
    print(exc)

try:
    ctx["new_col"] = [1, 2, 3, 4]
except OperationError as exc:
    print(exc)
```

## Dialects

The compiler emits dialect-appropriate quoting, casts, aggregate functions,
and window syntax for DuckDB, PostgreSQL, and ClickHouse based on the
connected backend. The returned strings are plain SQL, so they can also be
copied directly into the corresponding database client.

```python
mf.close()
```
