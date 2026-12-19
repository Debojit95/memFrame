# Chaining

`ctx.chain()` records a lazy chain over the active dataset. Nothing runs until
`run()` (sync) or `arun()` (async) is called. Execution uses an isolated
working copy of the source, so derived-column operations never modify the
original dataset.

```python
result = (
    ctx.chain()
    .filter("region == 'North'")
    .head(100)
    .mean("salary")
    .run()
)
```

```python
result = await (
    ctx.chain()
    .filter("region == 'North'")
    .head(100)
    .mean("salary")
    .arun()
)
```

## Supported chains

- Preview-only relations that are materialized for the next step:
  `filter`, `head`, `tail`, `select_dtypes`, `get`, `sample`, `asof`.
- Table-producing operations: `drop`, `dropna`, `drop_duplicates`, `isna`,
  `notna`, `duplicated`, `iloc`, `sort_values`, `merge`, `join`, `concat`, and
  reshape operations (`melt`, `pivot`, `explode`, ...).
- Derived-column operations: arithmetic, cleaning, datetime, cumulative,
  window, comparison, and transform operations. Generated columns are visible
  to following steps in the chain only.
- Group-by builder and `dt` namespace:

  ```python
  grouped = ctx.chain().groupby("region").mean("sales", map_feature=True).head(5).run()
  rolling = (
      ctx.chain()
      .groupby("region")
      .rolling(3, order_by="date")
      .mean("sales")
      .head(10)
      .run()
  )
  years = ctx.chain().dt.year("date").mean("dt_date_year").run()
  ```

- `Chain` handles can be passed as the right side of `merge`/`join` or inside
  the `concat` list; the branch is materialized for the join and cleaned up
  afterward.
- Terminal operations: statistics, reports, and plots are returned by the
  final `.run()`/`.arun()` call. Putting a non-table result in the middle of a
  chain raises `OperationError`.

Branches reuse an earlier chain handle; each `run()` executes independently:

```python
base = ctx.chain().filter("region == 'North'")
top = base.head(5).run()
summary = base.describe().run()
```

## Limits

- Column assignment is not chainable yet (use a generated column name or a
  direct context assignment).
- Chain execution snapshots the source dataset server-side and drops all
  temporary datasets/tables/cache rows when the call finishes.

## Caching

Each chain runs under a temporary dataset id, so existing `@record_call`
caching stores intermediate references and payloads for the chain and cleans
them up afterward. The source dataset's cache rows and epoch are untouched.
