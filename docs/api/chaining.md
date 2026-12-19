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
- Column assignment adopts a single generated column under a chosen name:

  ```python
  result = (
      ctx.chain()
      .assign("double", "mul", "score", 2)
      .assign("filled", "fillna", "score", method="mean")
      .filter("double >= 40")
      .mean("filled")
      .run()
  )
  ```

  The assigned name is visible to following steps; the source dataset is not
  modified. Reserved names and operations that do not generate exactly one
  column raise `OperationError`.
- Terminal operations: statistics, reports, and plots are returned by the
  final `.run()`/`.arun()` call. Putting a non-table result in the middle of a
  chain raises `OperationError`.

Branches reuse an earlier chain handle; each `run()` executes independently:

```python
base = ctx.chain().filter("region == 'North'")
top = base.head(5).run()
summary = base.describe().run()
```

`run_many()` / `arun_many()` runs several branches in one session and
materializes shared intermediate prefixes only once (branches still execute on
isolated copies, so a mutating step in one branch cannot leak into another):

```python
base = ctx.chain().filter("region == 'North'")
left = base.head(5).mean("salary")
right = base.tail(5).mean("salary")
left_result, right_result = left.run_many(right)
```

`collect()` / `acollect()` materializes the final table as a persistent
registered dataset and returns its `ContextManager` (terminal non-table chains
raise `OperationError`):

```python
kept = ctx.chain().filter("region == 'North'").head(100).collect()
kept.head()
```

## Limits

- Read-only chains (validated against an explicit allowlist) run against the
  source through a temporary cache alias without copying it. Mutating or
  unknown operations snapshot the source server-side. All temporary
  datasets/tables/cache rows are dropped when the call finishes; `run_many`
  additionally copies branch entry tables to keep shared snapshots isolated.
- Cross-run chain snapshots are keyed by source fingerprint/epoch; edits made
  outside memFrame that keep row count and column set unchanged are not
  detected (same limitation as the existing cache).

## Caching

Each chain runs under a temporary dataset id, so existing `@record_call`
caching stores intermediate references and payloads for the chain and cleans
them up afterward. The source dataset's cache rows and epoch are untouched.

Materialized intermediate nodes are also snapshotted in
`memframe_csv_registry.memframe_chain_snapshots` and `memframe_cache`
(`mfsnap_*`). Repeating a chain (or a branch sharing a prefix) reuses snapshots
while the source fingerprint and cache epoch are unchanged. Snapshots are
removed by `chain.clear_cache()`, source cache clear, or source dataset delete.
