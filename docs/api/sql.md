# SQL Runner

`run_sql` executes one SQL statement against the connected backend and shapes
the result into a scalar, list, or DataFrame.

```python
# Dataset-bound: {table} resolves to the active table
ctx.run_sql("SELECT count(*) FROM {table} WHERE score > 80")

# Root: fully qualified SQL
mf.run_sql("SELECT count(*) FROM analytics.public.events")
```

Every method has an async twin:

```python
await ctx.arun_sql("SELECT count(*) FROM {table}")
await mf.arun_sql("SELECT count(*) FROM analytics.public.events")
```

## API

| Synchronous | Asynchronous | Purpose |
| --- | --- | --- |
| `ctx.run_sql(sql, params=None, *, shape="auto", allow_write=False, refresh=False, deep_cache=None)` | `await ctx.arun_sql(...)` | Run SQL against the active dataset |
| `mf.run_sql(sql, params=None, *, shape="auto", allow_write=False, refresh=False, deep_cache=None)` | `await mf.arun_sql(...)` | Run SQL against the connected database |
| `ctx.clear_cache()` | `await ctx.aclear_cache()` | Clear the dataset cache |
| `mf.clear_sql_cache()` | `await mf.aclear_sql_cache()` | Clear root `mf.run_sql` results |
| `mf.clear_cache()` | `await mf.aclear_cache()` | Clear the dataset cache, or root SQL cache when no dataset is active |

## `{table}` on a dataset context

`ctx.run_sql` reads the active table and schema from the context and replaces
`{table}` with the fully qualified, quoted table:

```python
ctx.run_sql("SELECT count(*) FROM {table}")
# -> SELECT count(*) FROM "memframe_upload"."AbC123__base"

ctx.run_sql(
    "WITH recent AS (SELECT * FROM {table} WHERE ts >= '2024-01-01') "
    "SELECT count(*) FROM recent"
)
```

- `{table}` may appear more than once.
- It is not replaced inside strings, comments, or PostgreSQL dollar-quoted
  strings.
- **Pass a plain string, not an f-string.** An f-string tries to resolve
  `{table}` in Python before memFrame sees it.
- It also works for merge/filter override contexts; the placeholder resolves to
  the result table.
- With `allow_write=True`, `DELETE FROM {table}` and friends work normally.

## Root `mf.run_sql`

`mf.run_sql` has no active table, so it does not bind `{table}`. Use fully
qualified names:

```python
mf.run_sql("SELECT count(*) FROM analytics.public.events")
mf.run_sql("SELECT current_database()")
```

A `{table}` placeholder in root mode raises an `OperationError`.

## Result shapes

`shape="auto"` (default):

| Result | Returned as |
| --- | --- |
| 1 row × 1 column | Python scalar |
| N rows × 1 column | `list` of scalars |
| 1 row × N columns | one-row `DataFrame` |
| N rows × N columns | `DataFrame` |
| 0 rows | empty `DataFrame` |

Empty results have no reliable column metadata on PostgreSQL/ClickHouse, so
they return an empty DataFrame. Use `shape="list"` when you want `[]`:

```python
ctx.run_sql("SELECT id FROM {table} WHERE 1 = 0", shape="list")   # []
```

Explicit shapes:

| `shape` | Behaviour |
| --- | --- |
| `"auto"` | table above |
| `"df"` | always a DataFrame |
| `"scalar"` | require exactly 1 row and 1 column |
| `"list"` | require exactly one column |

```python
ctx.run_sql("SELECT count(*) FROM {table}", shape="df")
```

## Parameters

`params` are passed through to the backend, so use its native placeholder
style:

```python
# DuckDB / ClickHouse
ctx.run_sql("SELECT name FROM {table} WHERE id = ?", params=(42,))

# PostgreSQL
ctx.run_sql("SELECT name FROM {table} WHERE id = $1", params=(42,))
```

`params` must be a list or tuple.

## Reads and writes

Read-only statements are allowed by default:
`SELECT`, `WITH`, `SHOW`, `DESCRIBE`, `EXPLAIN`, and `VALUES`.

```python
ctx.run_sql("SELECT * FROM {table} LIMIT 5")
```

Writes require `allow_write=True`:

```python
ctx.run_sql("DELETE FROM {table} WHERE score < 0", allow_write=True)
```

Only one statement is allowed per call; a single trailing `;` is fine.

> `run_sql` accepts arbitrary SQL. The read-only check is a convenience guard,
> not a security boundary. Use a read-only database role for untrusted input.

## Caching

Read results are cached through the normal memFrame cache.

- `ctx.run_sql` uses the dataset cache. A dataset change invalidates it.
- `mf.run_sql` uses a synthetic cache scope. It has no table fingerprint, so it
  stays cached until you clear it.
- `deep_cache` overrides `MemFrame(deep_cache=...)` for this call:

```python
# Initialised with deep_cache=True:
ctx.run_sql("SELECT count(*) FROM {table}", deep_cache=False)

# Initialised with deep_cache=False:
ctx.run_sql("SELECT count(*) FROM {table}", deep_cache=True)
```

| `MemFrame(deep_cache=...)` | `run_sql(deep_cache=...)` | Result |
| --- | --- | --- |
| `True` / `None` | `None` | deep cache |
| `True` / `None` | `False` | no deep cache for this call |
| `False` | `None` | no deep cache |
| `False` | `True` | deep cache for this call |

- `refresh=True` clears the relevant scope before executing:

```python
ctx.run_sql("SELECT count(*) FROM {table}", refresh=True)
mf.run_sql("SELECT count(*) FROM analytics.public.events", refresh=True)
```

Clear manually:

```python
ctx.clear_cache()
mf.clear_sql_cache()
mf.clear_cache()      # also clears root SQL cache when no dataset is active
```

Writes are not cached and bump the dataset cache epoch.

## Examples

```python
# Scalar
count = ctx.run_sql("SELECT count(*) FROM {table}")

# List
ids = ctx.run_sql("SELECT id FROM {table} ORDER BY id")

# DataFrame
frame = ctx.run_sql("SELECT region, sum(sales) AS total FROM {table} GROUP BY region")

# One row, multiple columns -> one-row DataFrame
row = ctx.run_sql("SELECT * FROM {table} LIMIT 1")

# Explicit DataFrame
frame = ctx.run_sql("SELECT count(*) FROM {table}", shape="df")

# CTE
ctx.run_sql(
    "WITH recent AS (SELECT * FROM {table} WHERE ts >= '2024-01-01') "
    "SELECT count(*) FROM recent"
)

# Root database query
mf.run_sql("SELECT current_database()")
```

## Notes

- `run_sql` does not rewrite parameter placeholders.
- `run_sql` does not parse or validate the SQL beyond one-statement and
  read-only checks.
- `client.pyi` does not include `run_sql` yet (pre-existing stub gap).
