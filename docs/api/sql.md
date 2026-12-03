# SQL Runner

`ctx.run_sql` executes one SQL statement against the active dataset and shapes
the result into a scalar, list, or DataFrame.

```python
ctx.run_sql("SELECT count(*) FROM {table} WHERE score > 80")
```

Every method has an async twin:

```python
await ctx.arun_sql("SELECT count(*) FROM {table}")
```

Root-level `mf.run_sql` is not part of this release yet.

## API

| Synchronous | Asynchronous | Purpose |
| --- | --- | --- |
| `ctx.run_sql(sql, params=None, *, shape="auto", allow_write=False, refresh=False)` | `await ctx.arun_sql(...)` | Run SQL against the active dataset |
| `ctx.clear_cache()` | `await ctx.aclear_cache()` | Clear the dataset cache |

## `{table}` placeholder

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

Read results are cached through the normal memFrame cache. A dataset change
invalidates them.

- `refresh=True` clears the dataset cache before executing:

```python
ctx.run_sql("SELECT count(*) FROM {table}", refresh=True)
```

- Clear manually:

```python
ctx.clear_cache()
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
```

## Notes

- `run_sql` does not rewrite parameter placeholders.
- `run_sql` does not parse or validate the SQL beyond one-statement and
  read-only checks.
- `client.pyi` does not include `run_sql` yet (pre-existing stub gap).
