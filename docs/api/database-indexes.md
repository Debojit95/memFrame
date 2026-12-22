# Indexing Overview

> **Example data:** index examples use `customers_ctx` defined below; the
> rest of the API docs use the shared [Example Data](example-data.md) `ctx`.


memFrame manages **real database indexes**. There is no pandas-style logical
index and no index metadata in `memframe_csv_registry`: the backend catalog is
the source of truth. Indexes are created, listed, and dropped with ordinary
DDL on the active dataset's table.

Index examples use a small `customers` dataset:

```python
import datetime

# Sample data: memFrame-native dict input.
customers_ctx = mf.DataFrame(
    {
        "customer_id": [101, 102, 103],
        "name": ["Alice", "Bob", "Cara"],
        "email": ["alice@example.com", "bob@example.com", "cara@example.com"],
        "status": ["active", "inactive", "active"],
        "tenant_id": [1, 1, 2],
        "created_at": [
            datetime.datetime(2024, 1, 1),
            datetime.datetime(2024, 2, 1),
            datetime.datetime(2024, 3, 1),
        ],
    },
    filename="customers",
)

customers_ctx.create_index(columns=["created_at"], name="idx_created")
customers_ctx.list_indexes()
customers_ctx.drop_index("idx_created")
```

Every method has an asynchronous twin: `acreate_index`, `adrop_index`,
`alist_indexes`, `aindex_capabilities`. Index operations are **not cached** and
do not create cache tables. Dropping a dataset/table drops its indexes with it;
synced external tables keep their indexes.

## Choose an index

Start with the backend's capabilities instead of guessing:

```python
caps = customers_ctx.index_capabilities()
print(caps["backend"], caps["default_index_type"])
print(caps["index_types"].keys())
print(caps["supports"])
```

`index_capabilities()` returns the accepted `index_type` values, the features
each one supports, and backend-level flags such as `physical_order_by` and
`zonemap_automatic`.

| Need | DuckDB | PostgreSQL | ClickHouse |
| --- | --- | --- | --- |
| Point lookup | ART | B-tree / hash | skipping index or projection |
| Range / time filters | zonemap (automatic) | B-tree / BRIN | `ORDER BY` / projection |
| Unique enforcement | unique ART | unique B-tree | not supported |
| Text contains / full-text | — | GIN + trigram/tsvector | `tokenbf_v1` / `ngrambf_v1` / `text` |
| JSON / array membership | — | GIN | — |
| Partial index | — | `where` | — |
| Covering index | — | `include` | — |
| Physical sort order | — | `CLUSTER` (not exposed) | `set_order_by` rebuild |

### Operation matrix

Indexes follow the SQL shape memFrame generates, not the method name.
`filter` is a `WHERE`, `sort_values` is an `ORDER BY`, `merge` is a `JOIN`,
`rolling`/`cumsum` are window frames, and cleaning/transform calls are writes.

| memFrame operation | SQL shape | DuckDB | PostgreSQL | ClickHouse |
| --- | --- | --- | --- | --- |
| `filter("id = 5")`, short `IN` | `WHERE id = 5` | ART only if very selective (often still a scan) | btree, or hash for equality only | `set(N)` / `bloom_filter`, or `ORDER BY` prefix |
| `filter("ts BETWEEN ...")` | range `WHERE` | zonemap (automatic) | btree; BRIN for huge append-only tables | `ORDER BY` prefix; `minmax` |
| `filter("name LIKE 'ab%'")` | prefix `LIKE` | — | btree with `text_pattern_ops` (not exposed) | `text` / `tokenbf_v1`; `ORDER BY` if it is the key |
| `filter("name LIKE '%ab%'")` | substring `LIKE` | — | GIN + `pg_trgm` (not exposed) | `ngrambf_v1` / `tokenbf_v1` / `text` |
| JSON / array membership | `@>`, `&&`, `?` | — | GIN (default jsonb/array opclass) | no native index; projection on an expression |
| `sort_values(...)` | `ORDER BY` | — (ART never provides order) | btree matching the order | physical `ORDER BY` / projection |
| `merge(other, on=...)` | `JOIN ... ON` | — (hash join; ART does not affect joins) | btree/hash on the inner join key | hash join; indexes help the scan side only |
| `groupby(...).sum(...)` | `GROUP BY` | — | btree sometimes helps; hash aggregate wins | `ORDER BY` prefix on the group keys |
| `rolling`, `cumsum`, `groupby().cum*` | window frame | — | btree on `(partition..., order)` | `ORDER BY` key / projection |
| `mean` / `sum` / `min` / `max` | aggregate | zonemap helps `min`/`max` | btree/BRIN helps `min`/`max` | primary key/projection helps `min`/`max` |
| `value_counts`, `distinct` | `GROUP BY` / `DISTINCT` | — | btree can help ordered distinct | `ORDER BY` prefix |
| `head(n)`, column selection | `LIMIT` / projection | — | only with a matching `ORDER BY` | only with `ORDER BY` |
| `fillna`, `clip`, `map`, scalers | `UPDATE` / rewrite | —; indexes slow the write | —; indexes slow the write | —; mutations rewrite parts |
| unique / dedupe | unique constraint | unique ART | unique btree | no unique secondary index |

Two memFrame-specific notes:

- `filter` and `sort_values` materialize a small selection and join back on
  `_mf_idx`. The index helps the first `WHERE`/`ORDER BY` scan, not that
  internal join; `_mf_idx` is not a database index.
- `merge` creates a new table. Indexes on the source tables help the join; the
  merged result starts unindexed.

### Index type cheat sheet

| Index | Accelerates | Does not accelerate |
| --- | --- | --- |
| DuckDB ART | very selective equality/`IN`; uniqueness | sorting, joins, aggregation, `LIKE` |
| DuckDB zonemap | range filters, `min`/`max` | point lookups, sorting, joins |
| PostgreSQL btree | equality, range, `ORDER BY`, grouped order, merge join, `min`/`max` | substring `LIKE`, JSON/array, low selectivity |
| PostgreSQL hash | equality only | range, sort, unique |
| PostgreSQL GIN | JSONB/array/`tsvector`/trigram | ordinary scalar equality/range |
| PostgreSQL GiST / SP-GiST | geometry, text search, nearest-neighbour | plain B-tree workloads |
| PostgreSQL BRIN | huge physically ordered range/`min`/`max` | point lookups |
| ClickHouse `ORDER BY` | prefix ranges, grouping, sorting, windows | non-prefix filters, hash joins |
| ClickHouse skipping | granule pruning for filters | sorting, joins, grouping |
| ClickHouse projection | alternate order, part pruning | joins, uniqueness |

See [Index Benefits: Try It Yourself](index-benefits.md) for a runnable
Jupyter walkthrough that creates indexes with the memFrame API and times the
operations that benefit on DuckDB, PostgreSQL, and ClickHouse.

Decision tree:

1. **Small table?** Do not index it; a scan is cheaper than the write cost.
2. **Point lookup?** ART (DuckDB), B-tree or hash (PostgreSQL), a skipping
   index for selective filters or a projection for repeated access patterns
   (ClickHouse).
3. **Range or time filter?** B-tree, or BRIN for large append-only PostgreSQL
   tables; ClickHouse `ORDER BY` or a projection.
4. **Uniqueness required?** Unique ART (DuckDB) or unique B-tree (PostgreSQL).
   ClickHouse has no unique secondary index.
5. **Text search?** GIN with trigram/tsvector (PostgreSQL);
   `tokenbf_v1`/`ngrambf_v1`/`text` (ClickHouse).
6. **Huge append-only table?** BRIN (PostgreSQL) or ClickHouse `ORDER BY`,
   which is cheaper to maintain than many secondary indexes.

### When not to index

- Low-selectivity predicates (the planner scans anyway).
- Large analytical scans and full-table aggregations.
- Tiny tables.
- Write-heavy tables: every index adds write amplification and storage.
- Duplicate or prefix-redundant indexes.
- ClickHouse: do not reach for skipping indexes before choosing the native
  types, the `ORDER BY` key, and materialized views.

### What an index costs

- **Writes:** each insert/update maintains every index.
- **Storage:** index pages, plus the projection/skipping metadata.
- **Creation time:** proportional to table size; PostgreSQL `CONCURRENTLY`
  avoids blocking writers but takes longer.
- **Memory:** DuckDB ART indexes must fit in memory during creation.
- **ClickHouse mutations:** `MATERIALIZE INDEX/PROJECTION` rewrites existing
  parts and is expensive; `materialize=False` defers it.

## Public API

| Synchronous | Asynchronous | Purpose |
| --- | --- | --- |
| `create_index(columns=None, name=None, unique=False, if_not_exists=True, ...)` | `await acreate_index(...)` | Create a backend-native index |
| `drop_index(name, if_exists=True, concurrently=False)` | `await adrop_index(...)` | Drop an index |
| `list_indexes()` | `await alist_indexes()` | Read the backend catalog |
| `index_capabilities()` | `await aindex_capabilities()` | Discover index types and features |
| `set_order_by(columns, primary_key=None, dry_run=True, ...)` | `await aset_order_by(...)` | ClickHouse-only physical ORDER BY rebuild |

`index_type` is the canonical vocabulary on every backend. `method` remains a
PostgreSQL-only alias; passing both with different values is an error.
Unsupported options or types return an `OperationError` that lists what the
backend accepts.

## Verify an index is used

Do not assume an index helped; measure the plan before and after. Keep the data
and the query fixed, and compare plans rather than wall-clock times.

```sql
-- DuckDB
EXPLAIN ANALYZE SELECT * FROM customers WHERE customer_id = 102;

-- PostgreSQL
EXPLAIN (ANALYZE, BUFFERS)
SELECT * FROM customers WHERE status = 'active' AND tenant_id = 1;

-- ClickHouse
EXPLAIN indexes = 1
SELECT * FROM events WHERE user_id = 42;
```

PostgreSQL also exposes usage counters:

```sql
SELECT indexrelname, idx_scan, idx_tup_read
FROM pg_stat_user_indexes
WHERE relname = 'customers';
```

ClickHouse records projections and skip indexes in `system.query_log`
(`projections`, `used_indexes`). An index the planner never chooses is pure
write cost; drop it.

## DuckDB

DuckDB has two index types:

- **Min-max (zonemap)** indexes are created automatically for all general
  columns. You do not need to create them.
- **ART** indexes speed up point and highly selective (`< 0.1%`) lookups.
  They are persisted on disk, but must fit in memory during creation. They
  slow down loads and updates.

`create_index` creates an ART index. `index_type="art"` is the canonical name;
`index_type="auto"` is an alias for it. DuckDB has no `CONCURRENTLY`, partial
indexes, covering `INCLUDE`, or alternative index methods. `analyze=True` is
rejected because DuckDB has no `ANALYZE` step for indexes.

```python
customers_ctx.create_index(columns=["customer_id"], name="idx_customer")
customers_ctx.create_index(columns=["email"], name="idx_email", unique=True)
customers_ctx.create_index(columns=["tenant_id", "created_at"], name="idx_tenant_time")
customers_ctx.create_index(columns=["email"], index_type="art")
customers_ctx.create_index(columns=["email"])          # generated name: <table>_email_idx
```

- `UNIQUE` is enforced by DuckDB for existing and future rows.
- `list_indexes()` reports ART indexes with `index_type="art"` and their
  indexed `columns`; constraint-backed indexes are marked
  `source="constraint"` and `droppable=False`.
- Index names are schema-scoped. `CREATE INDEX` cannot schema-qualify the name;
  the index is created in the table's schema. `DROP INDEX` is schema-qualified.
- `IF NOT EXISTS` still attempts the build before checking existence, so
  memFrame checks the catalog first.
- Min-max/zonemap indexes are automatic; `create_index` never creates them.

## PostgreSQL

PostgreSQL supports real secondary indexes: B-tree, hash, GIN, GiST, SP-GiST,
BRIN, composite keys, uniqueness, expression keys, partial predicates, and
covering columns.

```python
customers_ctx.create_index(columns=["tenant_id", "created_at"], name="idx_tenant_time")
customers_ctx.create_index(columns=["email"], name="idx_email", unique=True)
customers_ctx.create_index(
    columns=["customer_id"], name="idx_active_customer",
    where="status = 'active'",          # partial index
    include=["name"],                   # covering index
)
customers_ctx.create_index(
    columns=["created_at"], name="idx_created_brin",
    index_type="brin",                  # canonical; method="brin" still works
)
customers_ctx.create_index(
    columns=["customer_id"], name="idx_customer_concurrent",
    concurrently=True,                   # avoids blocking writes
)
customers_ctx.create_index(
    expression="lower(email)", name="idx_email_lower",
)
customers_ctx.create_index(
    expression="to_tsvector('simple', name)",
    index_type="gin", name="idx_name_tsv",
)
customers_ctx.create_index(
    columns=["customer_id"], name="idx_analyzed", analyze=True,
)
```

- **Column order matters.** Put equality columns first, then range/sort
  columns. An index on `(a, b, c)` serves `a`, `a,b`, and `a,b,c`; it does not
  serve `b` alone on pre-PG18.
- `index_type` accepts `btree` (default), `hash`, `gin`, `gist`, `spgist`,
  `brin`. `method` is a deprecated alias; passing both with different values is
  an error.
- **Expressions:** pass `columns` **or** `expression`, not both. The expression
  is raw SQL and must be parenthesized-safe; it is wrapped in parentheses in
  the DDL. Generated names use an expression slug plus a short hash, so two
  different expressions never collide.
- `unique=True` requires `btree`.
- `include` is supported by `btree`, `gist`, and `spgist`; it adds non-key
  columns for index-only scans.
- `where` is a raw SQL predicate. It must match the query predicate for the
  planner to use the index.
- `CONCURRENTLY` cannot run inside a transaction. memFrame does not wrap index
  operations in a transaction. A cancelled/failed concurrent build can leave an
  INVALID index; `list_indexes()` reports `valid`.
- `analyze=True` runs `ANALYZE <table>` after creation and returns
  `analyzed=True`; an `ANALYZE` failure is reported as `analyze_error` without
  hiding the created index.
- `list_indexes()` reports the indexed `columns`, `expression`, `include`, and
  `index_type` from `pg_index`.
- Index names are schema-scoped and limited to 63 bytes. Generated names are
  truncated with a hash suffix.
- Constraint-backed indexes (PRIMARY KEY/UNIQUE) are listed but cannot be
  dropped with `DROP INDEX`; drop the constraint instead.
- Avoid duplicate indexes and over-indexing; monitor usage and invalid indexes.

## ClickHouse

ClickHouse has **no conventional secondary B-tree index**. The sparse primary
index is the table's physical `ORDER BY`, and **`ORDER BY` is immutable after
table creation**. A new `ORDER BY` requires rebuilding the table.

### Projection indexes (default)

On ClickHouse, `create_index` creates a **projection index** by default.
`index_type="projection"` selects it explicitly; `projection_index` is an
alias. `index_type="order_by"` is rejected — use `set_order_by()` for that
physical rebuild.

```python
customers_ctx.create_index(columns=["customer_id"], name="proj_user")
customers_ctx.create_index(
    columns=["customer_id"], name="proj_user_explicit", index_type="projection"
)
customers_ctx.create_index(columns=["tenant_id", "created_at"], name="proj_tenant_time")
customers_ctx.create_index(expression="lower(name)", name="proj_name_lower")
```

The generated DDL is:

```sql
ALTER TABLE events
ADD PROJECTION IF NOT EXISTS proj_user
(SELECT _part_offset ORDER BY (`user_id`));

ALTER TABLE events MATERIALIZE PROJECTION proj_user
SETTINGS mutations_sync = 1;
```

- `_part_offset` stores a **permutation**, not a full copy of the table's
  columns. This is the no-full-data-duplication option.
- One composite projection is created per call:
  `ORDER BY (col1, col2)`. It helps **prefix** predicates (`col1`,
  `col1 + col2`); create separate projections for independent filters.
- ClickHouse uses projection indexes for **part-level pruning** (as of
  CH 25.6/26.x), not granule-level skipping. They are useful when the table
  has many parts; data-skipping indexes remain better for granule-level
  selective filters.
- Projection indexes require **ClickHouse >= 25.5**. Older servers return a
  clear error; `index_capabilities()` reports `projection_index_supported` and
  `projection_index_min_version`. Pass an explicit skipping `index_type`
  (below) on older servers.
- `MATERIALIZE` is a mutation and can be expensive on large tables; pass
  `materialize=False` to defer it. New parts are built automatically.
- `list_indexes()` reports projection indexes with
  `source="projection_index"`, `index_type="projection"`, their `columns` (or
  `expression` for an expression key), sorting key, and definition.

### Data-skipping indexes (explicit)

Pass an explicit `index_type` to create a data-skipping index instead:

```python
customers_ctx.create_index(
    columns=["customer_id"], name="idx_user",
    index_type="bloom_filter", granularity=4,
)
customers_ctx.create_index(
    columns=["amount"], name="idx_amount",
    index_type="minmax",
)
customers_ctx.create_index(
    expression="lower(name)", name="idx_name_token",
    index_type="tokenbf_v1(10240, 3, 0)",
)
customers_ctx.create_index(
    columns=["customer_id"], name="idx_customer_set",
    index_type="set(100)",              # positive N required
)
```

Supported types: `minmax` (default when a skipping type is requested),
`set(N)`, `bloom_filter`, `ngrambf_v1(...)`, `tokenbf_v1(...)`, `text`. Only
local `*MergeTree` engines are supported. `set` without a positive `N` (for
example `set` or `set(0)`) is rejected with an example. `unique=True`,
`method`, `where`, `include`, `concurrently`, and `analyze` are rejected.

`ADD INDEX` is metadata-only for existing parts. With `materialize=True`
(default), memFrame runs `MATERIALIZE INDEX ... SETTINGS mutations_sync = 1`,
which is a mutation and can be expensive on large tables. New parts are indexed
automatically.

All rows share the canonical shape (`name`, `index_type`, `columns`,
`expression`, `include`, `unique`, `valid`, `definition`, `source`,
`droppable`) plus backend-specific fields. `list_indexes()` returns skipping
indexes with `source="skipping"` and `index_type` set to the skip type, plus a
non-droppable `order_by` entry with the table's `engine`, `sorting_key`,
`primary_key`, and `partition_key`. `drop_index` auto-detects projection vs
skipping index by name.

Unnamed expression indexes get a generated name from the expression slug plus
a short hash, so `lower(name)` and `upper(name)` do not collide on a shared
`_skip_idx` name.

Use skipping indexes **after** choosing native types, the `ORDER BY` key, and
materialized views. Verify with:

```sql
EXPLAIN indexes = 1
SELECT * FROM events WHERE user_id = 12345;
```

For projection indexes, inspect `EXPLAIN projections = 1` or
`system.query_log.projections`.

### Projection index vs normal projection vs skipping index

| Mechanism | Data copy | Pruning |
| --- | --- | --- |
| Projection index (`SELECT _part_offset ORDER BY ...`) | Permutation/offset only | Part-level |
| Normal projection (`SELECT * ORDER BY ...`) | Full selected columns | Alternate sort order |
| Data-skipping index (`INDEX ... TYPE bloom_filter/minmax/...`) | Metadata only | Granule-level |

memFrame only generates the `_part_offset` form; it never creates a normal
projection that duplicates full rows.

### Changing ORDER BY (`set_order_by`)

`set_order_by` is a ClickHouse-only **physical rebuild**:

1. read `system.tables.create_table_query`;
2. rewrite the top-level `ORDER BY`/`PRIMARY KEY` (preserving engine,
   partitioning, TTL, settings, skip indexes, projections, and columns);
3. create a temp table, `INSERT SELECT` all rows, verify row count;
4. atomically `RENAME` temp to the table and drop/keep the old table.

```python
# inspect first (default: no writes)
plan = customers_ctx.set_order_by(
    columns=["tenant_id", "created_at"],
    primary_key=["tenant_id"],   # must be a prefix of columns
)
print(plan["ddl"], plan["rows"], plan["bytes_on_disk"])

# run in a maintenance window
result = customers_ctx.set_order_by(
    columns=["tenant_id", "created_at"],
    primary_key=["tenant_id"],
    dry_run=False,
    keep_backup=True,
)
```

- `dry_run=True` is the default; pass `dry_run=False` to execute.
- `verify="count"` (default) checks the copied row count; `verify=None` skips
  it.
- `keep_backup=True` leaves `<table>__old_<timestamp>`; otherwise it is dropped
  after the swap.
- Requires **~2× table space** and takes time proportional to table size.
- **External writes during the copy can be lost.** memFrame serializes its own
  operations on the dataset, but ClickHouse cannot lock a table against
  external writers; use a maintenance window and back up first.
- Replicated, Distributed, and non-MergeTree engines are rejected.
- Nullable `ORDER BY` columns are supported by adding the table setting
  `allow_nullable_key = 1` (memFrame uploads columns as `Nullable`).
- Choose the key from real query filters, low-cardinality columns first, and
  keep it to 4–5 columns. `ORDER BY` is immutable; planning it at table
  creation is preferable to rebuilding later.

## References

- DuckDB indexes: <https://duckdb.org/docs/stable/sql/indexes>
- PostgreSQL indexes: <https://www.postgresql.org/docs/current/indexes.html>
- PostgreSQL `CREATE INDEX`: <https://www.postgresql.org/docs/current/sql-createindex.html>
- ClickHouse sparse primary index:
  <https://clickhouse.com/docs/en/guides/best-practices/sparse-primary-indexes>

## What was removed

The old metadata-only logical index is gone:

- no `index_cols` column in `memframe_csv_registry`;
- no `set_index`/`reset_index`/`get_index`/`reindex`/`reindex_like`;
- no `customers_ctx.index` property.

Use pandas on a fetched frame for row-label alignment, or the index API above
for database indexing.
