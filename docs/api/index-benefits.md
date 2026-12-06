# Measured Index Benefits

These examples run the **same pure SQL query with and without an index**. The
timed statement is executed directly against the backend; index creation and
removal use memFrame's index API. The multipliers are specific to this machine.

- **Measured:** 2026-12-06
- **Machine:** 16 vCPU, Intel Core i5-12500H
- **Rows:** 1,000,000 per dataset
- **DuckDB:** 1.5.4 · **PostgreSQL:** 16.14 · **ClickHouse:** 26.7.1
- **memFrame:** commit `cbcd51c`

The operation-to-index matrix lives in [Database Indexes](index.md#choose-an-index).
This page shows what the matrix looks like when measured.

## How to read this

Wall-clock time is only one signal. The stronger evidence is the query plan
(PostgreSQL/DuckDB) and the number of rows read (ClickHouse). A case that
reduces `read_rows` by 100× but not wall-clock time is still doing less work;
it will matter on a larger table or a colder cache.

Each case warms up once, runs the query repeatedly, and reports the median.
It also checks a `count(*)`/`sum(id)` checksum so a “faster” query cannot be
returning different data.

The timing helper below is embedded from `scripts/bench_indexes.py`:

```python
--8<-- "scripts/bench_indexes.py:time_sql"
```

## PostgreSQL

The snippets below are the case bodies from
`scripts/bench_indexes.py::bench_postgres`. `ctx`, `backend`, and `qualified`
come from the script’s setup (`upload_df` + active table resolution).

```python
--8<-- "scripts/bench_indexes.py:pg_cases"
```

| Case | Before | After | Speedup | Plan evidence |
| --- | --- | --- | --- | --- |
| btree point lookup | 27.52 ms | 1.07 ms | **25.8×** | Seq Scan → Index Scan |
| btree range + equality | 30.88 ms | 2.21 ms | **14.0×** | Seq Scan → Bitmap Heap Scan |
| btree `ORDER BY` + `LIMIT` | 38.45 ms | 0.57 ms | **67.6×** | Sort → Index Scan |
| expression index (`lower(email)`) | 96.53 ms | 0.72 ms | **133.9×** | Seq Scan → Bitmap Heap Scan |

What this shows:

- A B-tree on the equality column turns a full scan into an index scan.
- A composite index on `(grp, ts)` serves the equality-then-range shape.
- The `ORDER BY ... LIMIT` win comes from reading the index in order instead
  of sorting the whole table.
- The expression index matches `lower(email)` exactly; an index on raw `email`
  would not be used for that predicate.

## DuckDB

DuckDB is the honest negative case. ART indexes are for highly selective
single-column equality/`IN` lookups; they do not provide ordered output and do
not change join, aggregation, or sorting plans. On this dataset the ART index
did **not** change the point-lookup plan.

```python
--8<-- "scripts/bench_indexes.py:duckdb_case"
```

| Case | Before | After | Reading |
| --- | --- | --- | --- |
| ART point lookup | 1.15 ms | 0.68 ms | no plan change — `SEQ_SCAN` both times |
| ART + `ORDER BY` | 2.79 ms | 2.61 ms | within noise; plan unchanged |
| ART build cost | — | 429.24 ms | building the index on 1M rows |
| ordered vs shuffled range | 2.14 ms | 1.13 ms | **1.9×** from zonemaps/ordering |

What this shows:

- Do not add ART indexes to speed up analytics scans or sorting in DuckDB.
- Ordering the data still matters: zonemaps are automatic, and a range filter
  on an ordered column skipped more row groups than the shuffled copy.
- ART still costs build time and write maintenance; keep it for constraint
  checks and genuinely selective point lookups.

## ClickHouse

ClickHouse reports both wall-clock time and rows read from
`system.query_log`. The rows-read reduction is the important number; the
millisecond changes are small because 1M rows fits in memory.

```python
--8<-- "scripts/bench_indexes.py:ch_cases"
```

| Case | Before | After | Rows read | Speedup |
| --- | --- | --- | --- | --- |
| `bloom_filter` equality | 10.20 ms | 9.58 ms | 1,000,000 → 294,912 | **3.4× fewer rows** |
| `tokenbf_v1` token search | 10.34 ms | 9.42 ms | 1,000,000 → 81,920 | **12.2× fewer rows** |
| `ORDER BY` key vs `tuple()` | 11.18 ms | 4.78 ms | 1,000,000 → 8,192 | **122× fewer rows** |

What this shows:

- A skipping index prunes granules; it does not sort or join. The query shape
  has to match the index expression.
- The physical `ORDER BY` key is the strongest ClickHouse lever: a point
  filter on the key reads one granule (8,192 rows).
- `tokenbf_v1` works for token search (`hasToken`), not arbitrary substring
  `LIKE`. memFrame uploads `Nullable(String)`, so the case indexes
  `assumeNotNull(msg)` and queries the same expression.
- `set_order_by` is a table rebuild, not a free index; budget for the copy.

## Reproduce

From the repository root, with PostgreSQL and ClickHouse running:

```bash
python scripts/bench_indexes.py --backend all --rows 1000000 --runs 3
```

Or one backend at a time:

```bash
python scripts/bench_indexes.py --backend duckdb
python scripts/bench_indexes.py --backend postgres --rows 1000000 --runs 5
python scripts/bench_indexes.py --backend clickhouse --rows 1000000 --runs 5
```

PostgreSQL and ClickHouse settings come from `.env.test`
(`POSTGRES_DB_PARAMS` / `CLICKHOUSE_DB_PARAMS`). DuckDB runs in memory.

The script prints the markdown table above plus optional JSON (`--json`). Use a
smaller `--rows` for a quick check:

```bash
python scripts/bench_indexes.py --backend duckdb --rows 20000 --runs 1
```

## What these numbers do not prove

- They are not universal speedups; row count, memory, cache state, and
  concurrency all matter.
- They do not cover joins, because PostgreSQL/DuckDB hash joins and ClickHouse
  hash joins often ignore secondary indexes; measure your own plan.
- They do not cover update-heavy workloads. Every index adds write
  amplification; re-measure after bulk loads and transforms.
