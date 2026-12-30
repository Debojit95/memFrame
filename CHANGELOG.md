# Changelog

All notable changes to memFrame are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/), and the project adheres
to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.22.0] - 2026-12-30

### Added
- Lazy, source-safe dataset chaining via `ctx.chain()`: record operations into a
  chain graph, reuse shared prefixes across branches, materialize results with
  `collect()`, and execute branches together with `run_many()` / `arun_many()`.
- Column assignment inside chains, including single-column generated operations
  renamed through `chain().assign(...)`.
- Cross-backend chain materialization and snapshot caching for DuckDB,
  PostgreSQL, and ClickHouse, including source-safe read-only paths.
- Compile-only SQL Builder mode via `MemFrame(..., sql_builder=True)`: analytics
  operations return standalone, executable SQL strings instead of running or
  mutating data. Chained operations compile to a single CTE-based statement.
- SQL Builder support across selection, filtering, sorting, arithmetic,
  comparison, cumulative, window and grouped operations, datetime operations,
  cleaning, statistics, transforms, merge/join/concat, reshape, inspection, and
  read-only schema/assignment/update projections.
- Dialect-aware SQL generation for DuckDB, PostgreSQL, and ClickHouse, with
  metadata-only compilation and explicit errors for unsupported or
  data-shape-dependent operations.
- SQL Builder documentation, API navigation, executable examples, and coverage /
  side-effect test guards.

### Documentation
- Expanded chaining guide with native sample data and reorganized API
  navigation.
- Added SQL Builder reference covering compilation, chaining, supported
  operations, unsupported surfaces, dialects, and `run_sql()` execution.

## [0.21.3] - 2026-12-18

### Changed
- Async API docs and examples now use item assignment with awaited results:
  `ctx["score_interpolated"] = await ctx.ainterpolate(column="score")`.
  `await ctx.aset(key, value)` remains available as the explicit awaitable form.

## [0.21.2] - 2026-12-17

### Fixed
- Result metadata for column assignment is now stored with a weak reference and
  verified by object identity. A literal value (`list`, `tuple`, `Series`, or
  array) can no longer inherit stale metadata from a discarded result whose
  object ID was reused, which previously could silently rename or drop an
  earlier assigned column.

## [0.21.1] - 2026-12-17

### Changed
- **Breaking: `renderer="inline"` now returns a plain-text preview table.**
  The default renderer produces an ASCII keyboard-symbol table (`+`, `-`, `|`)
  as an `InlineTable` (`str` subclass) that prints directly in terminals and
  renders as monospace `<pre>` text in Jupyter. It is preview-only and does not
  expose DataFrame methods/indexing/chaining; use `renderer="pandas"` or
  `renderer="polars"` for programmatic result objects. Column assignment
  (`ctx["col"] = ctx.op(...)`) still works in every mode. Non-table results
  remain unchanged.
- **Renderer-neutral operations and caching**: table operations construct a
  canonical Arrow-backed `TableData` instead of pandas DataFrames; cache refs
  and actual payloads (Arrow IPC) store neutral tables and materialize in the
  active renderer's form on replay, including chunked iterators. Inline
  operation/cache paths avoid pandas conversion; `retrieve_operation` honors
  the active renderer too.
- **JSON-shaped uploads through `memFrame(data=...)`**: dict/list inputs route
  through the Arrow upload path instead of constructing a pandas DataFrame.
- `polars` is now a core dependency installed with `memframe`; the separate
  `memframe[polars]` extra is removed and `renderer="polars"` works out of the
  box.

### Fixed
- Cached `chunk_size` calls now return async iterators again, matching cold
  calls. Streaming hits lazily page the cached ref/order table (or slice
  cached actual payloads) and return the full result without `preview_rows`
  truncation. `select_dtypes`, `rank`, and `groupby_rank` streaming responses
  now carry complete cache metadata and standard response envelopes.

## [0.21.0] - 2026-12-16

### Added
- **Per-call cache override for SQL**: `ctx.run_sql(..., deep_cache=False)` and
  `mf.run_sql(..., deep_cache=False)` bypass the deep cache for that call even
  when `MemFrame(deep_cache=True)`; `deep_cache=True` forces it when the
  instance was initialised with deep caching off.
- **JSON-shaped uploads**: `mf.upload_json(...)` / `await mf.aupload_json(...)`
  accepts column dicts (lists or row-labelled), lists of record dicts, and
  `{"columns": [...], "data": [...]}` split tables, returning a dataset
  context. Dict/list payloads are converted directly to Arrow without
  constructing pandas; pandas is used only when you pass a `pd.DataFrame`.
- **Server-side dataset copies**: `mf.DataFrame(existing_context)` now copies
  the dataset with `CREATE TABLE AS SELECT` instead of downloading the full
  table into the client. `columns`, `dtype`, and `dtypes` are applied in SQL.
- **Configurable table renderer**: `MemFrame(renderer="inline" | "pandas" |
  "polars")`. `inline` (default) and `pandas` return pandas DataFrames;
  `polars` returns polars DataFrames. Only
  top-level table results are converted — scalars, lists, dicts, Series, and
  figures are unchanged — and cache hits are converted on replay.

### Fixed
- `preview_rows` is applied when replaying cached `actual` payloads, and
  deep-cached sorting previews / aggregate-only group-bys store a `ref` to the
  full result table. Reconnecting with a different `preview_rows` is a cache
  hit with the new view size, never a miss. Generated columns (`fillna`, etc.)
  remain full-length in the table and cache. ClickHouse ref replay also treats
  a stored `order_limit` of `0` as unbounded (it previously returned no rows).

### Performance
- Parquet uploads stream Arrow batches instead of reading the whole file and
  casting it as one table.
- In-memory uploads cast and insert Arrow in 100,000-row batches, avoiding a
  full second copy for the target schema.
- `ctx.full_table()` loads a single DataFrame per request/chunk instead of
  building rows, records, and a frame in sequence.
- Deep-cache actual payloads are capped at 64 MB encoded; larger results are
  returned but not cached. Legacy cache reloads fetch only the result columns.
- PostgreSQL Arrow inserts spool the COPY buffer to a temporary file when it
  exceeds 8 MB, bounding client memory for large uploads.

### Documentation
- **Assignment in operation examples**: single-column examples across cleaning,
  comparison, cumulative, datetime, window, transform, grouped operations, and
  insert now use `ctx["name"] = ...` instead of a `result` variable.
- **JSON upload, renderer, cache, and memory docs**: new documentation for
  `upload_json` shapes, the `renderer` option, preview-aware
  cache replay, server-side dataset copies, streaming uploads, and the 64 MB
  deep-cache payload cap.
- **Index benefits walkthrough**: `docs/api/index-benefits.md` is now a
  self-contained Jupyter walkthrough that uses memFrame APIs only (indexing plus
  `filter`/`sort_values`/`max`) across DuckDB, PostgreSQL, and ClickHouse, with
  a companion test that runs the cells.

## [0.20.0] - 2026-12-07

### Added
- **SQL runner**: `ctx.run_sql(...)` executes SQL against the active dataset and
  binds `{table}` to the quoted schema/table; `mf.run_sql(...)` executes fully
  qualified SQL against the connected database. Results are shaped to a scalar,
  a list, or a DataFrame and cached through the normal cache framework.
  Read-only by default; `allow_write=True` enables DML/DDL. Async twins are
  `arun_sql`.
- **Root SQL cache clearing**: `mf.clear_sql_cache()` /
  `await mf.aclear_sql_cache()` clears cached `mf.run_sql` results; `refresh=True`
  clears the relevant scope before executing.
- **Cache clearing shortcut**: `ctx.clear_cache()` / `await ctx.aclear_cache()`
  clears the active dataset's deep cache without needing its `data_id`.
- **Index capability discovery**: `ctx.index_capabilities()` /
  `aindex_capabilities()` reports the backend's accepted `index_type` values,
  per-type feature support, and flags such as `physical_order_by`,
  `zonemap_automatic`, and ClickHouse `projection_index_supported`.
- **Canonical `index_type`**: `index_type` is now the common index vocabulary on
  every backend. PostgreSQL accepts `btree`, `hash`, `gin`, `gist`, `spgist`,
  `brin` (with `method` kept as a deprecated alias); DuckDB accepts `art` and
  `auto`; ClickHouse accepts `projection` plus the skipping types. Passing
  conflicting `index_type`/`method` values raises an `OperationError`.
- **PostgreSQL expression indexes**: `create_index(expression=...)` creates an
  expression index; `columns` and `expression` are mutually exclusive.
  `analyze=True` runs `ANALYZE` after creation.
- **Index metadata**: `list_indexes()` rows now include `backend`,
  `index_type`, `columns`, `expression`, `include`, `unique`, `valid`,
  `definition`, `source`, and `droppable` for every backend.

### Fixed
- **Expression index name collisions**: generated names use an expression slug
  plus a short hash instead of the shared `_skip_idx` fallback.
- **PostgreSQL validation**: `unique=True` requires `btree`, `INCLUDE` is
  limited to `btree`/`gist`/`spgist`, and `spgist` is now accepted.
- **ClickHouse `set(N)` validation**: `set` without a positive `N`
  (`set`, `set(0)`) returns a clear error with an example.

### Documentation
- **SQL Runner**: `docs/api/sql.md` documents dataset-bound `ctx.run_sql`,
  root `mf.run_sql`, `{table}` binding, result shapes, read-only mode, params,
  and cache/refresh behaviour.
- **Index operation matrix and measured benefits**: `docs/api/index.md` maps
  memFrame operations to index choices per backend, and
  `docs/api/index-benefits.md` plus `scripts/bench_indexes.py` provide
  reproducible pure-SQL before/after measurements (plans, rows read,
  wall-clock).

## [0.19.0] - 2026-11-30

### Added
- **Column assignment**: `ctx["name"] = value` (via `ContextManager.__setitem__`)
  creates or overwrites a column. `insert`/`ainsert` now accept a scalar
  (broadcast), list, tuple, or pandas Series, infer the column type from the
  values, convert missing values to SQL `NULL`, and fill the column in one
  bulk update keyed on `_mf_idx` instead of one `INSERT` per row. ClickHouse
  works through an `ALTER TABLE ... UPDATE` mutation. Sets are rejected because
  they have no defined row order. Overwrites bump the cache epoch so downstream
  deep-cache entries are invalidated.
- **Generated-column assignment**: `ctx["name"] = ctx.op(...)` adopts a
  single generated column under the assigned name. The first assignment
  renames the auto column and retargets the operation's cache entry; assigning
  the same operation to another name copies the cached column and creates a new
  cache entry. Multi-column and table-level operations cannot be assigned.
  Async code uses `await ctx.aset(...)`. Single-column cleaning outputs
  (`fillna`, `interpolate`, single-column `replace`, `clip`, `drop_outliers`,
  `map_values`, `filter_valid`, `compress_rare`, `fix_dates`, `clip_dates`)
  are assignable; `to_numeric` converts in place and the table/mask operations
  are not.
- **Assignment for comparison, window, and grouped outputs**: `compare`,
  single-stat window and grouped-window calls, and `map_feature=True` grouped
  statistics can be named with `ctx["name"] = ...`. Multi-function
  aggregations and grouped tables are not assignable.
- **Assignment for single-column transforms**: scalers, binning, single-column
  encoders, and single-column `map` outputs can be named with assignment.
  Multi-column `poly` (`degree > 2`), `onehot`, `get_dummies`,
  `cyclical_encode`, and multi-column `map` are not assignable.
- **Assignment for grouped fillna and filter flags**:
  `ctx["name"] = ctx.groupby(...).fillna(...)` and
  `ctx["name"] = ctx.filter(..., create_flag=True)` adopt their generated
  columns. Filters without `create_flag=True` only select rows and are not
  assignable.

### Changed
- **Arithmetic APIs**: `target_col` was removed from every arithmetic method.
  Name the result with `ctx["name"] = ctx.add(...)` (or another arithmetic
  operation); without an assignment the existing automatic name is used.
  `sin`, `cos`, and `tan` remain sync-only because the `a` prefix collides with
  the inverse functions.
- **Cumulative APIs**: `target_col` was removed from the ungrouped and grouped
  cumulative methods. Name the result with
  `ctx["name"] = ctx.cumsum(...)` or
  `ctx["name"] = ctx.groupby(...).cumsum(...)`; without an assignment the
  automatic `cum_<column>_<op>[_by_<groups>]` name is used.
- **Datetime and stats APIs**: `target_col` was removed from `dt.diff`,
  `dt.add_offset`, and `stats.datetime_diff`. Name the result with
  `ctx["name"] = ctx.dt.diff(...)`, `ctx["name"] = ctx.dt.add_offset(...)`, or
  `ctx["name"] = ctx.datetime_diff(...)`; without an assignment the automatic
  name is used.
- **Column naming**: no public operation accepts `target_col` anymore. Use
  `ctx["name"] = ...` assignment; automatic names remain for unassigned calls.
- **Automatic arithmetic names**: float scalar operands are normalized to
  valid identifiers (for example `score_add__1_5` instead of a dotted name),
  matching the column actually created.

## [0.18.0] - 2026-11-24

### Fixed
- **Group-by cumulative cold path**: `ctx.groupby(...).cum*()` now adds the
  generated column and backfills it in place by `_mf_idx` instead of
  materializing a full wide result table and replacing the source. DuckDB
  source write-back uses the same `ALTER TABLE` + `UPDATE ... FROM` path as
  PostgreSQL. This removes two full-table copies and makes the cache entry a
  source ref, substantially reducing cold time and peak RAM on large
  datasets (including 50M-row Colab/DuckDB runs).
- **ClickHouse `rank`**: strict `<`/`>` comparisons against the outer row are
  written as `<=`/`>=` minus `=`, so rank methods, ties, `ascending`, and
  `pct` return the same values as the other backends (CH mis-plans the
  correlated strict comparisons).
- **ClickHouse `first`/`last`**: use `first_value_respect_nulls` /
  `last_value_respect_nulls`, so a leading/current NULL is preserved like
  PostgreSQL and DuckDB (previously ClickHouse skipped NULLs).
- **ClickHouse `var`**: `rolling`/`expanding` and grouped `std`/`var` accept
  the backend's `varSamp`/`stddevSamp` spellings instead of erroring or
  raising "unsupported backend".
- **`rank(pct=True)` on PostgreSQL**: the rank value is multiplied by `1.0`
  before dividing, so integer ranks no longer truncate.
- **Grouped special windows**: correlated quantile/rank/nunique/datetime
  subqueries on PostgreSQL and ClickHouse now filter by the group keys, so
  values no longer leak across partitions.
- **ClickHouse std/var spellings**: expanding std uses `stddevSamp` and
  rolling var uses `varSamp`, matching the sample semantics used elsewhere.
- **`datetime_diff` result reads**: the two-column preview now uses the
  Arrow-backed `fetch_df` path and honors `preview_rows` instead of building
  two Python dicts per row, which previously exhausted RAM on tens of millions
  of rows.

### Changed
- **Client module**: `MemFrame` now lives in `memframe.client`; the old
  `memframe.main` module name is gone.
- **DataFrame constructor**: `DataFrame()`/`aDataFrame()` accept only a
  `ContextManager`, `pandas.DataFrame`, or `dict`, and the `index` parameter
  was removed. Unsupported inputs raise `ConfigurationError`.
- **Result previews**: `preview_rows` now defaults to `None` (full result)
  instead of capping previews at 10,000 rows.
- **Filter flag naming**: `filter(..., create_flag=True)` now derives the
  in-place boolean column from the submitted query (for example
  `"B > 15"` → `filter_flag_b_gt_15`) instead of always using `filter_flag`.
  Distinct queries no longer collide with numeric suffixes.
- **Operation retrieval**: `retrieve_operation()`/`aretrieve_operation()` now
  returns the operation's stored result (DataFrame or scalar/dict/list payload)
  instead of only a table name. Pass `return_table=True` for the previous
  table-name behavior.
- **Operation history detail**: `list_operations()`/`alist_operations()` now
  returns the operation class and method, decoded call parameters, cache kind,
  generated/ref tables, involved/generated/result columns, and deep-cache
  metadata alongside the existing fields.
- **Datetime previews**: datetime helpers such as `ctx.dt.is_weekend(...)`
  now honor `preview_rows` and fetch results through the Arrow-backed
  DataFrame path instead of materializing every row as a Python dictionary.
  On large tables this removes the multi-GB result-transfer spike.
- **Large sort performance**: preview-only `sort_values` now executes a
  bounded Top-N query and caches the small ordered result payload instead of
  materializing a full-width sorted snapshot. Chunked/full-result sorts use a
  narrow `(position, _mf_idx)` permutation and join only the requested range.
  This avoids the 50M-row full-table sort/copy that made Colab sorting slow.
- **Large window performance**: standard time windows
  (`sum`/`mean`/`min`/`max`/`count`/`std`/`var`) now use native range frames
  with duplicate-timestamp row-order handling instead of per-row correlated
  scans. Rolling/expanding `skew` and `kurt` now use one native window-moments
  pass. DuckDB, PostgreSQL, and ClickHouse all use the optimized paths.
- **Cumulative map-back**: ClickHouse/PostgreSQL map-back joins the generated
  values by `_mf_idx` instead of every original column.

### Added
- **Rolling `min_periods`**: `rolling(..., min_periods=None)` on the ungrouped
  and grouped APIs, plus `min_periods` on rolling builders
  (`on("sales").rolling(7, min_periods=1)`). Applies to every rolling
  aggregate (generic, quantile, sem, rank, nunique, datetime stats).
  Default `None` resolves to `window`, matching pandas.
- **`center` and `closed` for rolling**: `rolling(..., center=False,
  closed=None)` on the ungrouped and grouped APIs (and builders). `closed`
  accepts `right` (default), `left`, `both`, `neither`; `center` shifts the
  frame forward by `(window - 1) // 2`. Applies to every rolling aggregate and
  special.
- **Method-level pandas parameters**: `ddof` for `std`/`var`/`sem`,
  `method`/`ascending`/`pct` for `rank`, and `q` for `quantile`, exposed on the
  builders and via `func_kwargs` for the generic `func=` path.
- **Numeric `median`**: rolling and expanding median (ungrouped and grouped)
  now run through the window percentile pipeline. Rolling/expanding `rank`
  gained `method`/`ascending`/`pct`.
- **`quantile(interpolation=...)`**: all pandas modes now work — `linear`
  (default, native), `lower`, `higher`, `nearest`, and `midpoint` — for
  rolling and expanding, ungrouped and grouped, including time windows and
  `center`/`closed`. Non-linear modes index the sorted frame; `nearest`
  rounds exact halves to the even index and `q` accepts `[0, 1]`.
- **Centred time windows**: `rolling(window="3D", center=True)` now works —
  both edges shift by `window / 2`, so the frame looks ahead by half a window
  (`(t - w/2, t + w/2]` by default) and honours `closed`. Applies to every
  aggregation, the specials, and grouped windows.
- **`first` / `last` on time windows**: return the value of the earliest /
  latest row in the frame, keeping the column type (timestamps stay
  timestamps, text stays text) and preserving nulls.
- **`skew` / `kurt`**: rolling and expanding skewness and excess kurtosis
  (ungrouped + grouped), matching pandas' bias-corrected sample definitions.
  They are stateless closed forms, so `center`/`closed`, time windows, and
  grouped partitions all work. Windows below 3/4 observations and
  near-zero-variance frames return `NULL`; identical values return `0`/`-3`.
- **Time-based windows**: `rolling(..., window="3D")` (or a `timedelta`)
  windows by duration, ungrouped and grouped, on all three backends. The frame
  is `(t - window, t]` with row-order tie handling, `min_periods` defaults to
  `1`, and a datetime `order_by` is required. All aggregations work —
  `sum`/`mean`/`min`/`max`/`count`/`std`/`var` and the specials
  (`quantile`/`median`/`sem`/`rank`/`nunique`/`skew`/`kurt`, datetime stats)
  plus `first`/`last` — and `closed`
  accepts `right` (default), `left`, `both`, `neither`. Only `win_type` is
  still rejected for time windows.
- **Weighted windows (`win_type`)**: rolling (ungrouped + grouped) supports
  scipy window weights for `sum`/`mean` — `boxcar`, `triang`, `bartlett`,
  `parzen`, `bohman`, `blackman`, `blackmanharris`, `barthann`, `nuttall`,
  `hann`, `hamming`, `cosine`. Weighted `std`/`var` and windows needing extra
  parameters raise `NotImplementedError`. `scipy` is a dev/test dependency
  only.

### Changed
- **Rolling default now needs a full window**: `min_periods` defaults to
  `window`, so the first `window - 1` rows are `NULL` instead of partial-window
  values. Port pre-0.18 code by passing `min_periods=1`.
- **`std` is now sample**: rolling `std` uses `ddof=1` (was population);
  `ddof` is configurable.
- **`sem` matches pandas**: sample standard deviation over `sqrt(n - ddof)`
  (was `sqrt(n)`).
- **`rank` default**: `method="average"` (was max-rank). Pass
  `method="max"` to restore the old values.
- **`count` gate**: rolling `count` is masked by the rows in the frame (pandas
  behaviour), not by the non-null observations. `min_periods=0` returns `0`
  for an empty `sum` window.
- **DuckDB minimum**: requires `duckdb>=1.5.4`, the version the window and
  blockwise EWM SQL paths are validated against.
- **EWM engine**: exponentially weighted mean/sum/std/var now run as a
  blockwise SQL scan over a narrow ordered table, with block-boundary state
  carried by a recursive CTE. The per-row NumPy loop, full-source clone, and
  `VALUES` payload are gone.
- **Grouped EWM**: `groupby(...).ewm(...)` now runs the same blockwise SQL,
  partitioned by the group columns, and is documented as matching ungrouped
  EWM per partition. Behavior changes:
  - `adjust=False` `sum` is the EWMA state (same as `mean`), not a weighted
    running sum;
  - `adjust=False` `var/std` are NULL on the first valid row (needs 2 points);
  - `adjust=True` + `ignore_na=False` decays state across null rows.
  `order_by=None` uses natural `_mf_idx` order inside each group.
- **Grouped rolling/expanding**: rolling, expanding, and their specials
  (quantile, sem, rank, nunique, datetime stats) now partition by the group
  columns, order by `order_by..., _mf_idx` (natural `_mf_idx` when `order_by`
  is omitted), and backfill the source with one narrow feature update. The
  full-width result table and source swap are gone.
  Explicit `order_by` ties are now deterministic by `_mf_idx`.
- **Window natural order**: rolling/expanding without `order_by` now uses the
  immutable `_mf_idx` upload order; explicit `order_by` ties are broken by
  `_mf_idx`, so results are deterministic across backends.
- **`map_feature` cleanup**: removed the obsolete core mapping/collision
  machinery. The public `map_feature` keyword remains accepted and ignored;
  write-back is always on and ownership/collision handling lives in
  `_generated.assert_owned_columns`.

### Performance
- **Rolling/expanding windows**: DuckDB/PostgreSQL now add the generated
  column(s) and backfill them with one windowed `UPDATE` keyed by `_mf_idx`
  instead of cloning the source, sorting it per aggregate, and swapping it
  back. ClickHouse uses one narrow feature table + join. This removes the
  full-table clone and swap from the cold path.
- **EWM**: the cold path no longer materialises the full source or one SQL
  `VALUES` row per input row; per-row work stays vectorised in the database.
- **Grouped EWM**: no longer clones the source, fetches each group separately,
  or writes per-chunk `VALUES` updates; it uses narrow ordered/block/state
  temps and one feature merge.
- **Ungrouped specials**: quantile/sem/nunique/rank/datetime now use a narrow
  ordered base and the same feature merge as the generic windows; the
  full-source clone/full-width result path and PostgreSQL Python nunique
  fallback are gone.
- `map_feature` group-by mappings update the feature column in place on
  DuckDB/PostgreSQL and use a Join-engine mutation on ClickHouse, instead of
  copying the whole source table.

## [0.17.2] - 2026-11-14

### Fixed
- **PostgreSQL result reads**: `fetch_df` preserves result column names instead
  of returning positional `0..n-1` columns, so generated columns and cache
  replays keep their names.

## [0.17.1] - 2026-11-14

### Added
- **DuckDB resource controls**: `connection_params` accepts `memory_limit`,
  `temp_directory`, and `threads` so large sorts/joins spill to disk instead
  of exhausting RAM.
- **`MemFrame(preview_rows=N)`**: caps the rows materialized into `result` for
  row-returning and feature operations while source/cache tables stay complete.

### Changed
- **Explicit connection only (breaking)**: removed the module-level facade
  (`memframe.connect` / `aconnect` / `close` / `aclose` / `DataFrame` /
  `aDataFrame` and attribute forwarding). Construct `MemFrame(...)` and call
  `connect()` or `await aconnect()`.
- **`sort_values(..., return_ctx=True)`**: renamed from `upload_as_source`.
  Each call creates a fresh `csv_registry` dataset and bypasses the cache;
  `return_ctx=False` remains the cached path.
- **`map_feature` on group-by builders**: every convenience statistic (`sum`,
  `mean`, `min`, `max`, `count`, `median`, `mode`, `std`, `var`, `sem`,
  `nunique`, `range`, `product`) accepts it and writes the feature column back
  to the source.

### Performance
- Row-returning operations read results through the backend's Arrow-backed
  `fetch_df` instead of building a Python dict per row, substantially
  lowering peak RAM on million-row datasets.
- Cached direct `sort_values` stores one write-once sorted snapshot and
  replays with a plain scan instead of re-joining and re-sorting the source.

### Fixed
- Public dispatch raises `OperationError` for any error envelope, including
  ones that omit a `result` key.
- Unsupported window dtype errors list the functions that are valid for the
  detected dtype.

## [0.17.0] - 2026-11-10

### Added
- **Immutable positional index (`_mf_idx`)**: every dataset carries a hidden,
  frozen row identity generated once and typed by row count. It is never
  updated, renamed, dropped, or accepted as a write target. Public results,
  metadata, statistics, masks, and cache hits strip it.
- **Public dataset views**: uploads and derived datasets expose a physical
  `<data_id>__base` table plus a `<data_id>` view containing only visible
  columns, so raw `SELECT *` never returns `_mf_idx`.
- **Derived datasets**: merge, reshape, and `sort_values(..., upload_as_source=True)`
  create a new dataset with its own `<data_id>__base`, public view, and fresh
  zero-based index space.
- **Filter selection caching**: filters store only `(position, _mf_idx)` in
  `memframe_cache` and replay by joining the source. No filtered copy is kept.
  `create_flag=True` writes the boolean flag to the source and is cached as a
  source ref.
- **Internal marker table**: `window_map` / `groupby_map` / `groupby_cum_map` /
  `groupby_win_map` rerun markers now live in
  `memframe_csv_registry.memframe_cache_markers`, separate from cached calls.
- **DuckDB `lock_timeout`**: `connection_params={"lock_timeout": seconds}`
  retries a transiently locked database file. Lock conflicts raise an
  actionable `ConfigurationError` naming the blocking process.

### Changed
- **Actual/ref cache model**: row-preserving feature operations write into the
  source and store a `ref`; standalone results (stats, describe, corr/cov,
  aggregate-only group-by) store an `actual` payload in
  `memframe_cache_payloads`.
- **Source write-back**: arithmetic, cleaning, datetime, transform, cumulative,
  window, comparison, grouped window/cumulative, grouped fillna, and
  `datetime_diff` mutate the source instead of producing wide cache copies.
- **Group-by caching**: aggregate-only `agg` is cached as an actual payload and
  drops its temporary table; `map_feature=True` is cached as a source ref with
  the intermediate table removed.
- **PostgreSQL write-back** adds and updates generated columns in place keyed
  on `_mf_idx`, keeping the base relation and public view valid.
- **Cache-owned result tables** (`owns_table=true`, explicit `new_table`) are
  moved into `memframe_cache`.
- **ClickHouse consistency**: mutations wait with `mutations_sync=1`;
  comparison and cumulative results are published into the source; grouped
  cumulative/window ordering uses `_mf_idx`.
- **Cache hygiene**: failed operations are no longer recorded; source-mutating
  refs bump the cache epoch; stale cache/order/selection tables are dropped.
- **`insert`** aligns supplied values by `_mf_idx` rather than physical
  `rowid`/`ctid`.
- **SyncDB**: `set_active` creates `_mf_idx` idempotently for external tables.

### Fixed
- PostgreSQL feature write-back no longer drops a base table that the public
  view depends on.
- Repeated `groupby().fillna()` calls no longer move `<data_id>__base` into the
  cache schema.
- Comparison entries now record complete ref columns and replay instead of
  re-executing on every call.
- Cache-owned cleanup never mistakes internal markers or a dataset base for a
  cache table.
- `head`, `tail`, `sample`, `itertuples`, and reshape results no longer leak or
  crash on `_mf_idx`.
- ClickHouse marker tables are created with non-nullable key columns and
  `allow_nullable_key=1`; legacy nullable-key tables are rebuilt on connect.
- ClickHouse arithmetic/cleaning no longer return zeros, `None`, or epoch dates
  from unapplied asynchronous mutations.
- ClickHouse boolean columns are preserved as `UInt8` on insert instead of
  being serialized as strings.
- DuckDB lock conflicts produce the documented `ConfigurationError`.
- SQL/JSON fingerprints and cache SQL are updated for the new write-back and
  ordering paths.

### Removed
- Unused cache/table helpers and stale result-table relocation paths.


## [0.16.2] - 2026-11-01

### Added
- **Module-level connection facade**: `import memframe as mf` now supports
  `mf.connect(connection_type=..., connection_params=..., deep_cache=...)` and
  `await mf.aconnect(...)`. All `MemFrame` methods (`upload_df`, `list_tables`,
  `set_active`, statistics, AI chat, …) are forwarded to one default instance;
  `mf.close()` / `await mf.aclose()` reset it. The `MemFrame` class remains
  available for multiple or explicit connections.
- **`mf.DataFrame(...)` constructor**: full pandas-style signature (`index`,
  `columns`, `dtype`, `copy`) plus keyword-only `filename`/`dtypes`. Accepts a
  dict, rows, `pd.Series`, `pd.DataFrame`, or a dataset `ContextManager`
  (snapshotted) and uploads the result to the upload schema. Async twin:
  `await mf.aDataFrame(...)`.
- **Database-native indexes**: `ctx.create_index`, `ctx.drop_index`, and
  `ctx.list_indexes` with per-backend options (DuckDB unique ART indexes;
  PostgreSQL methods, partial/covering indexes, `CONCURRENTLY`). ClickHouse
  `create_index` now defaults to a projection index (`SELECT _part_offset
  ORDER BY ...`) that avoids full data duplication; explicit
  `index_type="minmax"`/`"bloom_filter"`/etc. still creates a data-skipping
  index. ClickHouse also gains `ctx.set_order_by` — a guarded, dry-run-first
  physical `ORDER BY` rebuild that preserves engine/partitioning/TTL/settings/
  skip indexes and optionally keeps a backup table.

### Fixed
- **`datetime_diff` cache shape and idempotency**: the source table continues
  to receive the generated diff column, but the result/deep-cache table now
  contains only the involved datetime column and the generated diff column.
  Cached reruns return that same narrow table; a cache miss with an existing
  target column skips recomputation instead of running the diff again.
- **Grouped EWM on DuckDB/PostgreSQL**: restored the shared row-id helper so
  `groupby(...).ewm(...)` computes, writes the generated columns back to the
  source, and replays from the deep cache instead of failing with a missing
  `_ensure_row_id` helper.
- **Canonical deep-cache keys**: positional, keyword, sync, and async calls
  with the same arguments now share one cache entry instead of creating
  separate keys.
- **Deep-cache hits replay the operation envelope**: `new_columns`,
  `new_column`, `mapped_table`, and `mapped_columns` are preserved on a hit,
  so cached and fresh responses have the same shape.
- **Dead cache decorators removed** from sync builders; `record_call` now
  warns when applied to a non-coroutine instead of silently doing nothing.

### Changed
- **Row-preserving window/groupby ops now write generated columns to the
  source** (breaking): `window.rolling`/`expanding`/`ewm`,
  `groupby_cumulative.cum*`, and `groupby_window.rolling`/`expanding`/`ewm`
  now mutate the source table and return a separate narrow result table
  containing only the involved and generated columns. The deep cache stores
  that narrow table, so cached reruns return the same columns as the first
  call. `new_table` is no longer a full-width copy of the source.
  `map_feature` on cumulative/grouped-window calls is retained but ignored
  (write-back is always on). A repeated identical call replaces the same
  generated columns; a foreign name collision fails without touching the
  source. `deep_cache=False` still mutates the source and drops only the
  narrow table.

### Removed
- **Metadata-only logical index** (breaking): the `index_cols` registry column,
  `set_index`/`reset_index`/`get_index`/`reindex`/`reindex_like`, the
  `ContextManager.index` property, and the legacy `TableOps.set_index`
  primary-key path. Use the database-native index API instead; use pandas on a
  fetched frame for row-label alignment.

## [0.16.1] - 2026-10-23

### Fixed
- DuckDB upload sampling: use `to_arrow_table()` instead of removed `fetch_arrow_table()` (DuckDB >=2.0).
- GroupBy fillna refactored into its own `groupby_fillna` sub-module; removed redundant flat `groupby_fillna()` API.
- Transform alias methods (`get_dummies`, `cut`, `qcut`, …) no longer create redundant cache entries.
- Stats: `autocorr` lineage recording; `datetime_diff` cache already enabled.

### Added
- `MemFrame.__version__`, `__active_db__`, `__connected__` properties.

## [0.16.0] - 2026-10-18

### Added
- **Index ops (metadata-only)**: `set_index`/`reset_index`/`get_index`/`reindex`/`reindex_like` + `index` property on the dataset context — MultiIndex positioning, `append`, `verify_integrity`, pandas-safe `nearest` matching, ffill/bfill/limit fills. Zero writes to user tables (registry metadata only); `reset_index(names=...)` removed, callers are pointed at `rename()`. Tests: `tests/integration/ops/test_index.py` + SQL-fingerprint snapshot of registry writes. Docs: `docs/api/index.md` + nav/README.
- **Linear interpolate**: `interpolate(column)` fills numeric gaps by linear interpolation over positional order (islands + `FIRST_VALUE` windows), direction-aware `limit` gating and `limit_area`; pandas doc vectors as parity. **`order_by`** takes a column (or list) to sequence the interpolation instead of row order — values still write back to their original rows (`NULLS LAST`, ties nondeterministic). Response carries the new `cleaned_<col>_interpolated` name, `order_by` metadata and the sample.
- **Replace**: `replace_values` rewrites cell values — exact or regex, scalar/list/dict/nested value shapes, single column or the whole table — per-column `CASE` with a cast to the column's own type and a `_regex_replace` dialect hook (ClickHouse override); repeat-safe (previous `cleaned_*` columns never leak into later all-column expansion).
- **Duplicated**: `duplicated()` returns the same physical-row mask pandas gives, kept positionally aligned: a cache clone holds every row plus a boolean `duplicated` column, source table never mutated.
- **Whole-table stats**: `column=None` fans out over compatible columns on every stats method (`mean`, `sum`, `std`, `unique`, `nunique`, `value_counts`, …) using a single-sample 3-way family detection — inapplicable columns are skipped (pandas `numeric_only` spirit), zero compatible columns is a clear failure.
- **value_counts without column**: `value_counts()` returns top-N counts per column in one call as `{column: {value: count, ...}}`.
- **ContextManager properties**: `columns`, `dtypes` and `shape` read live table facts without holding a call.
- **Deep-cache everywhere**: `deep_cache=True` accepted across all orchestrators (arithmetic, cleaning, chunked, datetime, filter, groupby, inspection, reshape, stats, transform, window, sorting, selection) instead of a hand-picked few; predicate-identity cache keys for filter calls. `MemFrame(deep_cache=...)` remains the master switch.
- **`mf.DataFrame` constructor**: pandas-style dataset creation on the connected backend — dict, rows+`columns`, `pd.Series` or `pd.DataFrame` input, `dtype` applied to every column — returning a context with the full operation surface.
- **PDF reports carry pandas equivalents**: result records now include the pandas expression alongside each memframe call across all domains, for the report generator.

### Fixed
- **Identifiers address themselves**: `SQLIdentifierSanitizer.sanitize` no longer rewrites spaces/dashes (only quote-breaking characters are neutralized; callers still quote), and raises `ConfigurationError` on `None`/empty/NUL instead of returning a different name. Columns like `"sale price"`/`"a-b"` now query themselves, including on SyncDB tables.
- **DuckDB concurrency**: the shared connection is serialized with a re-entrant pool lock; opidx allocation is serialized per dataset; cast/upload/delete/cache sequences run inside real `Backend.transaction()` calls (best-effort compensation on ClickHouse), each CSV retry attempt starts from a fresh staging table.
- **Deep-cache correctness**: cache entries are validated against the base table fingerprint and scope id before reuse; invalidated cache tables are dropped from the schema they were recorded in.
- **Strict-backend casts**: ClickHouse renders non-finite floats (`nan`/`inf`) as `CAST(... AS Float64)` literals instead of syntax errors; PostgreSQL `regclass` size probes bind parameters instead of splicing literals; index want-list/fill operations cast want-values and fill literals per backend dtype, and missing reindexed columns take the fill value's own type.
- **Interpolate samples**: the response sample reads in physical row order, so `order_by=True` sequencing never reorders returned rows.
- **ClickHouse**:
  - Filter `create_flag` writes now carry the `WHERE` clause every `ALTER TABLE ... UPDATE` mutation requires (the missing clause broke all flag writes with a syntax error at end of query).
  - Index registry writes (lightweight `UPDATE`) run only once the registry table has materialized block-number/offset columns; setup enables both settings idempotently, also on pre-existing tables.
  - `interpolate` no longer uses a correlated subquery in the rebuild join (unsupported in CH joins): the physical-order stamp is computed in an inner CTE layer (mixed `OVER (ORDER BY ...)` + `OVER ()` windows in one SELECT leaked the sorted order), and the merged column is aliased so the rebuilt table keeps clean column names.
  - Boolean columns are stored as native `Bool` (was `UInt8`): values round-trip as `True`/`False` and whole-table stats classify them like DuckDB/PostgreSQL (excluded from `mean`/`sum`, included in `proportions`).

## [0.15.1] - 2026-10-01

### Added
- **Filter `create_flag`**: `filter`/`afilter` accept `create_flag=True` — proper-subset matches write a boolean `filter_flag` column in place onto the source table (`True` for matching rows, `False` for the rest, null-predicate rows read `False`). Empty and full-table matches skip the flag; fixed name with `filter_flag_1`, … auto-suffix on collision; the raw response carries `flag_column` (name or `None`). ClickHouse uses `Bool` + `ALTER UPDATE` with a `system.mutations` wait.
- **Flag tests**: 7 integration cases (subset in string and predicate forms, empty/full/off skips, null reads `False`, refilter dedupe).
- **Docs**: filter page Flag Column section and string-only rewrite; README local dev via `uv sync` + `uv build`.

## [0.15.0] - 2026-09-30

### Added
- **Filter (new domain)**: row filtering via `ContextManager` — predicate objects (`F.num`/`F.cat`/`F.time` composed with `&`, `|`, `~`, `^`) and string expressions (`"salary >= 50000 && status == 'active'"`, `and`/`or` keywords, quoted literals, date literals, `col.dt.<field>` extractions). Cross-dtype mixing with no same-type restriction, `columns` subsets, and `chunk_size` async streaming (requires `deep_cache=True`); source tables are never mutated.
- **Filter tests**: `tests/unit/test_filtering_response.py` (11: predicates, parser, chunk iterator, SQL-compile asserts) + `tests/integration/ops/test_filter.py` (29: per-family values vs pandas, cross-dtype both forms, `~`/`^`, ilike/regex, NULLs, relative time, tz-aware, streaming, parse errors, DuckDB/PostgreSQL/ClickHouse backend config).
- **Filter docs**: `docs/api/filter.md` (predicate vs query forms, cross-dtype examples with executed outputs, streaming caveat) + sidebar nav + README link.

### Changed
- **Filter core split**: `core/analytix/filter_II.py` is now a `filter_II/` package (`base.py` + `duckdb`/`postgres`/`clickhouse` + `factory.make_filtering_ops`); the orchestrator builds via the factory. Base holds the shared flow with one dialect hook (`_engine_clause` for the ClickHouse MergeTree clause).
- **Filter packaging**: `filter_I.py` and `filter_II/` now live under a `core/analytix/filter/` package with full re-exports; predicates stay unified (backend-agnostic by context flags, no per-backend copies).

### Fixed
- **XOR param duplication**: reusing one compiled predicate string repeated `?` markers without adding params on DuckDB/ClickHouse; each occurrence is now compiled separately.
- **Chunk iterator relocation**: the lazy iterator captured the source schema while deep-cache moves the table to the cache schema; it now resolves the live location on first pull.
- **ClickHouse datetime reads**: the httpx fallback returned `Date`/`DateTime` columns as raw strings; values are now parsed via the response `meta` types (unparseable values pass through).

## [0.14.1] - 2026-09-29

### Fixed
- **Python 3.10 import**: `core/analytix/comparison/base.py` used `datetime.UTC` (added in Python 3.11), which broke importing the comparison package on 3.10; switched to `timezone.utc`. Caught by the `tox py310` job (full unit suite green there).

## [0.14.0] - 2026-09-28

### Added
- **Comparison (new domain)**: element-wise comparison of two columns via `ContextManager` — predicate form (`compare("salary >= bonus")`) and query form (`compare("salary", "bonus", ">=")`, sync + `a`-prefixed async) across `==`, `!=`, `>`, `<`, `>=`, `<=`. Numeric/categorical/datetime routing with automatic timestamp casts, `cmp_<col>_<op>_<col>` result columns on fresh cache tables; the source table is never mutated.
- **Comparison tests**: `tests/unit/test_comparison_response.py` (9: both call forms, all three type families, error paths, naming helpers) + `tests/integration/ops/test_compare.py` (20: per-operator values vs pandas, NULL semantics, expression forms, mutation safety, DuckDB/PostgreSQL/ClickHouse backend config).
- **Comparison docs**: `docs/api/comparison.md` (predicate vs query forms, type routing, result-column table, errors, caching) + sidebar nav + README link.

### Changed
- **Comparison core split**: `core/analytix/comparison.py` is now a `comparison/` package (`base.py` + `duckdb`/`postgres`/`clickhouse` + `factory.make_comparison_ops`); the orchestrator builds via the factory. Base holds the shared flow on DuckDB/PostgreSQL-flavoured defaults plus dialect hooks (`_engine_clause`, `_datetime_cast`) and ClickHouse keeps the single-CTAS structural override. Generated SQL is proven byte-identical by the unchanged unit + integration suites.

### Fixed
- **ClickHouse placeholder rendering**: `?` inside already-rendered quoted literals (e.g. cache signatures carrying `"?"` args) was eaten as a positional placeholder, shifting the rest and failing with `Not enough parameters for ClickHouse query`; the renderer now skips quoted regions in a single pass, keeping both arity guards.

## [0.13.1] - 2026-09-25

### Added
- **GroupBy window `map_feature`**: opt-in `map_feature=True` LEFT JOINs window feature columns back onto the original table on full row identity (same swaps and rerun/collision rules as the other groupby ops); threaded through the rolling/expanding engines, specials, datetime engines, orchestrator dispatch, and direct/builder wrapper methods.
- **GroupBy window integration**: `test_map_feature_single/multi_groupby` + `test_map_feature_expanding` (values vs pandas merge, no key duplication).

### Changed
- **GroupBy window core split**: `core/analytix/groupby_window.py` is now a `groupby_window/` package (`base.py` + `duckdb`/`postgres`/`clickhouse` + `factory.make_groupby_window_ops`); the orchestrator builds via the factory. Split verified by a normalizing body-equivalence check plus the unchanged SQL fingerprint.

### Fixed
- **Orphaned `@staticmethod`** from the split silenced every ClickHouse map call (`missing 'sig'`); moved home to `_compute_ewm_array`.
- **ClickHouse async-mutation race**: rerun drops finished after the rebuild started (`Cannot add column ... already exists`); new `_after_drop_columns` hook polls `system.mutations` on ClickHouse (all three groupby ops).
- **Duplicate-column guard**: after any map, follow-up ops exclude stale feature columns from the source projection (`_source_star`; byte-identical `*` otherwise) — fixes post-map reruns on Postgres/ClickHouse.
- **ClickHouse `quantile_transform` denominator**: `(rank-1)/n` → `(rank-1)/nullIf(n-1, 0)`, matching PG/DuckDB and the documented `[0,1]` range.

## [0.13.0] - 2026-09-25

### Added
- **GroupBy window integration**: `tests/integration/ops/test_groupby_window.py` (16: rolling/expanding values vs pandas, multicolumn, multi-agg, no-order fallback, `map_feature`, mutation safety, real pandas mirrors in PDF reports).
- **GroupBy window `map_feature`**: opt-in `map_feature=True` LEFT JOINs window feature columns back onto the original table on full row identity (same swaps and rerun/collision rules as the other groupby ops); threaded through the rolling/expanding engines, specials, datetime engines, orchestrator dispatch, and direct/builder wrapper methods.
- **T/F contract tests**: explicit `map_feature=False` (original untouched, group table still produced) and `True`-then-`False` (columns persist, fresh table) across all three groupby integration suites.
- **GroupBy window docs**: `docs/api/groupby/groupby_window.md` (dual entry points, multicol/multi-agg, per-family notes, honest EWM-unavailable note).

### Changed
- **Unified `GroupBy` facade carries the real window builder**: `ctx.groupby(*cols).rolling(...)` / `.expanding(...)` are live; flat `rolling`/`expanding` behavior unchanged.

### Fixed
- **`_error_response` extras compat**: `GroupbyWindowOps` override accepts extras (e.g. `group_cols`) like the pre-split engine, instead of raising `TypeError` inside the split base signature.

## [0.12.0] - 2026-09-25

### Added
- **GroupBy cumulative (new domain)**: group-wise running computations via the unified `ContextManager.groupby(*columns)` facade — `cumsum`/`cumprod`/`cummax`/`cummin`/`cummean`/`cumcount`/`cumstd`/`cumvar` (sync + `a`-prefixed async, `(column, order_col=None, target_col=None)`) backed by backend-native partitioned windows across DuckDB, PostgreSQL, and ClickHouse (ClickHouse uses a `_mf_row_num` fallback when unordered).
- **GroupBy cumulative `map_feature`**: opt-in `map_feature=True` LEFT JOINs the new running-value column back onto the original table on full row identity (same swaps and rerun/collision rules as GroupBy Stats).
- **GroupBy cumulative tests**: `tests/unit/test_groupby_cumulative_response.py` (19: per-op values, routing, error shapes, map/rerun/collision) + `tests/unit/test_groupby_cumulative_sql_fingerprint.py` (11 scenarios × 3 backends); `tests/integration/ops/test_groupby_cumulative.py` (11: per-op, multicolumn, `map_feature`).
- **GroupBy docs section**: sidebar `GroupBy` section with `Stats` + new `Cumulative` pages; `map_feature` documented on both.
- **GroupBy stubs fix**: `groupby.pyi` now declares the full routed surface (was init/repr only, invisible to type checkers); `map_feature` added to all `groupby_cumulative.pyi` methods. Proven with pyright, 0 errors.

### Changed
- **GroupBy cumulative core split**: `core/analytix/groupby_cumulative.py` is now a `groupby_cumulative/` package (`base.py` + `duckdb`/`postgres`/`clickhouse` + `factory.make_groupby_cumulative_ops`); the orchestrator builds via the factory.
- **Unified `GroupBy` facade**: explicit `ContextManager.groupby(*columns)` returns one object routing stats/cumulative calls (window builder deferred as `None`); flat `cumsum/...` behavior unchanged.
- **PostgreSQL test compares**: integration numeric asserts coerce `Decimal`/`float` via `pd.to_numeric` (Postgres returns `Decimal` for aggregates).

## [0.11.0] - 2026-09-24

### Added
- **GroupBy (new domain)**: group-by aggregations via `ContextManager` — direct `agg(group_cols, agg_dict)`/`aagg` and a fluent builder (`groupby("region").sum("sales")`, all 14 stats + `a`-prefixed async forms) plus grouped `event_rate` — backed by backend-native SQL across DuckDB, PostgreSQL, and ClickHouse. Each call writes a `<table>__op_<n>` cache table; the source table is never mutated.
- **GroupBy `map_feature`**: opt-in `map_feature=True` LEFT JOINs the new `<column>_<stat>` feature columns back onto the original table under the same name (DuckDB `CREATE OR REPLACE`, PostgreSQL create-swap-rename, ClickHouse atomic `EXCHANGE TABLES`). Identical re-runs drop and re-add their own columns (tracked by `groupby_map` marker rows); foreign name collisions fail with an error. Only the group table is recorded by `@record_call`.
- **GroupBy tests**: `tests/unit/test_groupby_stats_response.py` (24: values, builder/direct, error shape, event rate, map/rerun/collision, multicolumn, stacked specs) + `tests/unit/test_groupby_stats_sql_fingerprint.py` (7 scenarios × 3 backends); `tests/integration/ops/test_groupby_stats.py` (21 × backends incl. multi-column agg dicts, multicolumn group-by, `map_feature` single/multi, `Decimal`-tolerant compares for PostgreSQL).
- **GroupBy docs**: `docs/api/groupby/groupby_stats.md` (Public API, per-stat semantics, event rate, map-back, backend behavior, mkdocstrings reference); memFrame nav is now flat per-page sections with no dropdown.

### Changed
- **GroupBy core split**: `core/analytix/groupby_stats.py` (single backend-branching `GroupByStatsOps`) is now a `groupby_stats/` package — `base.py` holds the shared flow on DuckDB-flavoured defaults plus dialect hooks, `duckdb.py`/`postgres.py`/`clickhouse.py` override function spellings, epoch extraction, table creation, and the map-back swap; `factory.make_groupby_stats_ops(adapter)` dispatches on `isinstance`. The orchestrator builds the ops via the factory. Generated SQL is proven byte-identical by the unchanged `groupby_stats_sql_fingerprint.json` snapshot.

### Fixed
- **GroupBy `event_rate` precedence**: `COUNT(*) / (A - B / 86400)` divided before subtracting, yielding ~1e-9/day on all backends; now `COUNT(*) / ((A - B) / 86400)`.
- **Python 3.10 import**: `core/analytix/groupby_stats.py` used `datetime.UTC` (added in Python 3.11); switched to `timezone.utc`. Caught by the `tox py310-py313` CI job.

## [0.10.2] - 2026-09-22

### Changed
- **Window core split**: `core/analytix/window.py` (single backend-branching `WindowOps`) is now a `window/` package — `base.py` holds the shared `WindowOps` with DuckDB-flavoured defaults plus dialect hooks (`_row_id_col`, `_std_agg`/`_var_agg`, `_datetime_epoch_expr`, `_median_epoch_sql`, `_from_epoch_expr`, `_avg_fn`/`_count_fn`, `_quantile_cont_sql`, `_ewm_row_types`, `_ewm_uses_stage_table`); `duckdb.py`/`postgres.py`/`clickhouse.py` override the hooks and the structurally divergent operations (PostgreSQL's correlated-subquery quantile and Python `nunique` fallback, ClickHouse's single-pass windows); `factory.make_window_ops(adapter)` dispatches on `isinstance`. The orchestrator builds the ops via the factory. Generated SQL is proven byte-identical by the unchanged `window_sql_fingerprint.json` snapshot.

### Fixed
- **PostgreSQL EWM type names**: restored `BIGINT`/`DOUBLE PRECISION` in the EWM `VALUES` cast (the split initially defaulted to DuckDB's `DOUBLE`); caught by the live window integration suite.

### Docs
- Window page: removed SQL snippets; added examples omitting `order_by`.
- Cumulative page: added examples omitting `order_col`.

## [0.10.1] - 2026-09-21

### Fixed
- **Python 3.10 import**: `core/analytix/window.py` used `datetime.UTC` (added in Python 3.11), which broke importing memFrame on 3.10; switched to `timezone.utc`. Caught by the `tox py310-py313` CI job.

## [0.10.0] - 2026-09-21

### Added
- **Window (new domain)**: rolling, expanding, and exponentially-weighted ops via `ContextManager` — direct calls (`rolling`/`arolling`, `expanding`/`aexpanding`, `ewm`/`aewm`) and a fluent builder (`on(column).rolling(n).mean(...)`, `.expanding(...)`, `.ewm(...)`) — backed by backend-native SQL across DuckDB, PostgreSQL, and ClickHouse. `WindowOps` is a single backend-branching engine (no factory split); the orchestrator detects the column dtype (numeric / datetime / categorical) and maps each requested function to the dtype-appropriate engine method, chaining multi-function requests into one cache table. Datetime rolling supports `min`/`max`/`mean`/`median`/`mode` (epoch conversion); EWM is numeric-only with `com`/`span`/`halflife`/`alpha`, `adjust`, `ignore_na`, and `min_periods`.
- **Window tests**: `tests/unit/test_window_response.py` (10: values, multi-func chaining, dtype/error shapes, datetime rolling, EWM, fluent builder) + `tests/unit/test_window_sql_fingerprint.py` (21 scenarios × 3 backends, fixture `window_sql_fingerprint.json`); `tests/integration/ops/test_window.py` (31 tests × 3 backends: shuffled unordered fixture, no-`order_by` cases, multi-func, null handling, datetime rolling, a `min`/`max`/`count`/`mean`/`sum`/`std`/`sem`/`rank`/`nunique`/`first`/`last` sweep, and edge windows `w=1` / `w>frame`).
- **Window docs**: `docs/api/window.md` (Public API, dtype support matrix, per-op semantics, fluent builder, backend behavior, mkdocstrings reference) + nav entry after `Cumulative`.
- **Wrapper type stubs**: `window.pyi` and `merging.pyi`.
- **Adaptive logos**: dark/light logo variants for the docs site (`palette` light/dark toggle + scheme-aware nav-logo swap) and `<picture>` swaps in `README.md` / `docs/index.md`.

### Fixed
- **PostgreSQL `rolling_quantile`**: ordered-set aggregate `PERCENTILE_CONT(...) WITHIN GROUP (...)` rejects a window frame (`OVER is not supported for ordered-set aggregate percentile_cont`); the PostgreSQL branch now computes the windowed quantile per-row in a correlated-subquery `CREATE TABLE AS`, matching the DuckDB `QUANTILE_CONT` path. SQL fingerprint regenerated.

## [0.9.0] - 2026-09-18

### Added
- **Cumulative (new domain)**: 8 ops via `ContextManager` (`cumsum`/`cumprod`/`cummax`/`cummin`/`cummean`/`cumcount`/`cumstd`/`cumvar` — pandas `expanding()` sense, `(column, order_col=None, target_col=None)`) backed by backend-native SQL across DuckDB, PostgreSQL, and ClickHouse. `CumulativeOps` base holds the shared engine (PostgreSQL/DuckDB share clone → `ADD COLUMN` → `UPDATE … FROM` on `ctid`/`rowid`); ClickHouse overrides hooks plus one structural CTAS (`MergeTree ORDER BY tuple()`, synthetic `_ch_rowid` for default order). Population `STDDEV_POP`/`VAR_POP` (`stddevPop`/`varPop` on ClickHouse); `cumcount` is `BIGINT`/`UInt64`.
- **Cumulative tests**: `tests/unit/test_cumulative_response.py` (11: values, order/target variants, all-ops, error shape) + `tests/unit/test_cumulative_sql_fingerprint.py` (24 scenarios × 3 backends); happy path verified live on PostgreSQL and ClickHouse.
- **Cumulative docs**: `docs/api/cumulative.md` (datetime-style: Public API, per-op params, backend behavior, mkdocstrings reference); nav after `Arithmetic` + README docs line.
- **Cumulative refactor**: split `core/analytix/cumulative.py` (`DataCumulativeOps`) into `cumulative/` (`CumulativeOps` base + `duckdb`/`postgres`/`clickhouse` + `factory.make_cumulative_ops`, responses via shared `ok()`/`fail()`); SQL proven unchanged by the existing fingerprint snapshot.

## [0.8.0] - 2026-09-17

### Added
- **Transform (new umbrella, Tier1+2)**: 7 ops via `ContextManager` (`robust_scale`/`robust`, `maxabs_scale`/`maxabs`, `normalize`, `log_transform`/`log`, `quantile_transform`/`quantile`, `power_transform`/`power` (yeo-johnson λ=0.5, box-cox), `ordinal_encode`/`ordinal` — `0..n-1` alphabetical) backed by backend-native SQL across DuckDB, PostgreSQL, and ClickHouse. `Transform` is `sklearn transform` / `pandas transform` sense.
- **Transform docs**: `docs/api/preprocessing.md` now `# Transform` (title-only, file kept `preprocessing.md`), table 15→22 ops, `Source: src/memframe/...` fix, members 28→44; nav `Clean`/`Merge`/`Transform` + README docs line.
- **Transform tests**: `tests/unit/test_preprocessing_response.py` 4→11 (happy/canonical/error/public API) + `tests/integration/ops/test_preprocessing.py` 16→23 (20→23 on duckdb, pg/ch verified).
- **Docs titles**: `Cleaning`→`Clean`, `Merging`→`Merge` (title-only, filenames kept).

### Fixed
- `numeric_minmax_scale` PG integer division (`CAST DOUBLE PRECISION`).
- `categorical_{label,frequency,target}_encode` ClickHouse `source.*` collision (`_ch_join_key` alias).

### Changed
- None beyond Transform/docs titles.

## [0.7.2] - 2026-09-15

### Fixed
- **DuckDB's notebook progress bar** no longer appears on every operation. Local DuckDB sessions now set `enable_progress_bar=false` (and `enable_progress_bar_print=false`), so the black bar DuckDB renders into the cell output — and its injected JS that errors on Colab — is disabled. Regression-asserted in `tests/unit/test_pool.py`.

## [0.7.1] - 2026-09-15

### Changed
- **Merge/join/concat return a live `ContextManager`** on the new output table instead of a `DataFrame` snapshot. Outputs are persisted as cache tables and are chainable (`merged.head()`, `merged.merge(...)`, or usable as the `right_ops` of another merge); deep-cache replays return a context too. `chunk_size` no longer changes the public return type. Docs updated.
- **Library logging is silent by default** — memFrame no longer installs `StreamHandler`s or sets `INFO` at import, so notebooks (Colab/Kaggle) stop printing per-operation lines to stderr; the plot renderer's `print()` calls became `logger.debug`. Opt in with `memframe.enable_logging()`.

### Fixed
- **Merging across schemas**: each side is qualified with its own schema, so a merged output (cache schema) can be chained with an upload-schema dataset.

## [0.7.0] - 2026-09-14

### Added
- **Merging (new umbrella)**: `merge`/`amerge`, `join`/`ajoin`, and `concat`/`aconcat` via `ContextManager`, joining dataset contexts on shared keys (`on`, or split `left_on`/`right_on`; `join` falls back to common columns) with `inner`/`left`/`right`/`outer`/`cross`/`left_anti`/`right_anti`, `merge` suffixes vs `join` `lsuffix`/`rsuffix`, timestamp↔date auto-cast, and row/column `concat` with `ignore_index`. Backend-native SQL across DuckDB, PostgreSQL, and ClickHouse.
- **Merging tests**: `tests/unit/test_merging_response.py` (28: happy/error/streaming/public API) + `test_merging_sql_fingerprint.py` (40 scenarios × 3 backends, fixture `merging_sql_fingerprint.json`) + `tests/integration/ops/test_merging.py` (9 ops on DuckDB/Postgres/ClickHouse).
- **Merging docs**: `docs/api/merging.md` + nav entry (`mkdocs.yml`) and README/index/getting-started links.

### Changed
- **Merging core split** into `base` plus per-backend modules (`duckdb`/`postgres`/`clickhouse` + factory) via `make_merge_ops`, mirroring `sorting`/`reshape`/`selection`; SQL fingerprints prove byte-identical output. Hooks: `_auto_cast_join_columns`, `_create_table_as`.

## [0.6.0] - 2026-09-12

### Added
- **Reshape (new umbrella)**: 8 ops via `ContextManager` (`explode`/`aexplode`, `melt`/`amelt`, `pivot`/`apivot`, `pivot_table`/`apivot_table`, `crosstab`/`acrosstab`, `transpose`/`atranspose`, `rank`/`arank`, `groupby_rank`/`agroupby_rank`) backed by backend-native SQL across DuckDB, PostgreSQL, and ClickHouse. Coverage includes bracket-list explode, melt unpivot, pivot with duplicate guard, pivot_table aggregation, crosstab frequency/aggregation with `margins`/`normalize`, stateless transpose (ClickHouse single-query vs TEMP tables on DuckDB/Postgres), and `rank`/`groupby_rank` with `average`/`min`/`max`/`dense`/`first` + `pct`.
- **Reshape docs**: `docs/api/reshape.md` under **Reshape** umbrella + nav entry (`mkdocs.yml:62`) and README link; `mkdocs build --strict` passes.
- **Reshape tests**: `tests/unit/test_reshape_response.py` (18: happy/error/chunked/public API) + `test_reshape_sql_fingerprint.py` (11 scenarios × 3 backends, fixture `reshape_sql_fingerprint.json`) + `tests/integration/ops/test_reshape.py` (8 ops × 3 backends, 8/8 on DuckDB/Postgres/ClickHouse).

### Fixed
- `ReshapingOps._generate_cache_table_name`: `fetch_val` → `fetchval` (all 8 ops previously errored with `'DuckDBBackend' has no attribute 'fetch_val'`).
- `crosstab` `margins` SQL: col-name parse `rstrip` → `strip().rstrip` (trailing newline left `"), SUM("` syntax error).
- `transpose` integration: order-insensitive `sort_values("column_name")` + `astype(str)` for ClickHouse `Nullable(String)`; `explode` fixture bracketed strings (uploader cannot ingest real `list<>` columns).
- `_fetch_in_chunks`: cache-schema fallback (`memframe_cache` on `deep_cache` move) — 8 call sites now pass `backend=` (mirrors `sorting`).

### Changed
- **Reshape core split** into `base` plus per-backend modules (`duckdb`/`postgres`/`clickhouse` + factory) via `make_reshaping_ops`, mirroring `sorting`/`selection`; SQL fingerprints prove byte-identical output. Hooks: `_safe_numeric_expr`, `_get_table_columns`, `_build_explode_sql`, `_count_all_expr`/`_filtered_agg_expr`/`_normalize_ratio_expr`, `_transpose_unpivot_source`, `_pct_rank_expr`.

## [0.5.1] - 2026-09-11

### Changed
- **Sorting core split** into `base` plus per-backend modules (`duckdb`/`postgres`/`clickhouse` + factory) via `make_sorting_ops`, mirroring selection/inspection; SQL fingerprints prove byte-identical output. Responses now use the shared `ok()`/`fail()` envelope (payload-identical).
- Sorting docs point at `core/analytix/sorting/` package instead of the removed single file.

## [0.5.0] - 2026-09-09

### Added
- **Sorting**: `sort_values` via `ContextManager` (`sort_values` / `asort_values`) backed by SQL `ORDER BY` with `ascending`, `na_position` (`first`/`last`, ClickHouse sentinel for non-default), `columns` subset handling, and chunked streaming via async iterator. Coverage includes single- and multi-column sorts, null positioning, and `columns` subset on DuckDB, Postgres, and ClickHouse with result-table persistence.

### Fixed
- Sorting integration harness: corrected column-order expectation for `columns` subset (`columns` + `by` order).

### Changed
- None beyond sorting addition.

## [0.4.0] - 2026-09-08

### Added
- **Datetime Wave 1 ops** (`ctx.dt.*`): day/month names, two-column `diff`, `to_datetime` (format, epoch units, raise/coerce), `between`/`before`/`after` filters, `select_year`/`select_month`.
- **Datetime Wave 2**: `resample` moved from inspection to `ctx.dt` with multi-aggregation, `group_by`, and label control; new `asfreq` reindexing with forward/backward fill.
- **Datetime Wave 3**: calendar-aware `add_offset` (years through days plus Mon–Fri business-day mode).
- **Plotly figures embedded as PNG in plot PDF reports** via a shared `_plot_pdf` helper (kaleido raster branch with graceful placeholder fallback); kaleido added to dev extras.

### Fixed
- **Postgres resample/asfreq SQL**: `mean` maps to `AVG` on all backends, `median` to `percentile_cont` on Postgres; asfreq grid uses native `generate_series` on Postgres.
- **ClickHouse datetime**: day/month names via `DATE_FORMAT`, nullable result column for `to_datetime` coerce, proven `add<Unit>` date-math family plus `IGNORE NULLS` fill windows.
- **Plot PDF teardown**: report rendering no longer calls matplotlib-only `suptitle` on plotly Figures.
- **Python 3.10 compat**: `timezone.utc` replaces `datetime.UTC` / `datetime.utcnow`.

### Changed
- **Datetime core split** into `base` plus per-backend modules (`duckdb`/`postgres`/`clickhouse` + factory), mirroring inspection; SQL fingerprints prove byte-identical output.

## [0.3.1] - 2026-09-02

### Changed
- **Sync API runs on one shared background event loop**: `async_to_sync` no longer spins a fresh `asyncio.run` per call — the asyncpg pool is no longer torn down/rebuilt on every sync call and the DuckDB connection is used from a single thread. Sync APIs called from a coroutine already running on the shared loop now raise a `RuntimeError` pointing at the async form.
- **Dataset contexts snapshot the active `data_id` at creation**: a later `set_active()` no longer retargets an existing context mid-flight (upload/`aset_active` contexts already behaved this way).

### Fixed
- **SQL-injection hardening**: `fillna` constant fill values are escaped, the `iloc` raw-WHERE escape hatch rejects multi-statement strings, `map` placeholder substitution no longer corrupts function names, identifiers are quote-doubled everywhere, identifier validation rejects trailing newlines, agent credentials use `SecretStr`, and the dashboard guardrail page HTML-escapes model output.
- **Postgres numeric-text casts**: the arithmetic text-cast hook emitted DuckDB-only `TRY_CAST` (syntax error on Postgres); emulated with a numeric-pattern CASE guard, junk text still becomes NULL.
- **CSV typed-stream retries skip already-flushed rows** instead of re-inserting them (duplicated rows on mid-stream conversion failures).
- **Stale agent context**: `domain_context` caches are cleared by `invalidate()`/`advance_table()` — the previous table's schema is no longer served after a table switch.
- **Deep cache**: DataFrame/Series signatures include a content hash (same-shape frames can no longer collide into wrong cache hits).
- **Plot fetches capped at 10k rows**; AI-plot PNG rendering runs off-loop with a timeout so a hung Chromium cannot freeze the event loop.
- **Planner `UnexpectedModelBehavior`**: `SubQueryNode.query` coerces dict → string, planner `retries=3`, heuristic fallback for `value counts`/`correlation` (fixes dashboard one-sentence flake on `gpt-oss:120b-cloud`).

### Refactor / CI
- Remove dead `DB_TO_PANDAS_DTYPE_MAP` 80-line map — zero runtime consumers (`helper.py:75-154`).
- Dedup CI: delete duplicated `tox.yml` workflow (keep `ci.yml:tox`), shrink `tox.ini:deps`.
- Remove `chardet`/`kaleido` from core deps — stdlib `utf-8` decode loop + best-effort PNG (`plot.py` already `except Exception: png=None`).

### Internal
- The four analytix packages (cleaning, arithmetic, selection, stats) are consolidated onto hook bases mirroring `inspection/` — 10.3k → 6.3k lines, with SQL-fingerprint regression harnesses (182 scenarios × 3 backends) proving per-backend SQL unchanged.
- Ops integration assertions are order-insensitive (result samples come from unordered SELECTs; ClickHouse merges reorder rows under load).

## [0.3.1rc1] - 2026-09-02

### Changed
- **Sync API runs on one shared background event loop**: `async_to_sync` no longer spins a fresh `asyncio.run` per call — the asyncpg pool is no longer torn down/rebuilt on every sync call and the DuckDB connection is used from a single thread. Sync APIs called from a coroutine already running on the shared loop now raise a `RuntimeError` pointing at the async form.
- **Dataset contexts snapshot the active `data_id` at creation**: a later `set_active()` no longer retargets an existing context mid-flight (upload/`aset_active` contexts already behaved this way).

### Fixed
- **SQL-injection hardening**: `fillna` constant fill values are escaped, the `iloc` raw-WHERE escape hatch rejects multi-statement strings, `map` placeholder substitution no longer corrupts function names, identifiers are quote-doubled everywhere, identifier validation rejects trailing newlines, agent credentials use `SecretStr`, and the dashboard guardrail page HTML-escapes model output.
- **Postgres numeric-text casts**: the arithmetic text-cast hook emitted DuckDB-only `TRY_CAST` (syntax error on Postgres); emulated with a numeric-pattern CASE guard, junk text still becomes NULL.
- **CSV typed-stream retries skip already-flushed rows** instead of re-inserting them (duplicated rows on mid-stream conversion failures).
- **Stale agent context**: `domain_context` caches are cleared by `invalidate()`/`advance_table()` — the previous table's schema is no longer served after a table switch.
- **Deep cache**: DataFrame/Series signatures include a content hash (same-shape frames can no longer collide into wrong cache hits).
- **Plot fetches capped at 10k rows**; AI-plot PNG rendering runs off-loop with a timeout so a hung Chromium cannot freeze the event loop.

### Internal
- The four analytix packages (cleaning, arithmetic, selection, stats) are consolidated onto hook bases mirroring `inspection/` — 10.3k → 6.3k lines, with SQL-fingerprint regression harnesses (182 scenarios × 3 backends) proving per-backend SQL unchanged.
- Ops integration assertions are order-insensitive (result samples come from unordered SELECTs; ClickHouse merges reorder rows under load).

## [0.3.0] - 2026-08-28

### Added
- **Ollama Cloud support**: the AI gateway now forwards an explicit `base_url`/`api_key` (e.g. `https://ollama.com/v1`) for Ollama Cloud instead of assuming a local daemon; `OLLAMA_BASE_URL` remains a fallback and the `localhost:11434` default is preserved.

### Fixed
- **Plots and dashboards render in Colab/Jupyter**: figures now embed plotly.js **inline**, so `df.bar`/`df.scatter`/`df.line`/`df.pie`/`df.scatter_3d`/`df.bar_polar` and the dashboard API render interactively without fetching plotly.js from the blocked `cdn.plot.ly` CDN. `smart_show()` no longer calls `fig.show()` inside a notebook; the kernel auto-displays the returned figure.
- **AI agent dynamic re-enable**: `AnalyticsAgent` rebuilds when memframe AI settings change, preserving chat history.

## [0.3.0rc3] - 2026-08-26

### Changed
- **Schema/table rename**: the three auto-created namespaces and their inner tables are now prefixed `memframe_` to avoid collisions in shared databases — `upload` → `memframe_upload`, `cache` → `memframe_cache`, `registry` → `memframe_csv_registry`; inner tables `csv_registry` → `memframe_csv_registry` and `cache_registry` → `memframe_cache_registry` (the cache-registry table lives in `memframe_csv_registry` — a schema on DuckDB/PostgreSQL, a database on ClickHouse). Existing databases are not auto-migrated; fresh databases pick up the new names.
- `aset_active`/`set_active` now return the dataset `ContextManager` (instead of the bare `data_id` string), so activation flows straight into operations: `ctx = mf.set_active(data_id); ctx.select_dtypes(...)`. `get_active_table()` still returns the active `data_id`.

### Performance
- ClickHouse backend reuses a pooled `httpx` client with connection keep-alive per event loop, replacing per-query client creation that opened a new TCP connection for every statement (much faster integration runs).

## [0.3.0rc2] - 2026-08-24

### Fixed
- **Dashboard now renders in notebooks (Colab/Jupyter)**: the dashboard was composed as one Plotly figure but displayed via `display(HTML(...))`, whose `<script>` is stripped by notebook sanitization (blank dashboard). It now displays the native `go.Figure` via Plotly's mimebundle in a live kernel. Terminal/browser rendering unchanged.

## [0.3.0rc1] - 2026-08-23

### Added
- **AI Dashboard**: one-shot natural-language sentence produces an auto dashboard; renders as a single full-screen Plotly canvas with every DataFrame shown as a table (scalar/dict/list sub-query results now render correctly).
- **Query guardrail**: validates requests and returns a graceful "blocked" message instead of failing on unsupported queries.
- **Opt-in Logfire observability**: bring-your-own-key tracing across all agents (enable via `logfire_enabled`/`logfire_token`); host metrics via the optional `system-metrics` extra; traces flushed at the end of `achat`/`adashboard`.
- **SyncDB**: register pre-existing DuckDB/PostgreSQL/ClickHouse tables into the csv_registry as datasets.
- Unit-test parallelism via `pytest-xdist`.

### Changed
- Renamed the `memframe_ai` logger name to `memframe.ai`.
- `memframe_ai` docs reorganized under `docs/memframe-ai/` (agent, dashboard, observability).
- The `[logfire]` extra now installs the `[ai]` runtime, so `pip install "memframe[logfire]"` pulls in `pydantic-ai` automatically.

### Fixed
- Logfire configuration is resilient when the `system-metrics` extra is absent (host metrics are skipped instead of disabling all tracing).

## [0.2.2] - 2026-08-19

### Changed
- Data Quality Reports (missing-values, completeness, numeric summary, profile report) relocated from the cleaning module to the inspect module.
- Removed bivariate association methods (chi_square, cramers_v, theil_u, mutual_information) and their categorical wrappers.
- CONTRIBUTING.md: added a distinct `[refactor]` commit tag (pure restructuring, no behavior/public-API change) separate from `[upgrade]`.
- README and docs: documented that every call compiles to backend-native SQL; added Open-in-Colab badge.

## [0.2.1] - 2026-08-17

### Fixed
- Postgres `.corr()`/`.cov()` now compute via streaming in-memory numpy for wide
  feature sets, removing the Postgres aggregate-explosion hang and greatly
  speeding up wide correlation/covariance matrices.
- DuckDB `.corr()` recursion-depth failure fixed for large column-pair counts.
- Arithmetic `add`/`subtract`/`multiply`/`divide` now correctly handle
  vector-scalar operands (column ± scalar, scalar ± column, negative and float
  scalars); scalar-scalar operands are now rejected with a clear `OperationError`.
- Fixed `clip` date parsing bug.

## [0.2.0] - 2026-08-16

### Changed
- (BREAKING) `df.chat()` / `achat()` return shape changed: `answer` is now a
  compact `sub_queryN`-style status string; `blocks` / `return_blocks` removed.
- Operation-result DataFrame is now returned in full (all rows, all columns)
  via new `result` and `results` keys.
- Inline notebook display uses pandas/Colab's default truncation instead of
  forcing every row inline (which hung notebooks on large tables).
- LLM tool-return payload stays capped (`max_output_rows`) to bound agent
  context; full data is still returned to the caller.

### Removed
- `src/memframe_ai/format.py` and the block/`return_blocks` machinery
  (`analytics._package`, `ContextManager.achat`, `entrypoints`).

### [0.1.3] - 2026-08-15

### Changed
- Public operation results are now raw values (DataFrame, dict, scalar, or
  streaming async iterator) instead of the internal response envelope.
  Operations that fail raise `OperationError` instead of returning an
  `is_error` dict.
- All `tests/integration` and `tests/integration/ops` tests updated to the
  new raw public API.

### Added
- Unit tests covering the public result boundary (`test_public_results.py`).

### Docs
- `docs/api/{cleaning,arithmetic,stats,inspect,selection}.md` updated to the
  raw return types.

## [0.1.1] - 2026-08-13

### Changed
- Removed two debug `print()` statements from `CleaningOrchestrator`
  (`Inferred :` and `detected_dtype--------- :`) that were leaking into
  agent chat output.

### Notes
- Same `0.1.0` feature set; this is a packaging/cleanup patch.

## [0.1.0] - 2026-08-13

### Added
- Database-backed DataFrame API across DuckDB, PostgreSQL, and ClickHouse.
- Async-first surface with sync equivalents for every operation.
- Upload from CSV, Parquet, or pandas DataFrame.
- Inspection, selection, cleaning, statistics, arithmetic, Plotly charts.
- Two-level cache: lineage audit + replayable result tables.
- Optional AI agent layer (`memframe_ai`) for natural-language data work.
- Conventional commit tags (`[feat]`, `[fix]`, `[upgrade]`, `[ci]`, `[docs]`,
  `[add]`, `[remove]`) documented in `CONTRIBUTING.md`.
- Slim README with Quick Start, AI Agent section, and links to per-domain
  docs in `docs/api/`.