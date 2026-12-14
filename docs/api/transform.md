# Transform

> **Example data:** copy the setup cell from [Example Data](example-data.md) into Colab once, then run the examples below. Examples use that `ctx`; local frames are shown inline.

Source: `src/memframe/wrappers/analytix/transform.py`

`TransformWrapper` is the public feature-engineering interface exposed
through a `ContextManager`. It provides sklearn/pandas-style numeric scaling,
binning, polynomial expansion, interaction terms, categorical encoding,
quantile/power transforms, cyclical datetime features, and SQL-expression
`map` columns, compiled to backend-native SQL across DuckDB, PostgreSQL, and
ClickHouse. Every call writes its generated columns into the active source
table, records a source ref, and returns the narrow involved/generated
DataFrame; no cache copy is created.

Users normally call transform directly on a dataset context returned by an
upload operation:

```python
# ctx is defined in the Example Data setup
ctx["age_scaled"] = ctx.scale(column="age")
ctx["salary_robust"] = ctx.robust_scale(column="salary", quantile_range=(25, 75))
encoded = ctx.onehot(column="region", max_categories=10)
cyclical = ctx.cyclical_encode(column="event_time", features=["month", "dow"])
```

```python
# ctx is defined in the Example Data setup
await ctx.aset("age_scaled", await ctx.ascale(column="age"))
await ctx.aset("salary_robust", await ctx.arobust_scale(column="salary"))
await ctx.aset("sales_log", await ctx.alog_transform(column="sales", base="e", epsilon=1))
encoded = await ctx.aonehot(column="region", max_categories=10)
```

`transform` is top-level (`ctx.scale`, not `ctx.dt.*`) — `dt` is reserved for `DateTimeWrapper` (`floor/ceil/round` would otherwise collide with `ArithmeticWrapper`).

Single-column transform outputs can be named with assignment:

```python
ctx["scaled_age"] = ctx.scale("age")
ctx["city_code"] = ctx.label_encode("city")
ctx["mapped"] = ctx.map("age * 2", columns=["age"])
```

Without an assignment the automatic name is used (`transformed_<col>_<suffix>`,
`mapped_<col>`). Operations that generate multiple columns — `poly` with
`degree > 2`, `onehot`, `get_dummies`, `cyclical_encode`, and `map` over
multiple columns — cannot be assigned; the assignment raises and removes the
generated columns. See [Column Assignment](assignment.md).

The lower-level files are implementation details:

- `src/memframe/core/analytix/transform/base.py` holds the DuckDB-flavoured
  shared engine (helpers `_exec`/`_fetch`/`_fetch_sample`/`_qualified_table`/`_generate_cleaned_column_name`/`_add_new_column`/`_count_non_null`/`_ch_create_table_as` + `_success`/`_error`).
- `src/memframe/core/analytix/transform/postgres.py` / `clickhouse.py` / `duckdb.py`
  override where SQL differs (`PERCENTILE_CONT` vs `quantile` vs `quantiles`, `CAST` for PG ints, CTAS `MergeTree() ORDER BY tuple()` for CH).
- `src/memframe/core/analytix/transform/factory.py` dispatches `make_transform_ops(adapter)` on `isinstance`.
- `src/memframe/core/orchestrator/analytix/transform.py` resolves the
  active dataset context (`_get_active_context`) and passes persistence metadata (`backend`/`data_id` via `record_call(deep_cache=True)`).
- `src/memframe/wrappers/analytix/transform.py` exposes synchronous (`scale`) and asynchronous (`ascale`) public methods via `async_to_sync`.

## Public API

Every operation has synchronous and asynchronous forms:

| Synchronous | Asynchronous | Purpose |
| --- | --- | --- |
| `map(func, na_action=None, columns=None, datetime_action="skip")` | `await amap(...)` | Apply a SQL expression to columns |
| `scale(column)` | `await ascale(...)` | Z-score standard scaling |
| `minmax(column)` | `await aminmax(...)` | Min-max scaling to [0, 1] |
| `bin(column, bins=5, strategy="uniform")` | `await abin(...)` | Uniform or quantile binning |
| `poly(column, degree=2)` | `await apoly(...)` | Polynomial features up to degree |
| `interact(column1, column2)` | `await ainteract(...)` | Product interaction term |
| `onehot(column, max_categories=10)` | `await aonehot(...)` | One-hot encode top categories |
| `label_encode(column)` | `await alabel_encode(...)` | Frequency-ranked integer labels |
| `frequency_encode(column)` | `await afrequency_encode(...)` | Category frequency encoding |
| `target_encode(column, target_column)` | `await atarget_encode(...)` | Smoothed target-mean encoding |
| `binarize(column, value=None, condition=None)` | `await abinarize(...)` | 0/1 column from value or SQL condition |
| `cyclical_encode(column, features)` | `await acyclical_encode(...)` | Sin/cos features (`month`, `dow`, `hour`) |
| `get_dummies(column, max_categories=10)` | `await aget_dummies(...)` | Alias for `onehot` |
| `cut(column, bins=5, strategy="uniform")` | `await acut(...)` | Alias for `bin` |
| `qcut(column, bins=5)` | `await aqcut(...)` | Quantile binning |
| `robust_scale(column, quantile_range=(25,75))` | `await arobust_scale(...)` | Robust scaling `(x-median)/IQR` |
| `maxabs_scale(column)` | `await amaxabs_scale(...)` | MaxAbs scaling `x / max(|x|)` |
| `normalize(column, norm="l2")` | `await anormalize(...)` | Single-col sign (multi-col deferred) |
| `log_transform(column, base="e", epsilon=0)` | `await alog_transform(...)` | Log `ln`/`log10` with `x+eps>0` else NULL |
| `quantile_transform(column, output="uniform")` | `await aquantile_transform(...)` | Quantile to uniform `[0,1]` via rank |
| `power_transform(column, method="yeo-johnson")` | `await apower_transform(...)` | Power `sign*pow(|x|,0.5)` / Box-Cox |
| `ordinal_encode(column)` | `await aordinal_encode(...)` | Ordinal alphabetical `0..n-1` |

Public methods return the resulting DataFrame directly (sample, 10 rows by default via `_fetch_sample`). Invalid operations raise `OperationError` (envelope `is_error True`, `result None`, `involved_cols`/`generated_cols` populated).

## Usage Overview

Choosing a transform (like `datetime`’s `## Usage Overview`):

```python
# Numeric: pick a scaler by data shape
ctx["age_scaled"] = ctx.scale(column="age")                 # bell-shaped, mean 0, std 1
ctx["salary_robust"] = ctx.robust_scale(column="salary")       # heavy outliers → median/IQR, not mean/std
ctx["age_maxabs"] = ctx.maxabs_scale(column="age")  # bounded positive values → [-1,1]
ctx["sales_normalized"] = ctx.normalize(column="sales")           # single-col sign; multi-col L2 deferred
ctx["sales_log"] = ctx.log_transform(column="sales", epsilon=1)  # right-skewed → log1p

# Binning vs quantile
ctx["age_binned"] = ctx.bin(column="age", bins=5, strategy="uniform")  # equal-width
ctx["score_qcut"] = ctx.qcut(column="score", bins=4)                      # equal-frequency
ctx["score_quantile"] = ctx.quantile_transform(column="score", output="uniform") # rank → [0,1]
ctx["score_power"] = ctx.power_transform(column="score", method="yeo-johnson") # gaussianize

# Categorical: cardinality matters
dummies = ctx.onehot(column="region", max_categories=10)  # low-cardinality → k binary cols
ctx["region_label"] = ctx.label_encode(column="region")               # high-cardinality, frequency-ranked
ctx["category_ordinal"] = ctx.ordinal_encode(column="category")              # ordered categories (A<B<C) → alphabetical
ctx["region_freq"] = ctx.frequency_encode(column="region")               # count/n
ctx["region_target"] = ctx.target_encode(column="region", target_column="sales")  # high-cardinality + target
ctx["region_is_north"] = ctx.binarize(column="region", value="North")     # one-vs-all

# Datetime cyclical
cyclical = ctx.cyclical_encode(column="event_time", features=["month", "dow", "hour"])
```

```python
# Async equivalents
await ctx.aset("age_scaled", await ctx.ascale(column="age"))
await ctx.aset("salary_robust", await ctx.arobust_scale(column="salary", quantile_range=(10, 90)))
await ctx.aset("sales_log", await ctx.alog_transform(column="sales", base="10", epsilon=0))
```

Most transform methods materialize a new cache table (`<table>__op_<n>`) internally. The public return is the sample DataFrame; `new_table`, `involved_cols`, `generated_cols` remain internal to cache/AI.

## Map

`map` applies a SQL expression to compatible columns and writes the result as
`mapped_<column>` on the source table. Use `x` as the placeholder for the
current column.

```python
ctx["sales_map"] = ctx.map(
    func="x * 100",
    columns=["sales"],
)
```

```python
await ctx.aset(
    "region_map",
    await ctx.amap(
        func="UPPER(x)",
        columns=["region"],
        na_action="ignore",
    ),
)
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `func` | `str` | SQL expression using `x` as the current column placeholder. |
| `na_action` | `str` or `None` | `"ignore"` preserves nulls; `None` applies the expression normally. |
| `columns` | `list[str]`, `"*"`, or `None` | Columns to map. Defaults to all columns. |
| `datetime_action` | `str` | `skip` (default), `cast_string`, `extract_epoch`, `keep`, or `error`. |

The result contains the involved columns followed by the generated
`mapped_<column>` columns. The source is updated in place and the operation is
recorded as a cache `ref`; no separate result table is created.

## Numeric Scaling

All numeric scalers create a `DOUBLE PRECISION` column `transformed_<col>_<suffix>` and populate via `UPDATE` (PG/DuckDB) or `SELECT … CASE` (CH CTAS). Nulls stay `NULL`.

### `scale`

Z-score standard scaling, like `sklearn.preprocessing.StandardScaler`: `z = (x - mean) / std` (`STDDEV_POP`, `AVG`).

```python
ctx["age_scaled"] = ctx.scale(column="age")
ctx["salary_scaled"] = ctx.scale(column="salary")
```

```python
await ctx.aset("age_scaled", await ctx.ascale(column="age"))
await ctx.aset("salary_scaled", await ctx.ascale(column="salary"))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Numeric column to scale. Must exist, type `INTEGER`/`FLOAT`/`DOUBLE` (text → use `clean.to_numeric` first). |

Generated: `transformed_<column>_standardized` (`DOUBLE PRECISION`). Example `age=[20,30,40]` → `mean=30,std=8.16` → `[-1.22,0,1.22]`.

Backend: PG/DuckDB `WITH stats AS (SELECT AVG(col) AS mean, STDDEV_POP(col) AS std FROM qualified WHERE col IS NOT NULL) UPDATE qualified SET new = CASE WHEN col IS NULL THEN NULL ELSE (col - stats.mean)/NULLIF(stats.std,0) END FROM stats`; CH `CROSS JOIN (SELECT avg(col) AS mean, stddevPop(col) AS std FROM source WHERE col IS NOT NULL)`.

Errors: unsupported backend → `NotImplementedError` wrapped as `is_error True`; missing column → `KeyError` → `is_error` envelope.

### `minmax`

Min-max to `[0,1]`, like `sklearn.preprocessing.MinMaxScaler`: `(x - min)/(max - min)`.

```python
ctx["age_minmax"] = ctx.minmax(column="age")
ctx["score_minmax"] = ctx.minmax(column="score")
```

```python
await ctx.aset("score_minmax", await ctx.aminmax(column="score"))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Numeric column. |

Generated `transformed_<column>_minmax`. `min==max` → `NULLIF(...,0)` → `NULL` (avoid div-zero).

Backend: PG needs `CAST(col AS DOUBLE PRECISION)` and `CAST((max-min) AS DOUBLE PRECISION)` to avoid integer division (`10/40=0` else). DuckDB and CH already promote.

### `robust_scale`

Robust scaling `(x - median)/IQR`, like `sklearn.preprocessing.RobServer` with `quantile_range=(25,75)` (IQR). Robust to outliers.

```python
ctx["salary_robust"] = ctx.robust_scale(column="salary", quantile_range=(25, 75))
ctx["sales_robust"] = ctx.robust_scale(column="sales", quantile_range=(10, 90))
```

```python
await ctx.aset("salary_robust", await ctx.arobust_scale(column="salary", quantile_range=(25, 75)))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Numeric column. |
| `quantile_range` | `tuple[int,int]` | Low/high percentiles, default `(25,75)`. Must satisfy `0<low<high<100`. |

Generated `transformed_<column>_robust`. `IQR=0` → `NULL`.

Backend: PG `PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY col)` + `PERCENTILE_CONT(0.25/0.75)`; DuckDB `quantile(col, [0.25,0.5,0.75]) AS qs` then `qs[2]` median, `qs[3]-qs[1]` IQR (list 1-indexed); CH `quantiles(0.25,0.5,0.75)(col) AS qs` → `qs[2]`/`qs[3]-qs[1]` via nested `SELECT`.

### `maxabs_scale`

MaxAbs `x / max(|x|)` → `[-1,1]`, like `sklearn.preprocessing.MaxAbsScaler` (sparse-safe).

```python
ctx["sales_maxabs"] = ctx.maxabs_scale(column="sales")
ctx["age_maxabs"] = ctx.maxabs_scale(column="age")
```

```python
await ctx.aset("sales_maxabs", await ctx.amaxabs_scale(column="sales"))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Numeric column. |

Generated `transformed_<column>_maxabs`. `max_abs=0` → `NULL`.

Backend: `MAX(ABS(CAST(col AS DOUBLE PRECISION)))` + `NULLIF`.

### `normalize`

Single-column sign `x / |x|` (`-1`, `0`, `1`), placeholder for `sklearn.preprocessing.Normalizer` row-wise `x/||x||`. Multi-column `L1`/`L2` across a feature matrix is deferred.

```python
ctx["sales_normalized_l2"] = ctx.normalize(column="sales", norm="l2")
ctx["sales_normalized_l1"] = ctx.normalize(column="sales", norm="l1")
```

```python
await ctx.aset("sales_normalized_l2", await ctx.anormalize(column="sales", norm="l2"))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Numeric column. |
| `norm` | `str` | `l1` or `l2` (currently single-col `sign`, `norm` ignored but validated). |

Generated `transformed_<column>_normalized` (`-1`/`0`/`1`, `NULL` preserved). Future: `norm` will switch to per-row vector norm when a `columns=[...]` API lands.

## Binning

### `bin`

Binning (`pd.cut` / `sklearn.preprocessing.KBinsDiscretizer` `strategy="uniform"`/`"quantile"`):

```python
ctx["age_binned"] = ctx.bin(column="age", bins=5, strategy="uniform")
ctx["score_binned"] = ctx.bin(column="score", bins=4, strategy="quantile")
```

```python
await ctx.aset("age_binned", await ctx.abin(column="age", bins=3, strategy="quantile"))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Numeric column. |
| `bins` | `int` | `>=2`, default `5`. |
| `strategy` | `str` | `uniform` (equal-width `MIN`/`MAX`/`bin_width`) or `quantile` (equal-frequency via `PERCENTILE_CONT`/`quantile`/`quantiles` + `CASE`/`multiIf`). |

Uniform: `LEAST(bins, FLOOR((x - min)/NULLIF(bin_width,0))+1)` → `bin_1`…`bin_N`. Quantile: pre-computed cut points `quantiles[i] ≤ x < quantiles[i+1]` (last bin `≤`). `NULL` → `missing`. Generated `transformed_<column>_binned` (`TEXT`).

Backend: PG `percentile_cont(array[...]) WITHIN GROUP`, DuckDB `quantile(col, [...])`, CH `quantiles(...)` array + `multiIf`.

Errors: unknown `strategy` → `is_error True` `"Unknown binning strategy: ..."`, `bins<2` not validated but yields single bin.

### `cut`, `qcut`, `get_dummies`

Aliases:

```python
ctx["age_cut"] = ctx.cut(column="age", bins=3)          # → bin uniform
ctx["age_qcut"] = ctx.qcut(column="age", bins=4)         # → bin quantile
result = ctx.get_dummies(column="region")         # → onehot
```

```python
await ctx.aset("age_cut", await ctx.acut(column="age", bins=3))
await ctx.aset("age_qcut", await ctx.aqcut(column="age", bins=4))
result = await ctx.aget_dummies(column="region", max_categories=5)
```

Parameters same as `bin`/`onehot`. `qcut` is `bin(..., strategy="quantile")`.

## Polynomial & Interaction

### `poly`

Polynomial expansion `pow2`…`pow{degree}`, like `sklearn.preprocessing.PolynomialFeatures(degree, include_bias=False)` single-feature case:

```python
result = ctx.poly(column="age", degree=3)  # → transformed_age_pow2, pow3
ctx["x_pow2"] = ctx.poly(column="x", degree=2)
```

```python
await ctx.aset("age_pow2", await ctx.apoly(column="age", degree=2))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Numeric column. |
| `degree` | `int` | `>=2`, default `2`. |

Generated `transformed_<column>_pow{d}` for `d=2..degree` (`DOUBLE PRECISION`, `POWER(col,d)`, `NULL` preserved). `degree=2` → one col, `degree=5` → 4 cols.

### `interact`

Product interaction `col1 * col2`:

```python
ctx["age_salary_interaction"] = ctx.interact(column1="age", column2="salary")
ctx["sales_age_interaction"] = ctx.interact(column1="sales", column2="age")
```

```python
await ctx.aset("age_salary_interaction", await ctx.ainteract(column1="age", column2="salary"))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column1` | `str` | Numeric column. |
| `column2` | `str` | Numeric column. |

Generated `transformed_<col1>_<col2>_interaction` (`DOUBLE PRECISION`, `NULL` if either `NULL`). `Rows with both non-null: min(cnt1,cnt2)` in message.

### `log_transform`

Log with `epsilon` guard, like `sklearn.preprocessing.FunctionTransformer(np.log1p)` / `PowerTransformer` log branch:

```python
ctx["sales_log"] = ctx.log_transform(column="sales", base="e", epsilon=1)   # ln(x+1)
ctx["sales_log10"] = ctx.log_transform(column="sales", base="10", epsilon=0)  # log10(x)
ctx["count_log"] = ctx.log_transform(column="count", base="e", epsilon=0.5)
```

```python
await ctx.aset("sales_log", await ctx.alog_transform(column="sales", base="e", epsilon=0))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Numeric column. |
| `base` | `str` | `e` (`LN`) or `10`/`ten` (`LOG`/`log10`). |
| `epsilon` | `float` | Added before log, default `0`. `x+eps` must be `>0`. |

`x IS NULL` or `x+eps <=0` → `NULL` (not error). Generated `transformed_<column>_log`.

Backend: PG/DuckDB `LN(CAST(col AS DOUBLE)+eps)` vs `LOG(...)`, CH `log(col+eps)` vs `log10(col+eps)`.

## Quantile & Power

### `quantile_transform`

Rank to uniform `[0,1]`, like `sklearn.preprocessing.QuantileTransformer(output_distribution="uniform")` (Gaussian `normal` via `erfinv` deferred, currently same rank):

```python
ctx["sales_quantile"] = ctx.quantile_transform(column="sales", output="uniform")
ctx["score_quantile_normal"] = ctx.quantile_transform(column="score", output="normal")  # currently uniform
```

```python
await ctx.aset("sales_quantile", await ctx.aquantile_transform(column="sales", output="uniform"))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Numeric column. |
| `output` | `str` | `uniform` (or `normal` — currently same `rank/(n-1)`). |

Formula `(rank - 1)/(n - 1)` (`ROW_NUMBER() OVER (ORDER BY col)-1`, CH `rank() OVER (ORDER BY col)`). `n=1` → `NULLIF(n-1,0)` → `NULL`. Generated `transformed_<column>_quantile`.

### `power_transform`

Power `sign*pow(|x|,0.5)` (`yeo-johnson` λ=0.5) / Box-Cox `(pow(x,0.5)-1)/0.5` for `x>0` else `NULL`, simplified `sklearn.preprocessing.PowerTransformer` (MLE for `λ` deferred):

```python
ctx["sales_power"] = ctx.power_transform(column="sales", method="yeo-johnson")
ctx["sales_boxcox"] = ctx.power_transform(column="sales", method="box-cox")  # requires x>0
```

```python
await ctx.aset("sales_power", await ctx.apower_transform(column="sales", method="yeo-johnson"))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Numeric column. |
| `method` | `str` | `yeo-johnson` (any `x`) or `box-cox` (`x>0` else `NULL`). |

Generated `transformed_<column>_power`.

## Categorical Encoding

### `onehot`

One-hot `0/1` per top category, like `pd.get_dummies` / `sklearn.preprocessing.OneHotEncoder(handle_unknown="ignore", max_categories=10)`:

```python
result = ctx.onehot(column="region", max_categories=10)
result = ctx.get_dummies(column="region", max_categories=5)
result = ctx.onehot(column="category", max_categories=3)  # top-3 only
```

```python
result = await ctx.aonehot(column="region", max_categories=10)
result = await ctx.aget_dummies(column="region")
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Categorical column. |
| `max_categories` | `int` | `>=1`, default `10`. Top-N by `COUNT(*) DESC`. |

Generated `transformed_<column>_<sanitized_value>` (`INTEGER` `0/1`, `sanitized` replaces `[^a-zA-Z0-9_]` with `_`, collisions merged via `IN` list). `NULL` → `0` in all cols.

### `label_encode`

Frequency-ranked `0..n-1`, like `sklearn.preprocessing.LabelEncoder` ordered by `COUNT(*) DESC` (not alphabetical):

```python
ctx["region_label"] = ctx.label_encode(column="region")
ctx["category_label"] = ctx.label_encode(column="category")
```

```python
await ctx.aset("region_label", await ctx.alabel_encode(column="region"))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Categorical. |

Generated `transformed_<column>_label` (`INTEGER`, `ROW_NUMBER() OVER (ORDER BY COUNT(*) DESC)-1`). Ties arbitrary.

### `ordinal_encode`

Alphabetical `0..n-1`, like `sklearn.preprocessing.OrdinalEncoder`:

```python
ctx["category_ordinal"] = ctx.ordinal_encode(column="category")  # S<M<L → 0,1,2 if sorted
ctx["region_ordinal"] = ctx.ordinal_encode(column="region")
```

```python
await ctx.aset("region_ordinal", await ctx.aordinal_encode(column="region"))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Categorical. |

Generated `transformed_<column>_ordinal` (`ROW_NUMBER() OVER (ORDER BY col)-1`). No `COUNT` ordering.

### `frequency_encode`

`COUNT(*)/n` per category, like `category_encoders.CountEncoder(normalize=True)`:

```python
ctx["region_freq"] = ctx.frequency_encode(column="region")
```

```python
await ctx.aset("region_freq", await ctx.afrequency_encode(column="region"))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Categorical. |

Generated `transformed_<column>_freq` (`DOUBLE PRECISION`, `CAST(COUNT(*) AS Float64)/ (SELECT COUNT(*) WHERE col IS NOT NULL)`).

### `target_encode`

Smoothed target mean `(cat_mean*cnt + global_mean*10)/(cnt+10)`, like `sklearn.preprocessing.TargetEncoder` / `category_encoders.TargetEncoder(smoothing=10)`:

```python
ctx["region_target"] = ctx.target_encode(column="region", target_column="sales")
ctx["category_target"] = ctx.target_encode(column="category", target_column="sales")
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Categorical. |
| `target_column` | `str` | Numeric target (must be `NOT NULL` for stats). |

Generated `transformed_<column>_target` (`DOUBLE PRECISION`, `NULL` if `col IS NULL`). Smoothing `10` is fixed (future: expose `smoothing` param).

### `binarize`

`0/1` via `value` or `condition`, like `sklearn.preprocessing.Binarizer(threshold)`:

```python
ctx["region_is_north"] = ctx.binarize(column="region", value="North")   # region='North' →1
ctx["age_over_30"] = ctx.binarize(column="age", condition="> 30")  # age>30 →1
ctx["score_present"] = ctx.binarize(column="score")                   # NOT NULL →1
```

```python
await ctx.aset("region_is_north", await ctx.abinarize(column="region", value="North"))
await ctx.aset("age_over_30", await ctx.abinarize(column="age", condition="> 30"))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Column. |
| `value` | `any` or `None` | `col = value` →1 else 0 (sanitized `is_<value>` suffix). |
| `condition` | `str` or `None` | SQL suffix `> 30`, `<= 100`, `IS NOT NULL` → `col <condition>` →1. |

Generated `transformed_<column>_is_<sanitized_value>` / `transformed_<column>_<sanitized_cond>` / `transformed_<column>_binary` (`INTEGER`).

## Datetime

### `cyclical_encode`

Sin/cos for `month`/`dow`/`hour`, for tree/linear models that need circular continuity:

```python
result = ctx.cyclical_encode(column="event_time", features=["month", "dow"])
result = ctx.cyclical_encode(column="event_time", features=["hour"])
result = ctx.cyclical_encode(column="event_time", features=["month", "dow", "hour"])
```

```python
result = await ctx.acyclical_encode(column="event_time", features=["month", "dow"])
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Datetime (`TIMESTAMP`/`DATE`/`TEXT` cast to `DateTime64(6)` on CH). |
| `features` | `list[str]` | `month` (12), `dow` (7, `toDayOfWeek`), `hour` (24). Unknown features skipped. |

Generated `transformed_<column>_<feat>_sin` + `cos` (`DOUBLE PRECISION`, `sin(2*pi*extract/period)`, `NULL` if `col IS NULL`). `month` via `EXTRACT(MONTH)` vs `toMonth(CAST(col AS Nullable(DateTime64(6))))`, etc. Requires `features` non-empty or returns `is_error True`.

## Return Values and Errors

Public transform methods return the resulting DataFrame directly (10-row sample via `LIMIT 10`). `OperationError` is raised for the `is_error` envelope (`error_message`, `involved_cols`, `generated_cols`, `result None`):

* Unknown `strategy` for `bin` → `"Unknown binning strategy: {strategy}"` (`is_error True`, `involved_cols=[col]`).
* `quantiles` failure (`NULL` result) → `"Failed to compute quantiles for numeric_bin."` / `"Empty quantile values returned"`.
* `cyclical_encode` without `features` → `"datetime_cyclical_encode requires 'features' parameter"`.
* `box-cox` on `x+eps <=0` → row `NULL` (not error, filtered per-row).
* Unsupported backend → `NotImplementedError` wrapped as `is_error True` (`"Unsupported database backend for transform operation: ..."`) — DuckDB/Postgres/ClickHouse only.
* Missing column → `KeyError` → `is_error`.

Envelope always keeps `result` key (`None` on error) so `is_operation_response`/`unwrap_response` treat errors canonically.

## Generated Tables

Every transform operation is non-destructive to the source upload table. Each operation:

1. Clones the source table into a new cache table (`<table>__op_<n>`, `deep_cache` via `cache_registry` `MAX(opidx)+1` or timestamp fallback), or `CREATE TABLE … AS SELECT *` for ClickHouse `MergeTree()`.
2. Adds result column(s) `transformed_*` (`ADD COLUMN IF NOT EXISTS <col> DOUBLE PRECISION/INTEGER/TEXT` on PG/DuckDB, CTAS `MergeTree() ORDER BY tuple()` on CH).
3. Populates via `UPDATE … FROM stats` (PG/DuckDB) or `SELECT … CASE` (CH) — single `UPDATE` for scalers, `CASE` per `bin` quantile, `POWER` loop for `poly`, `LEFT JOIN` + `_ch_join_key` alias for `label`/`frequency`/`target`/`ordinal` on CH.
4. Returns sample DataFrame (`_fetch_sample` 10 rows, `involved_cols` + `generated_cols`); `new_table` name is in the envelope (`result` unwrapped hides it, use `CacheManager` or `?` to inspect).

## Backend Behavior

Transform supports DuckDB, PostgreSQL, and ClickHouse:

* Identifiers sanitized via `SQLIdentifierSanitizer` and quoted (`"` vs `` ` ``).
* Aggregates: `AVG`/`STDDEV_POP` vs `stddevPop`, `MIN`/`MAX` vs `min`/`max`, `POWER` vs `pow`, `LN`/`LOG` vs `log`/`log10`, `PERCENTILE_CONT` (PG) vs `quantile([...])` (DuckDB) vs `quantiles(...)` array (CH), `ROW_NUMBER()` vs `rank()`, `toMonth`/`toDayOfWeek`/`toHour` (CH casts to `Nullable(DateTime64(6))` for `String` timestamps).
* PG integer `min`/`max` uses `CAST(col AS DOUBLE PRECISION)` to avoid integer division (same for `bin` uniform `bin_width`); CH already promotes.
* CH `LEFT JOIN` collisions (`category_col` in `source.*` + `ranked` subquery with same `col`) use `_ch_join_key` alias (`SELECT col AS _ch_join_key … ON source.col = ranked._ch_join_key`) to avoid `source.category_col` prefix (fixed for `label`/`frequency`/`target`/`ordinal` — `onehot` avoids join collision via `CASE` per value).
* CH uses `ENGINE=MergeTree() ORDER BY tuple()` for all new tables; `UPDATE` on PG/DuckDB is `UPDATE qualified SET … FROM stats`, on CH is `ALTER TABLE … UPDATE … WHERE 1 SETTINGS mutations_sync=1` only for cleaning (transform uses CTAS, so `mutations_sync` not needed).
* CH `quantiles` failure returns `is_error True` (same as PG/DuckDB `percentile_cont`).

## Errors

Transform methods raise `OperationError` for validation or backend failures. Check `error_message`, `involved_cols`, `generated_cols`:

* `bin` unknown `strategy` → `is_error True`.
* `quantile_transform` with `n=1` → `NULLIF(n-1,0)` → `NULL` rows (not error).
* `power_transform` `box-cox` on `x<=0` → `NULL` per row.
* `cyclical_encode` empty `features` → `is_error True`.
* Missing column / unsupported backend → `KeyError`/`NotImplementedError` → `is_error`.

## API Reference

::: memframe.wrappers.analytix.transform.TransformWrapper
    options:
      show_root_heading: true
      show_root_full_path: true
      members:
        - amap
        - map
        - ascale
        - scale
        - aminmax
        - minmax
        - abin
        - bin
        - apoly
        - poly
        - ainteract
        - interact
        - aonehot
        - onehot
        - alabel_encode
        - label_encode
        - afrequency_encode
        - frequency_encode
        - atarget_encode
        - target_encode
        - abinarize
        - binarize
        - acyclical_encode
        - cyclical_encode
        - aget_dummies
        - get_dummies
        - acut
        - cut
        - aqcut
        - qcut
        - arobust_scale
        - robust_scale
        - arobust
        - robust
        - amaxabs_scale
        - maxabs_scale
        - amaxabs
        - maxabs
        - anormalize
        - normalize
        - alog_transform
        - log_transform
        - alog
        - log
        - aquantile_transform
        - quantile_transform
        - aquantile
        - quantile
        - apower_transform
        - power_transform
        - apower
        - power
        - aordinal_encode
        - ordinal_encode
        - aordinal
        - ordinal
