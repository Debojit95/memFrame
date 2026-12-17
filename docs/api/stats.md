# Stats

> **Example data:** copy the setup cell from [Example Data](example-data.md) into Colab once, then run the examples below. Examples use that `ctx`; local frames are shown inline.

Source: `src/wrappers/analytix/stats.py`

`StatsWrapper` is the public statistics interface exposed through a
`ContextManager`. It provides pandas-like scalar statistics, numeric
distribution metrics, correlation and covariance matrices, categorical
association metrics, and datetime event summaries for the active backend table.

Users normally call stats methods directly on a dataset context returned by an
upload operation:

```python
# ctx is defined in the Example Data setup
result = ctx.mean(column="salary")
```

The same methods are also available from `ctx.stats`.

The lower-level files are implementation details:

- `src/core/analytix/stats.py` builds and executes backend-specific SQL.
- `src/core/orchestrator/analytix/stats.py` resolves the active dataset
  context, detects column families, and routes calls to numeric, categorical,
  or datetime implementations.
- `src/wrappers/analytix/stats.py` exposes synchronous and asynchronous public
  methods.

## Public API

Every stats operation has synchronous and asynchronous forms:

| Synchronous | Asynchronous | Purpose |
| --- | --- | --- |
| `count(column=None)` | `await acount(...)` | Count non-null values |
| `min(column=None)` | `await amin(...)` | Minimum numeric value or earliest datetime |
| `max(column=None)` | `await amax(...)` | Maximum numeric value or latest datetime |
| `mode(column=None, top_n=1)` | `await amode(...)` | Most frequent value or values |
| `unique(column=None)` | `await aunique(...)` | Distinct non-null values |
| `nunique(column=None)` | `await anunique(...)` | Number of distinct non-null values |
| `value_counts(column=None, top_n=10)` | `await avalue_counts(...)` | Top value frequencies (all columns when omitted) |
| `mean(column=None)` | `await amean(...)` | Numeric mean or mean datetime |
| `median(column=None)` | `await amedian(...)` | Numeric median or median datetime |
| `sum(column=None)` | `await asum(...)` | Numeric sum |
| `std(column=None)` | `await astd(...)` | Population standard deviation |
| `var(column=None)` | `await avar(...)` | Population variance |
| `sem(column=None)` | `await asem(...)` | Standard error of the mean |
| `mad(column=None)` | `await amad(...)` | Mean absolute deviation |
| `iqr(column=None)` | `await aiqr(...)` | Interquartile range |
| `range(column=None)` | `await arange(...)` | Numeric range, `max - min` |
| `skew(column=None)` | `await askew(...)` | Skewness |
| `kurtosis(column=None)` | `await akurtosis(...)` | Kurtosis |
| `entropy(column=None)` | `await aentropy(...)` | Entropy from value frequencies |
| `quantile(column=None, q=None)` | `await aquantile(...)` | One or more quantiles |
| `autocorr(column=None, lag=1)` | `await aautocorr(...)` | Autocorrelation at a lag |
| `coefficient_of_variation(column=None)` | `await acoefficient_of_variation(...)` | Standard deviation divided by mean |
| `outliers_iqr(column=None)` | `await aoutliers_iqr(...)` | Returns a dict of IQR outlier bounds (`q1`, `q3`, `iqr`, `lower_bound`, `upper_bound`) |
| `outliers_zscore(column=None, threshold=3.0)` | `await aoutliers_zscore(...)` | Returns a dict of z-score outlier bounds (`mean`, `std`, `threshold`, `lower_bound`, `upper_bound`) |
| `corr(columns=None)` | `await acorr(...)` | Numeric correlation matrix |
| `cov(columns=None)` | `await acov(...)` | Numeric covariance matrix |
| `proportions(column=None)` | `await aproportions(...)` | Category proportions |
| `datetime_diff(column, new_table=None)` | `await adatetime_diff(...)` | Adds a `{column}__diff_seconds` column to the source and returns a two-column result/cache table |
| `time_delta_stats(column)` | `await atime_delta_stats(...)` | Summary stats over datetime deltas |
| `event_rate(column, unit="day")` | `await aevent_rate(...)` | Event rate per time unit |
| `time_unit_counts(column, unit="day")` | `await atime_unit_counts(...)` | Counts grouped by a datetime part |
| `weekday_weekend_counts(column)` | `await aweekday_weekend_counts(...)` | Weekday versus weekend counts |
| `holiday_counts(column)` | `await aholiday_counts(...)` | New Year and Christmas counts |

Public methods return scalars, dictionaries, lists, or DataFrames directly.
Invalid operations raise `OperationError`. Matrix operations may create
internal result tables.

## Usage Overview

```python
# ctx is defined in the Example Data setup

print(ctx.mean(column="salary"))
```

```python
# ctx is defined in the Example Data setup

matrix = await ctx.acorr(columns=["sales", "score", "score"])
```

Stats methods are exposed directly through context forwarding. You can use
`ctx.mean(...)` or the explicit `ctx.stats.mean(...)` form.

## Return Values and Errors

The public API returns the computed scalar, dictionary, list, or DataFrame.
Failed operations raise `OperationError`. The full response envelope remains
internal for cache and AI execution.

Most stats methods ignore `NULL` values. Counts use non-null counts unless the
method description says otherwise.

## Dtype Routing

The orchestrator samples the target column and detects one of three column
families: `numeric`, `categorical`, or `datetime`.

The following methods route automatically:

| Method | Routing behavior |
| --- | --- |
| `count` | Numeric, categorical, or datetime non-null count |
| `min`, `max` | Datetime min/max for datetime columns; numeric min/max otherwise |
| `mode`, `unique`, `value_counts` | Categorical implementation for categorical columns; numeric implementation otherwise |
| `nunique` | Numeric, categorical, or datetime distinct count |
| `mean`, `median` | Datetime mean/median for datetime columns; numeric mean/median otherwise |

Numeric-only methods should be used on numeric columns. Categorical association
methods should be used on categorical columns. Datetime methods should be used
on date or timestamp columns.

## Whole-Table Statistics

Passing no column (`ctx.mean()`) computes the stat on every compatible
column and returns a `{column: value}` dictionary. Compatibility follows the
routing table above — only families with a dedicated implementation are
included, the rest are skipped (pandas `numeric_only` spirit):

| Method | Whole-table columns |
| --- | --- |
| `count`, `nunique`, `value_counts` | All columns |
| `min`, `max`, `mean`, `median` | Numeric and datetime |
| `mode`, `unique` | Categorical and numeric |
| `sum`, `std`, `var`, `sem`, `mad`, `iqr`, `range`, `skew`, `kurtosis`, `entropy`, `quantile`, `autocorr`, `coefficient_of_variation`, `outliers_iqr`, `outliers_zscore` | Numeric only |
| `proportions` | Categorical only |

```python
# ctx is defined in the Example Data setup

means = ctx.mean()  # {"salary": ..., "age": ..., ...} — text skipped
```

Detection runs once per call (a single 5000-row sample for all columns), then
each column takes exactly the single-column path — whole-table results always
agree with per-column calls. A table with no compatible column fails loudly
instead of returning an empty dict. Datetime-only methods (`time_delta_stats`,
`event_rate`, …) stay single-column.

## Common Parameters

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` or `None` | Column to analyze. Omitted means all compatible columns (see Whole-Table Statistics). Null values are ignored by most operations. |
| `column1` | `str` | First categorical column used in pairwise association methods. |
| `column2` | `str` | Second categorical column used in pairwise association methods. |
| `columns` | `list[str]` or `None` | Candidate numeric columns for matrix operations. If omitted, all backend columns are considered and non-numeric columns are filtered out. |
| `top_n` | `int` | Maximum number of values to return for ranked frequency operations. |
| `q` | `list[float]` or `None` | Quantiles to compute. Values should be between `0` and `1`. Defaults to `[0.25, 0.5, 0.75]`. |
| `lag` | `int` | Row lag used by autocorrelation. Defaults to `1`. |
| `threshold` | `float` | Z-score threshold for outlier detection. Defaults to `3.0`. |
| `unit` | `str` | Time unit for datetime grouping or rates. Supported values depend on the method. |

## Scalar Statistics

### `count`

`count` returns the number of non-null values in a column.

```python
result = ctx.count(column="salary")
```

```python
result = await ctx.acount(column="region")
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Column whose non-null values should be counted. |

### `min` and `max`

`min` and `max` return the smallest and largest non-null values. Datetime
columns are routed to datetime implementations, returning the earliest or
latest datetime.

```python
lowest = ctx.min(column="salary")
highest = ctx.max(column="salary")
```

```python
first_login = await ctx.amin(column="event_time")
last_login = await ctx.amax(column="event_time")
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Numeric or datetime column to summarize. |

### `mean` and `median`

`mean` and `median` summarize numeric columns. For datetime columns, values are
converted to epoch seconds, averaged or medianed, then converted back to a date
or timestamp.

```python
avg_salary = ctx.mean(column="salary")
median_salary = ctx.median(column="salary")
```

```python
avg_login = await ctx.amean(column="event_time")
median_login = await ctx.amedian(column="event_time")
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Numeric or datetime column to summarize. |

### `mode`

`mode` returns the most frequent non-null value. When `top_n=1`, `result`
contains a scalar value. When `top_n` is greater than `1`, `result` contains a
list of values in descending frequency order.

```python
top_department = ctx.mode(column="region")
top_scores = ctx.mode(column="score", top_n=3)
```

```python
result = await ctx.amode(column="region", top_n=5)
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Column whose most frequent values should be returned. |
| `top_n` | `int` | Number of modes to return. Defaults to `1`. |

### `unique` and `nunique`

`unique` returns the distinct non-null values. `nunique` returns only the
number of distinct non-null values.

```python
values = ctx.unique(column="region")
count = ctx.nunique(column="region")
```

```python
values = await ctx.aunique(column="region")
count = await ctx.anunique(column="region")
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Column whose distinct values should be computed. |

### `value_counts`

`value_counts` returns a dictionary of the most common non-null values and
their counts. Omit `column` to count every column at once — the result maps
each column name to its own value-counts dictionary (each capped at `top_n`).

```python
result = ctx.value_counts(column="region", top_n=10)
```

```python
result = await ctx.avalue_counts(column="region", top_n=5)
```

```python
all_counts = ctx.value_counts()
# {"region": {"North": 3, "South": 2}, "salary": {...}, ...}
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` or `None` | Column whose values should be counted. Omit for all columns. |
| `top_n` | `int` | Maximum number of value-count pairs to return per column. Defaults to `10`. |

## Numeric Statistics

Numeric statistics are intended for numeric columns. They return scalar values,
dictionaries, or lists depending on the operation.

```python
total = ctx.sum(column="salary")
std = ctx.std(column="salary")
outliers = ctx.outliers_iqr(column="salary")
```

```python
quantiles = await ctx.aquantile(column="salary", q=[0.1, 0.5, 0.9])
```

### Numeric Method Details

| Method | Parameters | Result |
| --- | --- | --- |
| `sum` | `column` | Sum of non-null values. |
| `std` | `column` | Population standard deviation using `STDDEV_POP`. |
| `var` | `column` | Population variance using `VAR_POP`. |
| `sem` | `column` | Sample standard deviation divided by square root of non-null count. |
| `mad` | `column` | Mean absolute deviation from the column mean. |
| `iqr` | `column` | 75th percentile minus 25th percentile. |
| `range` | `column` | Maximum minus minimum. |
| `skew` | `column` | Skewness using backend `SKEWNESS`. |
| `kurtosis` | `column` | Kurtosis using backend `KURTOSIS`. |
| `entropy` | `column` | Entropy calculated from value-count probabilities. |
| `quantile` | `column`, `q=None` | Dictionary keyed as `p_25`, `p_50`, etc. |
| `autocorr` | `column`, `lag=1` | Correlation between the current value and the lagged value. |
| `coefficient_of_variation` | `column` | Population standard deviation divided by average. |
| `outliers_iqr` | `column` | Dict of IQR outlier bounds: `q1`, `q3`, `iqr`, `lower_bound` (`Q1 - 1.5*IQR`), `upper_bound` (`Q3 + 1.5*IQR`). |
| `outliers_zscore` | `column`, `threshold=3.0` | Dict of z-score outlier bounds: `mean`, `std`, `threshold`, `lower_bound` (`mean - threshold*std`), `upper_bound` (`mean + threshold*std`). |

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Numeric column to analyze. |
| `q` | `list[float]` or `None` | Quantiles for `quantile`. Defaults to `[0.25, 0.5, 0.75]`. |
| `lag` | `int` | Offset used by `autocorr`. Defaults to `1`. |
| `threshold` | `float` | Z-score cutoff used by `outliers_zscore`. Defaults to `3.0`. |

## Matrix Statistics

### `corr`

`corr` computes a pairwise correlation matrix for numeric columns. If
`columns` is omitted, all backend columns are considered and non-numeric
columns are filtered out by the orchestrator.

```python
result = ctx.corr(columns=["salary", "bonus", "score"])
matrix = result
```

```python
result = await ctx.acorr()
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `columns` | `list[str]` or `None` | Candidate columns. Only columns detected as numeric are included. |

Return behavior:

- The method returns a correlation matrix (rendered per the active
  `MemFrame(renderer=...)`: plain-text preview by default, `pandas.DataFrame`
  with `renderer="pandas"`, or `polars.DataFrame` with `renderer="polars"`).
- The cache table name remains internal when persistence context is
  available.
- The generated backend table stores the matrix in long format with
  `column1`, `column2`, and `value`.

### `cov`

`cov` computes a pairwise sample covariance matrix for numeric columns.

```python
result = ctx.cov(columns=["salary", "bonus", "score"])
```

```python
result = await ctx.acov()
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `columns` | `list[str]` or `None` | Candidate columns. Only columns detected as numeric are included. |

Return behavior matches `corr`, except values are computed with sample
covariance.

## Categorical Statistics

Categorical stats operate on non-null category values.

### `proportions`

`proportions` returns category shares as a dictionary where each value is
`count / non_null_total`.

```python
result = ctx.proportions(column="region")
```

```python
result = await ctx.aproportions(column="region")
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Categorical column to summarize. |

## Datetime Statistics

Datetime stats operate on non-null date or timestamp values.

### `datetime_diff`

`datetime_diff` sorts the column and computes the difference in seconds between
each row and the previous row (pandas `.diff()` style; the first row is `NULL`),
writes it to a new `{column}__diff_seconds` column on the source table, and
returns a two-column preview containing only the involved datetime column and
the generated diff. The full diff column remains on the source; the cache
stores a source ref, so a cached rerun reads the preview without recomputing.
With `preview_rows=N`, the returned preview is capped (the source keeps every
row). If the target column already exists (for example after clearing the
cache), the diff is not recalculated.

```python
ctx["gap"] = ctx.datetime_diff(column="event_time")
```

```python
await ctx.aset("gap", await ctx.adatetime_diff(column="event_time"))
```

Without an assignment the diff column is named `{column}__diff_seconds`.
See [Column Assignment](assignment.md).

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Datetime column to analyze. |
| `new_table` | `str` or `None` | Name for the result table; a cache table is created when omitted. |

The method returns a DataFrame (the result table) containing the new diff column.

### `time_delta_stats`

`time_delta_stats` computes summary statistics over consecutive datetime
differences.

```python
result = ctx.time_delta_stats(column="event_time")
```

```python
result = await ctx.atime_delta_stats(column="event_time")
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Datetime column to analyze. |

The method returns a dictionary with keys such as `cnt`, `min_d`, `max_d`,
`avg_d`, `median_d`, and `std_d`, measured in seconds.

### `event_rate`

`event_rate` returns the number of non-null events divided by the time span
between the minimum and maximum timestamp.

```python
result = ctx.event_rate(column="event_time", unit="day")
```

```python
result = await ctx.aevent_rate(column="event_time", unit="hour")
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Datetime column to analyze. |
| `unit` | `str` | Rate denominator. Supported values are `second`, `minute`, `hour`, `day`, and `week`. Invalid values default to `day`. |

### `time_unit_counts`

`time_unit_counts` groups events by a date part and returns counts per part.

```python
result = ctx.time_unit_counts(column="event_time", unit="month")
```

```python
result = await ctx.atime_unit_counts(column="event_time", unit="dow")
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Datetime column to analyze. |
| `unit` | `str` | Date part to extract. Supported values are `hour`, `day`, `month`, `year`, `dow`, and `quarter`. Invalid values default to `day`. |

### `weekday_weekend_counts`

`weekday_weekend_counts` returns a dictionary with `weekday` and `weekend`
counts.

```python
result = ctx.weekday_weekend_counts(column="event_time")
```

```python
result = await ctx.aweekday_weekend_counts(column="event_time")
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Datetime column to analyze. |

### `holiday_counts`

`holiday_counts` returns counts for a small built-in holiday check. Currently
it classifies January 1 as `New Year`, December 25 as `Christmas`, and all
other dates as `non-holiday`.

```python
result = ctx.holiday_counts(column="event_time")
```

```python
result = await ctx.aholiday_counts(column="event_time")
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Datetime column to analyze. |

## Sync and Async Usage

Use async methods inside async code:

```python
result = await ctx.amean(column="salary")
```

Use sync methods from normal synchronous code:

```python
result = ctx.mean(column="salary")
```

Do not call sync methods from inside a running event loop. In async functions,
use the matching async method instead.
