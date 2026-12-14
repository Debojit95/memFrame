# Datetime

> **Example data:** copy the setup cell from [Example Data](example-data.md) into Colab once, then run the examples below. Examples use that `ctx`; local frames are shown inline.

Source: `src/memframe/wrappers/analytix/datetime.py`

`DateTimeWrapper` is the public datetime interface exposed through
`ContextManager.dt`. It provides pandas-like methods for extracting date parts,
day/month names, rounding to calendar units, timezone localization and
conversion, boolean calendar checks, timestamp conversion, string formatting
and parsing, timedelta arithmetic, durations, date filtering, resampling,
frequency conversion, calendar-aware offsets, replacement, and normalization.

`resample` lives here (moved from inspection): time-bucketed aggregation
belongs to the datetime domain. Use `ctx.dt.resample(...)` — the old
flat `ctx.resample(...)` no longer exists (see
[Inspect](inspect.md#table-utilities) for the migration note).

Users normally call datetime methods via the `dt` accessor on a dataset context
returned by an upload operation:

```python
# ctx is defined in the Example Data setup
ctx["event_year"] = ctx.dt.year("event_time")
```

```python
# ctx is defined in the Example Data setup
await ctx.aset("event_year", await ctx.dt.ayear("event_time"))
```

`datetime` is `dt`-only (`ctx.dt.*`) — not `ctx.year` — to avoid
collision with `ArithmeticWrapper` (`floor/ceil/round/add/sub`). Non-datetime
operations remain at the top level.

The lower-level files are implementation details:

- `src/memframe/core/analytix/datetime/` builds and executes backend-specific SQL
  (`base.py` holds the DuckDB-flavoured shared engine plus dialect hooks,
  `postgres.py`/`clickhouse.py` override per backend, `factory.py` dispatches).
- `src/memframe/core/orchestrator/analytix/datetime.py` resolves the active
  dataset context and passes persistence metadata.
- `src/memframe/wrappers/analytix/datetime.py` exposes synchronous and
  asynchronous public methods.

## Public API

Every datetime operation has synchronous and asynchronous forms:

| Synchronous | Asynchronous | Purpose |
| --- | --- | --- |
| `extract(column, field)` | `await aextract(...)` | Extract a datetime field |
| `year(column)` | `await ayear(...)` | Extract year |
| `month(column)` | `await amonth(...)` | Extract month |
| `day(column)` | `await aday(...)` | Extract day-of-month |
| `hour(column)` | `await ahour(...)` | Extract hour |
| `minute(column)` | `await aminute(...)` | Extract minute |
| `second(column)` | `await asecond(...)` | Extract second |
| `dayofweek(column)` | `await adayofweek(...)` | Extract day-of-week |
| `dayofyear(column)` | `await adayofyear(...)` | Extract day-of-year |
| `week(column)` | `await aweek(...)` | Extract week-of-year |
| `quarter(column)` | `await aquarter(...)` | Extract quarter |
| `floor(column, unit)` | `await afloor(...)` | Floor to calendar unit |
| `ceil(column, unit)` | `await aceil(...)` | Ceil to calendar unit |
| `round(column, unit)` | `await around(...)` | Round to calendar unit |
| `tz_localize(column, tz, ambiguous="raise", nonexistent="raise")` | `await atz_localize(...)` | Localize naive datetimes |
| `tz_convert(column, tz)` | `await atz_convert(...)` | Convert timezone |
| `is_month_start(column)` | `await ais_month_start(...)` | Flag month start |
| `is_month_end(column)` | `await ais_month_end(...)` | Flag month end |
| `is_year_start(column)` | `await ais_year_start(...)` | Flag year start |
| `is_year_end(column)` | `await ais_year_end(...)` | Flag year end |
| `is_quarter_start(column)` | `await ais_quarter_start(...)` | Flag quarter start |
| `is_quarter_end(column)` | `await ais_quarter_end(...)` | Flag quarter end |
| `days_in_month(column)` | `await adays_in_month(...)` | Days in month |
| `is_weekend(column)` | `await ais_weekend(...)` | Flag weekend |
| `is_weekday(column)` | `await ais_weekday(...)` | Flag weekday |
| `is_business_day(column)` | `await ais_business_day(...)` | Flag business day |
| `week_of_month(column)` | `await aweek_of_month(...)` | Week-of-month |
| `timestamp(column)` | `await atimestamp(...)` | Convert to Unix timestamp |
| `from_timestamp(column=None, value=None, tz=None)` | `await afrom_timestamp(...)` | Convert Unix timestamp to datetime |
| `strftime(column, fmt)` | `await astrftime(...)` | Format datetime to string |
| `strptime(column, fmt)` | `await astrptime(...)` | Parse string to datetime |
| `add(column, interval)` | `await aadd(...)` | Add interval |
| `sub(column, interval)` | `await asub(...)` | Subtract interval |
| `replace(column, **kwargs)` | `await areplace(...)` | Replace datetime components |
| `normalize(column)` | `await anormalize(...)` | Normalize to midnight |
| `day_name(column)` | `await aday_name(...)` | Weekday name (`Monday`…) |
| `month_name(column)` | `await amonth_name(...)` | Month name (`January`…) |
| `diff(col1, col2, unit="day")` | `await adiff(...)` | `col2 - col1` in a unit |
| `to_datetime(column, format=None, errors="raise", unit=None, tz=None)` | `await ato_datetime(...)` | Convert column to datetime |
| `between(column, start, end)` | `await abetween(...)` | Keep rows in range (inclusive) |
| `before(column, value)` | `await abefore(...)` | Keep rows strictly before value |
| `after(column, value)` | `await aafter(...)` | Keep rows strictly after value |
| `select_year(column, values)` | `await aselect_year(...)` | Keep rows whose year is in values |
| `select_month(column, values)` | `await aselect_month(...)` | Keep rows whose month is in values |
| `resample(column, freq, agg="count", value_columns=None, group_by=None, label="left", closed="left")` | `await aresample(...)` | Bucket datetimes and aggregate |
| `asfreq(column, freq, method=None)` | `await aasfreq(...)` | Reindex to a regular frequency |
| `add_offset(column, years=0, quarters=0, months=0, weeks=0, days=0, business_day=False)` | `await aadd_offset(...)` | Calendar-aware offset |

Public methods return the resulting DataFrame directly, capped by the
`preview_rows` setting (full frame by default). The generated column still covers
every source row. Invalid operations raise `OperationError`.

## Usage Overview

```python
# ctx is defined in the Example Data setup

ctx["event_year"] = ctx.dt.year("event_time")
ctx["event_day"] = ctx.dt.floor("event_time", "day")
ctx["event_is_weekend"] = ctx.dt.is_weekend("event_time")
ctx["event_day_name"] = ctx.dt.day_name("event_time")
sample = ctx.dt.resample("event_time", "ME", agg={"sales": "sum"})
sample = ctx.dt.between("event_time", "2026-01-01", "2026-01-31")
```

```python
# ctx is defined in the Example Data setup

await ctx.aset("event_year", await ctx.dt.ayear("event_time"))
await ctx.aset("event_month", await ctx.dt.afloor("event_time", "month"))
await ctx.aset("event_is_weekend", await ctx.dt.ais_weekend("event_time"))
await ctx.aset("event_day_name", await ctx.dt.aday_name("event_time"))
sample = await ctx.dt.aresample("event_time", "ME", agg={"sales": "sum"})
sample = await ctx.dt.abetween("event_time", "2026-01-01", "2026-01-31")
```

## Extract

### `extract`

Generic extractor. `field` must be one of the supported keys:

| Field | Aliases | Description |
| --- | --- | --- |
| `year` | — | Year |
| `month` | — | Month `1..12` |
| `day` | — | Day-of-month |
| `hour` | — | Hour `0..23` |
| `minute` | — | Minute |
| `second` | — | Second |
| `dayofweek` | `dow` | Day-of-week |
| `dayofyear` | `doy` | Day-of-year |
| `week` | `weekofyear` | Week-of-year |
| `quarter` | — | Quarter `1..4` |

```python
ctx["event_year"] = ctx.dt.extract("event_time", "year")
ctx["event_dow"] = ctx.dt.extract("event_time", "dow")
```

```python
await ctx.aset("event_quarter", await ctx.dt.aextract("event_time", "quarter"))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Datetime column. |
| `field` | `str` | Field to extract (see table). |

Unsupported fields return `is_error True` (`"Unsupported datetime field"`).

### `year`, `month`, `day`, `hour`, `minute`, `second`, `dayofweek`, `dayofyear`, `week`, `quarter`

Shortcuts for `extract`:

```python
ctx["event_year"] = ctx.dt.year("event_time")
ctx["date_month"] = ctx.dt.month("date")
ctx["event_dow"] = ctx.dt.dayofweek("event_time")
ctx["date_quarter"] = ctx.dt.quarter("date")
```

```python
await ctx.aset("event_year", await ctx.dt.ayear("event_time"))
await ctx.aset("date_month", await ctx.dt.amonth("date"))
```

Assign the result to name it:

```python
ctx["event_year"] = ctx.dt.year("event_time")
```

Without an assignment the automatic `dt_<column>_<field>` name is used (e.g.
`dt_event_time_year`). See [Column Assignment](assignment.md).

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Datetime column. |

## Rounding

### `floor`, `ceil`, `round`

Round datetimes to a calendar unit. Supported `unit` values are `year`,
`quarter`, `month`, `week`, `day`, `hour`, `minute`, `second`.

```python
ctx["event_day"] = ctx.dt.floor("event_time", "day")
ctx["event_month_end"] = ctx.dt.ceil("event_time", "month")
ctx["event_hour"] = ctx.dt.round("event_time", "hour")
```

```python
await ctx.aset("event_week", await ctx.dt.afloor("event_time", "week"))
await ctx.aset("event_year_start", await ctx.dt.aceil("event_time", "year"))
await ctx.aset("event_day", await ctx.dt.around("event_time", "day"))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Datetime column. |
| `unit` | `str` | Calendar unit to round to. |

Unsupported units return `is_error True`. DuckDB and PostgreSQL use
`DATE_TRUNC`/`INTERVAL`; ClickHouse uses `toStartOfDay`/`toStartOfMonth` etc.

## Timezone

### `tz_localize`

Localize naive datetimes to a timezone. `tz=None` removes timezone (casts to
timestamp).

```python
ctx["event_utc"] = ctx.dt.tz_localize("event_time", "UTC")
ctx["event_naive"] = ctx.dt.tz_localize("event_time", None)
```

```python
await ctx.aset("event_new_york", await ctx.dt.atz_localize("event_time", "America/New_York"))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Datetime column. |
| `tz` | `str` or `None` | Target timezone or `None` to strip. |
| `ambiguous` | `str` | `"raise"` (default); other values warn but are not fully supported in SQL engines. |
| `nonexistent` | `str` | `"raise"` (default); other values warn similarly. |

`ambiguous`/`nonexistent` other than `"raise"` produce a warnings list.

### `tz_convert`

Convert timezone-aware datetimes. `tz=None` converts to UTC and strips.

```python
ctx["event_utc_converted"] = ctx.dt.tz_convert("event_time", "UTC")
ctx["event_kolkata"] = ctx.dt.tz_convert("event_time", "Asia/Kolkata")
```

```python
await ctx.aset("event_utc_converted", await ctx.dt.atz_convert("event_time", "UTC"))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Datetime column. |
| `tz` | `str` or `None` | Target timezone. |

## Boolean Checks

All boolean checks create a `BOOLEAN` column `dt_<column>_<suffix>` and return
a sample DataFrame.

### `is_month_start`, `is_month_end`, `is_year_start`, `is_year_end`

```python
ctx["is_month_start"] = ctx.dt.is_month_start("event_time")
ctx["is_month_end"] = ctx.dt.is_month_end("event_time")
ctx["is_year_start"] = ctx.dt.is_year_start("event_time")
ctx["is_year_end"] = ctx.dt.is_year_end("event_time")
```

### `is_quarter_start`, `is_quarter_end`

```python
ctx["is_quarter_start"] = ctx.dt.is_quarter_start("event_time")
ctx["is_quarter_end"] = ctx.dt.is_quarter_end("event_time")
```

### `is_weekend`, `is_weekday`, `is_business_day`

`is_business_day` is currently `is_weekday` (`DOW 1..5`).

```python
ctx["event_is_weekend"] = ctx.dt.is_weekend("event_time")
ctx["is_weekday"] = ctx.dt.is_weekday("event_time")
ctx["is_business_day"] = ctx.dt.is_business_day("event_time")
```

### `days_in_month`, `week_of_month`

```python
ctx["event_days_in_month"] = ctx.dt.days_in_month("event_time")
ctx["event_week_of_month"] = ctx.dt.week_of_month("event_time")
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Datetime column. |

## Timestamp Conversion

### `timestamp`

Convert datetime to Unix timestamp (`DOUBLE PRECISION`).

```python
ctx["event_epoch"] = ctx.dt.timestamp("event_time")
```

```python
await ctx.aset("event_epoch", await ctx.dt.atimestamp("event_time"))
```

Uses `EXTRACT(EPOCH ...)` on PostgreSQL, `epoch()` on DuckDB,
`toUnixTimestamp()` on ClickHouse.

### `from_timestamp`

Convert Unix timestamp (column or scalar) to datetime.

The main example table has no epoch column, so this example uses a small
local frame:

```python
epoch = pd.DataFrame({"epoch_col": [1704067200, 1704153600, 1704240000]})
epoch_ctx = mf.DataFrame(epoch, filename="epoch")

epoch_ctx["epoch_time"] = epoch_ctx.dt.from_timestamp(column="epoch_col", tz="UTC")
result = epoch_ctx.dt.from_timestamp(value=1704067200, tz="UTC")
```

```python
await epoch_ctx.aset("epoch_time", await epoch_ctx.dt.afrom_timestamp(column="epoch_col"))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` or `None` | Column holding Unix timestamps. |
| `value` | `float` or `None` | Scalar Unix timestamp if `column` is omitted. |
| `tz` | `str` or `None` | Target timezone. |

One of `column` or `value` is required. Uses `TO_TIMESTAMP` / `toDateTime`
plus `toTimezone` on ClickHouse.

## Formatting

### `strftime`

Format datetime to string (`TEXT`).

```python
ctx["event_date_str"] = ctx.dt.strftime("event_time", "%Y-%m-%d")
```

```python
await ctx.aset("event_date_str", await ctx.dt.astrftime("event_time", "%Y-%m-%d"))
```

PostgreSQL converts via `_convert_strftime_format` (`%Y→YYYY`), DuckDB uses
`strftime()`, ClickHouse `formatDateTime()`. Non-timestamp columns are cast to
`TIMESTAMP`/`DateTime` first.

### `strptime`

Parse string column to datetime (`TIMESTAMP`) using a format.

The main table already has typed timestamps, so parsing examples use a small
local frame:

| `date_str` | `epoch` |
| --- | --- |
| `"2024-01-01"` | `1704067200` |
| `"2024-01-02"` | `1704153600` |
| `"2024-01-03"` | `1704240000` |

```python
dates = pd.DataFrame({
    "date_str": ["2024-01-01", "2024-01-02", "2024-01-03"],
    "epoch": [1704067200, 1704153600, 1704240000],
})
date_ctx = mf.DataFrame(
    dates, filename="dates", dtypes={"date_str": "VARCHAR"},
)

date_ctx["date_parsed"] = date_ctx.dt.strptime("date_str", "%Y-%m-%d")
```

```python
await date_ctx.aset("date_parsed", await date_ctx.dt.astrptime("date_str", "%Y-%m-%d"))
```

PostgreSQL `TO_TIMESTAMP(col, sql_fmt)`, DuckDB `strptime()`, ClickHouse
`parseDateTimeBestEffort()`.

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Column to format/parse. |
| `fmt` | `str` | Python `strftime` pattern. |

## Timedelta

### `add`, `sub`

Add or subtract an interval string.

```python
ctx["event_plus_day"] = ctx.dt.add("event_time", "1 day")
ctx["event_minus_hour"] = ctx.dt.sub("event_time", "1 hour")
```

```python
await ctx.aset("event_plus_week", await ctx.dt.aadd("event_time", "7 day"))
await ctx.aset("event_minus_half_hour", await ctx.dt.asub("event_time", "30 minute"))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Datetime column. |
| `interval` | `str` | Interval literal (e.g. `"1 day"`, `"3 month"`). |

Uses `INTERVAL '...'` on DuckDB/PostgreSQL and `INTERVAL ...` with
`toTimezone` handling on ClickHouse.

## Replacement and Normalization

### `replace`

Replace one or more datetime components in place (`year`, `month`, `day`,
`hour`, `minute`, `second`).

```python
ctx["event_replaced"] = ctx.dt.replace("event_time", year=2000, month=1)
```

```python
await ctx.aset("event_replaced", await ctx.dt.areplace("event_time", hour=0, minute=0))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Datetime column. |
| `**kwargs` | `int` | Components to replace: `year`, `month`, `day`, `hour`, `minute`, `second`. |

Unsupported keys return `is_error True`. Uses `MAKE_TIMESTAMP` / `makeDateTime`
with `EXTRACT` / `toYear` fallbacks.

### `normalize`

Normalize to midnight (`00:00:00`) of the same day.

```python
ctx["event_midnight"] = ctx.dt.normalize("event_time")
```

```python
await ctx.aset("event_midnight", await ctx.dt.anormalize("event_time"))
```

`DATE_TRUNC('day')` on DuckDB/Postgres, `toStartOfDay()` on ClickHouse.

## Names

### `day_name`, `month_name`

Weekday and month names as text (`dt_<column>_day_name`,
`dt_<column>_month_name`):

```python
ctx["event_day_name"] = ctx.dt.day_name("event_time")    # Monday, Tuesday, ...
ctx["event_month_name"] = ctx.dt.month_name("event_time")  # January, February, ...
```

```python
await ctx.aset("event_day_name", await ctx.dt.aday_name("event_time"))
await ctx.aset("event_month_name", await ctx.dt.amonth_name("event_time"))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Datetime column (text columns are cast). |

`DAYNAME`/`MONTHNAME` on DuckDB, `TO_CHAR(..., 'FMDay'/'FMMonth')` on
PostgreSQL (the `FM` prefix strips padding), `formatDateTime(..., '%A'/'%B')`
on ClickHouse. Ideal for group-by analytics (`day_name` → weekday volumes).

## Durations

### `diff`

Two-column duration: `col2 - col1` expressed in `unit`, as a
`DOUBLE PRECISION` column (`dt_<col1>_<col2>_diff_<unit>`):

```python
ctx["gap_days"] = ctx.dt.diff("date", "event_time")       # days
ctx["gap_hours"] = ctx.dt.diff("date", "event_time", unit="hour")
```

```python
await ctx.aset(
    "gap_minutes",
    await ctx.dt.adiff("date", "event_time", unit="minute"),
)
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `col1` | `str` | Start datetime column. |
| `col2` | `str` | End datetime column. |
| `unit` | `str` | `millisecond`, `second`, `minute`, `hour`, `day`, `week`, `month`, `quarter`, `year`. Defaults to `"day"`. |

DuckDB/PostgreSQL divide `EXTRACT(EPOCH ...)` by a per-unit divisor;
ClickHouse uses native `dateDiff`. Calendar months/quarters/years use
30/91.25/365-day conventions (documented approximation, not calendar-exact).

This is the two-*column* counterpart to `stats.datetime_diff`, which
measures *consecutive-row* deltas within one column.

## Parsing

### `to_datetime`

Canonical column-to-datetime conversion (`dt_<column>_todatetime`):

```python
date_ctx["date_parsed"] = date_ctx.dt.to_datetime("date_str")           # ISO strings
date_ctx["date_parsed_format"] = date_ctx.dt.to_datetime("date_str", format="%Y-%m-%d")  # explicit format
date_ctx["date_parsed_coerced"] = date_ctx.dt.to_datetime("date_str", errors="coerce")  # bad values → NULL
date_ctx["epoch_parsed"] = date_ctx.dt.to_datetime("epoch", unit="s")  # Unix timestamps
ctx["event_time_utc"] = ctx.dt.to_datetime("event_time", tz="UTC")   # attach timezone
```

```python
await date_ctx.aset("date_parsed_coerced", await date_ctx.dt.ato_datetime("date_str", errors="coerce"))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Column to convert (text, date, or numeric epoch). |
| `format` | `str` or `None` | Explicit `strftime` pattern; delegates to `strptime`. |
| `errors` | `str` | `"raise"` (default) or `"coerce"` (unparseable → `NULL`). |
| `unit` | `str` or `None` | Epoch unit: `"s"`, `"ms"`, or `"us"`. |
| `tz` | `str` or `None` | Timezone to attach after conversion. |

`coerce` uses `TRY_CAST` (DuckDB), `toDateTimeOrNull`/`parseDateTimeBestEffortOrNull`
(ClickHouse), and an ISO-pattern guard on PostgreSQL (which has no `TRY_CAST`;
non-ISO strings are out of scope there). Prefer `format=` when the layout is
known.

## Filtering

Row filters materialize a clone table with matching rows (no new column).
`between` is inclusive; `before`/`after` are exclusive:

```python
january = ctx.dt.between("event_time", "2026-01-01", "2026-01-31")
early = ctx.dt.before("event_time", "2026-01-01")
late = ctx.dt.after("event_time", "2026-06-01")
y2026 = ctx.dt.select_year("event_time", 2026)
q1 = ctx.dt.select_month("event_time", [1, 2, 3])
```

```python
january = await ctx.dt.abetween("event_time", "2026-01-01", "2026-01-31")
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Datetime column (text columns are cast). |
| `start` / `end` / `value` | `str` | Datetime bounds; validated with pandas before SQL is built. |
| `values` | `int` or `list[int]` | Years, or months (`1..12`, validated). |

Bounds are parsed by pandas first, so `"2026-01-01"`, `"2026-01-01 10:30"`,
and `datetime` objects all work; unparseable bounds raise `OperationError`
without touching the database. For arbitrary predicates, use
[Selection](selection.md) (`iloc` with a raw `WHERE` string).

## Resampling

`resample` buckets a datetime column and aggregates — the time-based group-by
at the heart of time-series analytics. Moved here from inspection; the old
flat `ctx.resample(time_column=..., rule=...)` is now
`ctx.dt.resample(column=..., freq=...)`.

```python
daily = ctx.dt.resample("event_time", "D")
monthly_sales = ctx.dt.resample("event_time", "ME", agg="sum", value_columns="sales")
multi = ctx.dt.resample("event_time", "ME", agg=["sum", "mean"], value_columns="sales")
by_region = ctx.dt.resample("event_time", "ME", agg={"sales": "sum"}, group_by=["region"])
```

```python
daily = await ctx.dt.aresample("event_time", "W", agg="mean", value_columns="sales")
```

Frequency aliases (single-bucket units only; `"2h"`/`"15min"` fail loudly):

| Alias | Unit |
| --- | --- |
| `s` | second |
| `T`, `min` | minute |
| `h` | hour |
| `D` | day |
| `W` | week (ISO) |
| `M`, `ME`, `MS` | month |
| `Q`, `QE` | quarter |
| `A`, `Y`, `YE` | year |

Plus the full unit words (`day`, `month`, …).

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Datetime column to bucket. |
| `freq` | `str` | Bucket frequency (see aliases). |
| `agg` | `str`, `list[str]`, or `dict` | `"count"` (default, no value column), one function, a list over `value_columns`, or `{column: func}` / `{column: [funcs]}`. Functions: `count`, `sum`, `mean`/`avg`, `min`, `max`, `median`, `std`. |
| `value_columns` | `str`, `list[str]`, or `None` | Columns to aggregate (required unless `agg="count"`). |
| `group_by` | `str`, `list[str]`, or `None` | Extra grouping keys carried into the output. |
| `label` | `str` | `"left"` (default) or `"right"` (bucket stamped at interval end). |
| `closed` | `str` | `"left"` (default) or `"right"` (validated; bins are left-closed). |

Output columns are `<time_column>` (bucket) plus `value` (single agg) or
`value_<column>_<agg>` per aggregation, plus any `group_by` keys. The result
is cached as an actual payload.

Bucketing is `DATE_TRUNC` on all backends (ClickHouse `toISOWeek` for weeks so
all backends agree with pandas `isocalendar`).

### `asfreq`

Reindex to a regular frequency, materializing gap rows with `NULL` (or filled)
values — the companion that makes irregular series plottable/joinable:

```python
regular = ctx.dt.asfreq("event_time", "D")
filled = ctx.dt.asfreq("event_time", "D", method="ffill")
```

```python
regular = await ctx.dt.aasfreq("event_time", "h", method="bfill")
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Datetime column to reindex. |
| `freq` | `str` | Target frequency (same aliases as `resample`). |
| `method` | `str` or `None` | `None` (gaps stay `NULL`), `"ffill"`, or `"bfill"`. |

The grid is generated in-engine (`generate_series` on DuckDB/PostgreSQL,
`numbers` + `dateAdd` on ClickHouse, capped at 100,000 buckets) and LEFT
JOINed; fills use portable correlated subqueries. Like pandas, duplicate
timestamps per bucket are refused — `resample` first. The result is cached
as an actual payload.

## Calendar Arithmetic

### `add_offset`

Calendar-aware addition — months stay months (unlike `add("30 day")`):

```python
ctx["next_month"] = ctx.dt.add_offset("event_time", months=1)
ctx["combo"] = ctx.dt.add_offset("event_time", years=1, quarters=1, weeks=1, days=2)
ctx["biz"] = ctx.dt.add_offset("event_time", days=5, business_day=True)
```

```python
await ctx.aset(
    "next_month",
    await ctx.dt.aadd_offset("event_time", months=1),
)
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Datetime column. |
| `years` / `quarters` / `months` / `weeks` / `days` | `int` | Calendar units to add (negative allowed). Quarters expand to months. |
| `business_day` | `bool` | Count `days` as Mon–Fri business days (pandas `BDay` semantics). Combines only with `days`. |

`INTERVAL` chains on DuckDB/PostgreSQL, `addYears/addQuarters/addMonths/addWeeks/addDays`
nesting on ClickHouse. `business_day` uses closed-form weekday arithmetic
matching pandas (weekend starts roll forward/backward and consume one
offset); holidays are out of scope — see `is_business_day`.

## Return Values and Errors

Public datetime methods return the resulting DataFrame directly. Generated table
names and `result_metadata` remain internal to cache and AI layers. Invalid
operations raise `OperationError`:

- Unsupported `field` for `extract` → `"Unsupported datetime field: ..."`
- Unsupported `unit` for `floor/ceil/round` → `"Unsupported ceil/round/floor unit: ..."`
- Unsupported `replace` keys → `"Unsupported field: ..."`
- `from_timestamp` without `column` or `value` → `"Provide either column or value"`
- Unsupported `freq` for `resample`/`asfreq` → `"Unsupported freq: ..."`
- Unsupported `agg`/`method` for `resample`/`asfreq` → `"Unsupported agg/method: ..."`
- `asfreq` on duplicate timestamps per bucket → `"... has multiple rows per ... bucket; resample first"`
- `asfreq` grids over 100,000 buckets are refused
- Unparseable `between`/`before`/`after` bounds, non-int `select_year`/`select_month` values, months outside `1..12`, non-bool `business_day`, or `business_day` combined with calendar units → `OperationError` before SQL runs
- `add_offset` with all units zero → `"at least one offset unit must be non-zero"`
- Unsupported backend → `NotImplementedError` wrapped as `is_error True`

## Generated Columns

Feature datetime operations write their generated column into the active
source table:

1. Adds the result column if missing (e.g. `dt_event_time_year`, `dt_ts_floor_day`).
2. Populates it with backend-specific SQL (`EXTRACT`/`DATE_TRUNC`/ClickHouse `to*`).
3. Returns the narrow involved/generated DataFrame.
4. Records a cache `ref` to the source (`ref_schema`, `ref_table`,
   `involved_cols`, `generated_cols`); no cache copy is created.

Row filters (`between`, `before`, `after`, `select_year`, `select_month`) and
the standalone `resample`/`asfreq` aggregations are separate results and do
not use a source-column ref.

## Backend Behavior

Datetime supports DuckDB, PostgreSQL, and ClickHouse adapters:

- Identifiers are sanitized via `SQLIdentifierSanitizer` and quoted (`"` vs `` ` ``).
- `EXTRACT(YEAR/MONTH/...)` on DuckDB/Postgres vs `toYear/toMonth/toDayOfMonth/toHour/...` on ClickHouse (with `CAST(col AS DateTime)` for text columns).
- `floor`/`ceil`/`round` use `DATE_TRUNC` + `INTERVAL` vs `toStartOf*` + `IF` on ClickHouse.
- Timezone uses `AT TIME ZONE` vs `toTimezone`.
- String formatting uses `TO_CHAR`/`strftime` vs `formatDateTime`.
- ClickHouse uses `ALTER TABLE ... UPDATE ... WHERE 1` instead of `UPDATE`.
- ClickHouse mutations carry `SETTINGS mutations_sync = 1` so a subsequent
  read never observes the pre-update default (async mutations otherwise lag).
- Weeks use ISO numbering everywhere (`toISOWeek` on ClickHouse) and
  day-of-week follows `EXTRACT(DOW)` (`0=Sunday..6=Saturday`; ClickHouse wraps
  `toDayOfWeek % 7`) so all backends agree with pandas.
- `resample` buckets with `DATE_TRUNC` on all backends; `asfreq` grids come
  from `generate_series` (`UNNEST`ed for DuckDB) vs `numbers` + `dateAdd`.
- `diff` divides `EXTRACT(EPOCH ...)` on DuckDB/PostgreSQL vs native `dateDiff`
  on ClickHouse; month/quarter/year use 30/91.25/365-day conventions.
- Datetime targets on ClickHouse materialize wall time (`toTimezone` results
  are instants that would re-render in the server timezone).

## Errors

Datetime methods raise `OperationError` for validation or backend failures.
Invalid inputs produce `is_error True` with `involved_cols`/`generated_cols`
populated where applicable.

## API Reference

::: memframe.wrappers.analytix.datetime.DateTimeWrapper
    options:
      show_root_heading: true
      show_root_full_path: true
      members:
        - aextract
        - extract
        - ayear
        - year
        - amonth
        - month
        - aday
        - day
        - ahour
        - hour
        - aminute
        - minute
        - asecond
        - second
        - adayofweek
        - dayofweek
        - adayofyear
        - dayofyear
        - aweek
        - week
        - aquarter
        - quarter
        - afloor
        - floor
        - aceil
        - ceil
        - around
        - round
        - atz_localize
        - tz_localize
        - atz_convert
        - tz_convert
        - ais_month_start
        - is_month_start
        - ais_month_end
        - is_month_end
        - ais_year_start
        - is_year_start
        - ais_year_end
        - is_year_end
        - ais_quarter_start
        - is_quarter_start
        - ais_quarter_end
        - is_quarter_end
        - adays_in_month
        - days_in_month
        - ais_weekend
        - is_weekend
        - ais_weekday
        - is_weekday
        - ais_business_day
        - is_business_day
        - aweek_of_month
        - week_of_month
        - atimestamp
        - timestamp
        - afrom_timestamp
        - from_timestamp
        - astrftime
        - strftime
        - astrptime
        - strptime
        - aadd
        - add
        - asub
        - sub
        - areplace
        - replace
        - anormalize
        - normalize
        - aday_name
        - day_name
        - amonth_name
        - month_name
        - adiff
        - diff
        - ato_datetime
        - to_datetime
        - abetween
        - between
        - abefore
        - before
        - aafter
        - after
        - aselect_year
        - select_year
        - aselect_month
        - select_month
        - aresample
        - resample
        - aasfreq
        - asfreq
        - aadd_offset
        - add_offset
