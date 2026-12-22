# Chaining

`ctx.chain()` records a **lazy, source-safe graph** of dataset operations.
Nothing executes until you finish the chain with:

- `.run()` — synchronous execution (returns the public result)
- `.arun()` — asynchronous execution (`await ...`)
- `.collect()` / `.acollect()` — materialize the final relation as a new
  persistent registered dataset and return its `ContextManager`
- `.run_many(...)` / `.arun_many(...)` — execute several branches together
  while sharing intermediate snapshots

Every example on this page is executable against a small in-memory DuckDB
dataset. Blocks build on each other, so run them top to bottom.

## Setup

```python
import asyncio
import datetime

from memframe import MemFrame
from memframe.chaining import Chain
from memframe.db_manager.context import ContextManager
from memframe.exceptions import OperationError

mf = MemFrame(
    connection_type="local",
    connection_params={"db_path": ":memory:"},
    renderer="pandas",
)
mf.connect()

# Sample data: memFrame-native dict inputs.
raw_data = {
    "id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "grp": ["a", "b", "a", "b", "a", "b", "a", "b", "a", "b"],
    "region": [
        "North", "South", "North", "West", "South",
        "North", "West", "South", "North", "South",
    ],
    "x": [10.0, None, 30.0, 40.0, 50.0, -5.0, 70.0, 80.0, None, 25.0],
    "y": [1.5, 2.5, None, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5],
    "z": [2.0, 3.0, 4.0, None, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
    "amount": [100.0, 200.0, 300.0, None, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0],
    "category": [
        "cat_a", "cat_b", "cat_a", "cat_c", "cat_b",
        "cat_a", None, "cat_c", "cat_b", "cat_a",
    ],
    "segment": ["A", "B", "A", "B", "C", "A", "C", "B", "A", "C"],
    "active": [True, False, True, True, False, True, False, True, True, False],
    "ratio": [-0.8, -0.2, 0.0, 0.3, 0.5, 0.8, 0.9, 0.1, -0.5, 0.6],
    "code": ["10", "20", "30", "40", "50", "60", "70", "80", "90", "100"],
    "date_text": [
        "2024-01-01", None, "2024-03-01", "2024-04-01", "2024-05-01",
        "2024-06-01", "2024-07-01", "2024-08-01", "2024-09-01", "2024-10-01",
    ],
    "tags": [
        "[a, b]", "[b]", "[a, c]", "[c]", "[a, b, c]",
        "[b]", "[a]", "[c, a]", "[b, c]", "[a]",
    ],
    "created_at": [
        datetime.datetime(2024, 1, 1) + datetime.timedelta(days=15 * i)
        for i in range(10)
    ],
}

ctx = mf.DataFrame(
    raw_data,
    filename="chain_sales",
    dtypes={"code": "VARCHAR", "date_text": "VARCHAR", "tags": "VARCHAR"},
)
right = mf.DataFrame(
    {
        "grp": ["a", "b"],
        "quota": [750.0, 250.0],
        "tier": ["gold", "silver"],
    },
    filename="chain_targets",
)

source_columns = list(ctx.head(1).columns)
source_columns[:3] == ["id", "grp", "region"]
"filled" not in source_columns
```

## Lazy execution and results

A chain call only records a node. Each call returns a new `Chain` handle; the
original handle can still be reused for other branches.

```python
lazy = ctx.chain().filter("x >= 10").head(2).mean("x")
isinstance(lazy, Chain)
"filter.head.mean" in repr(lazy)

result = lazy.run()
isinstance(result, float)
# rows with x >= 10 in upload order are 10 and 30; their mean is 20
result == 20.0
```

The asynchronous form is `.arun()`:

```python
async def run_async_chain():
    return await ctx.chain().filter("x >= 10").head(2).mean("x").arun()

asyncio.run(run_async_chain()) == 20.0
```

Chains never modify the source dataset; the next check checks that after
all the examples below the original object is unchanged.

```python
source_before = list(ctx.head(20).columns)
"filled" not in source_before
"double" not in source_before
```

## How execution works

1. **Graph recording** — `ctx.chain()` returns a `Chain`. Calling `.filter(...)`,
   `.fillna(...)`, `.groupby(...)`, `.dt.year(...)`, etc. appends a node to an
   immutable `ChainGraph`. Nothing is sent to the database yet.
2. **Source isolation** —
   - For chains consisting entirely of **read-only operations** (filter,
     select, head, sort, stats, plots, ...), execution runs through a temporary
     cache alias and avoids copying the source table.
   - For chains containing **mutating or unknown operations** (derived columns,
     cleaning, arithmetic, datetime, group-by feature maps, transforms, ...),
     execution first snapshots the source server-side into a temporary working
     dataset. Intermediate derived columns live only in that copy.
3. **Materialization** — Operations that return multi-column relations are
   turned into real working tables when their output is needed by a later node
   (for example `filter`, `head`, `tail`, `sample`, `get`, `select_dtypes`, and
   `asof`).
4. **Snapshots** — Materialized intermediate nodes are snapshotted into
   `memframe_cache` (`mfsnap_*`) and recorded in
   `memframe_csv_registry.memframe_chain_snapshots`. Repeating the same chain
   or a shared branch prefix reuses valid snapshots while the source
   fingerprint and cache epoch are unchanged.
5. **Cleanup** — Temporary datasets, tables, cache entries, and alias state are
   removed in a `finally` block, including on error. The source dataset's own
   cache rows and epoch are untouched.

The cleanup and snapshot behavior can be inspected directly:

```python
ctx.chain().filter("x >= 10").head(2).run()["id"].tolist() == [1, 3]
snapshot_table = f"{mf._backend.registry_schema}.memframe_chain_snapshots"
asyncio.run(mf._backend.fetchval(f"SELECT COUNT(*) FROM {snapshot_table}")) >= 0
```

## Filtering rows

### String expressions

```python
north = ctx.chain().filter("region == 'North'").head(5).run()
set(north["region"]) == {"North"}

# Escape a single quote inside a string literal.
quoted = ctx.chain().filter("region == 'North'").filter("x >= 30").head(5).run()
len(quoted) == 1
quoted["id"].tolist() == [3]
```

### Selected columns

```python
lean = ctx.chain().filter("x >= 30", columns=["id", "x", "region"]).head(3).run()
list(lean.columns) == ["id", "x", "region"]
lean["id"].tolist() == [3, 4, 5]
```

### Compound expressions

```python
compound = (
    ctx.chain()
    .filter("(region == 'North' || region == 'West') && x >= 0")
    .head(5)
    .run()
)
print(compound)
```

### Flag column (source-safe)

`create_flag=True` mutates the table by adding a boolean flag, so the chain
executor snapshots the source before running it. The original `ctx` remains
unchanged.

```python
flagged = ctx.chain().filter("x >= 30", create_flag=True).head(3).run()
flag_col = next(c for c in flagged.columns if c.startswith("filter_flag_"))
flagged[flag_col].tolist() == [True, True, True]
flag_col not in ctx.head(20).columns
```

## Row/column selection

### `head`, `tail`, `sample`

```python
ctx.chain().head(3).run()["id"].tolist() == [1, 2, 3]
ctx.chain().head(3, columns=["id", "grp"]).run().columns.tolist() == ["id", "grp"]
ctx.chain().tail(2).run()["id"].tolist() == [9, 10]
len(ctx.chain().sample(n=4, random_state=1).run()) == 4
set(ctx.chain().sample(n=4, columns=["id"]).run().columns) == {"id"}
```

`tail` preserves the original row order of the last rows, while `head` keeps
the first rows in upload order.

### Positional and label access (`iloc`, `at`, `iat`, `get`)

```python
rows = ctx.chain().iloc(row_indexer="0:3", columns=["id", "x"]).head(2).run()
list(rows.columns) == ["id", "x"]
len(rows) == 2

cell = ctx.chain().iloc(row_indexer=0, col_indexer=1).run()
cell == "a"

at_value = ctx.chain().at(row_label=1, column_label="grp", index_column="id").run()
at_value == "a"

iat_value = ctx.chain().iat(row_position=2, column_label="x", order_by="id").run()
iat_value == 30.0
```

`get` returns the requested columns and fills missing columns with a default.

```python
cols = ctx.chain().get(["id", "missing"]).head(2).run()
list(cols.columns) == ["id", "missing"]
cols["missing"].isna().all()

defaulted = ctx.chain().get(["id", "missing"], default="n/a").head(2).run()
defaulted["missing"].tolist() == ["n/a", "n/a"]
```

### `select_dtypes`

```python
numeric = ctx.chain().select_dtypes(include=["numeric"]).head(2).run()
"id" in numeric.columns and "x" in numeric.columns
"region" not in numeric.columns

non_numeric = ctx.chain().select_dtypes(exclude=["numeric", "datetime"]).head(2).run()
"region" in non_numeric.columns
```

### `asof`

`asof` picks the last row at or before each reference timestamp, requiring the
`subset` columns to be non-null.

```python
one = ctx.chain().asof(where="2024-01-20", on="created_at", subset=["amount"]).head(2).run()
len(one) == 1

many = (
    ctx.chain()
    .asof(where=["2024-01-20", "2024-02-10"], on="created_at", subset=["amount"])
    .head(2)
    .run()
)
len(many) == 2
many["created_at"].iloc[0] == datetime.datetime(2024, 1, 16)
```

## Sorting

```python
largest = ctx.chain().sort_values("amount", ascending=False).head(3).run()
largest["amount"].tolist() == [1000.0, 900.0, 800.0]

multi = (
    ctx.chain()
    .sort_values(["grp", "x"], ascending=[True, False], na_position="last")
    .head(4)
    .run()
)
multi["grp"].tolist()[:2] == ["a", "a"]

# In the middle of a chain sort is materialized as a sorted working dataset.
top_two_by_grp = (
    ctx.chain()
    .sort_values("x", ascending=False, na_position="last")
    .head(4)
    .select_dtypes(include=["numeric"])
    .head(2)
    .run()
)
len(top_two_by_grp) == 2
```

## Missing values, drops, masks, and duplicates

### `dropna`

```python
clean_rows = ctx.chain().dropna().head(5).run()
len(clean_rows) < 10

strict_clean = ctx.chain().dropna(how="any").head(5).run()
strict_clean["x"].notna().all()
strict_clean["y"].notna().all()

clean_cols = ctx.chain().dropna(axis=1).head(2).run()
"x" not in clean_cols.columns  # x contains nulls
"amount" not in clean_cols.columns
```

### `drop` rows and columns

```python
no_segment = ctx.chain().drop(axis=1, columns=["segment", "code"]).head(2).run()
"segment" not in no_segment.columns and "code" not in no_segment.columns

no_positions = ctx.chain().drop(axis=0, index=[0, 1]).head(2).run()
no_positions["id"].tolist() == [3, 4]
```

### `isna`, `notna`, `duplicated`, `drop_duplicates`

```python
mask = ctx.chain().isna().head(2).run()
mask.shape == (2, len(source_columns))

not_mask = ctx.chain().notna().head(2).run()
not_mask["x"].iloc[0] == True

dup_flag = ctx.chain().duplicated(subset=["grp"]).head(4).run()
"duplicated" in dup_flag.columns

unique_grp = ctx.chain().drop_duplicates(subset=["grp"]).head(5).run()
len(unique_grp) == 2
set(unique_grp["grp"]) == {"a", "b"}
```

## Calling operations directly

Chain operations are called by their normal public API names. They add their
generated columns directly to the isolated working table, and those generated
column names can be used by later steps. Row and table operations such as
`filter`, `dropna`, and `sort_values` work the same way.

## Arithmetic

Call arithmetic methods directly on the chain; each adds a generated column to
the isolated working table. The examples below run each operation in its own
working chain.

```python
ctx.chain().add("x", "y").head(1).run()
ctx.chain().subtract("x", 2).head(1).run()
ctx.chain().sub("x", 2).head(1).run()
ctx.chain().mul("x", 2).head(1).run()
ctx.chain().div("x", 2).head(1).run()
ctx.chain().mod("x", 3).head(1).run()
ctx.chain().pow("x", 2).head(1).run()

ctx.chain().abs("ratio").head(1).run()
ctx.chain().negate("x").head(1).run()
ctx.chain().round("y", 0).head(1).run()
ctx.chain().ceil("y").head(1).run()
ctx.chain().floor("y").head(1).run()
ctx.chain().truncate("y", 0).head(1).run()

ctx.chain().exp("y").head(1).run()
ctx.chain().log("x").head(1).run()
ctx.chain().log10("x").head(1).run()
ctx.chain().sqrt("x").head(1).run()

ctx.chain().sin("ratio").head(1).run()
ctx.chain().cos("ratio").head(1).run()
ctx.chain().tan("ratio").head(1).run()
ctx.chain().asin("ratio").head(1).run()
ctx.chain().acos("ratio").head(1).run()
ctx.chain().atan("ratio").head(1).run()
ctx.chain().atan2("y", "x").head(1).run()

ctx.chain().weighted_sum("x", "y", 2, 3).head(1).run()
ctx.chain().percentage_change("y", "x").head(1).run()
ctx.chain().normalize_range("x").head(1).run()
```

## Cleaning operations

Call cleaning methods directly; each returns the working result with its
generated column. Row operations such as `dropna` are demonstrated separately
below.

```python
ctx.chain().fillna("x", method="mean").head(2).run()
ctx.chain().interpolate("x", method="linear").head(2).run()
ctx.chain().replace("category", "cat_a", "CATEGORY_A").head(2).run()
ctx.chain().clip("x", 0, 60).head(2).run()
ctx.chain().drop_outliers("x", z_thresh=3.0).head(2).run()
ctx.chain().map_values(
    "segment", {"A": "Alpha", "B": "Beta", "C": "Gamma"}
).head(2).run()
ctx.chain().filter_valid("category", ["cat_a", "cat_b"]).head(2).run()
ctx.chain().compress_rare("segment", 10, "other").head(2).run()
ctx.chain().fix_dates("date_text").head(2).run()
ctx.chain().clip_dates(
    "created_at", min_dt="2024-02-01", max_dt="2024-09-01"
).head(2).run()
```

`to_numeric` converts a column in place; the chain still isolates the
conversion from the source dataset.

```python
converted = ctx.chain().to_numeric("code").head(2).run()
print(converted)
```

## Cumulative operations

```python
ctx.chain().cumsum("amount").head(2).run()
ctx.chain().cumprod("amount").head(2).run()
ctx.chain().cummax("amount").head(2).run()
ctx.chain().cummin("amount").head(2).run()
ctx.chain().cummean("amount").head(2).run()
ctx.chain().cumcount("amount").head(2).run()
ctx.chain().cumstd("amount").head(2).run()
ctx.chain().cumvar("amount").head(2).run()
```

Generated cumulative columns can be used by later nodes in the same chain:

```python
running = (
    ctx.chain()
    .cumsum("amount")
    .filter("id <= 4")
    .head(2)
    .run()
)
print(running)
```

## Comparison

`compare` supports either a relational expression string or explicit operands.

```python
expr_cmp = ctx.chain().compare("x >= y").head(2).run()
"cmp_x_ge_y" in expr_cmp.columns
expr_cmp["cmp_x_ge_y"].iloc[0] == True

operand_cmp = ctx.chain().compare("x", "y", ">").head(2).run()
"cmp_x_gt_y" in operand_cmp.columns

ctx.chain().compare("x", "y", ">=").head(2).run()
```

## Datetime namespace (`dt`)

Date/time operations live under `.dt` (not top-level, to avoid collisions with
arithmetic `floor/ceil/round/add/sub`). Each call adds a generated
`dt_<column>_<operation>` column to the isolated working copy.

```python
dt_year = ctx.chain().dt.year("created_at").head(2).run()
"dt_created_at_year" in dt_year.columns
dt_year["dt_created_at_year"].iloc[0] == 2024
"dt_created_at_year" not in ctx.head(20).columns

for method in ("month", "day", "hour", "minute", "second", "dayofweek", "dayofyear", "week", "quarter", "day_name", "month_name"):
    chained = getattr(ctx.chain().dt, method)("created_at")
    len(chained.head(2).run()) == 2

extracted = ctx.chain().dt.extract("created_at", "year").head(2).run()
"dt_created_at_year" in extracted.columns
```

Calendar bucketing and timezone operations:

```python
floored = ctx.chain().dt.floor("created_at", "month").head(2).run()
"dt_created_at_floor_month" in floored.columns

ceiled = ctx.chain().dt.ceil("created_at", "month").head(2).run()
"dt_created_at_ceil_month" in ceiled.columns

rounded = ctx.chain().dt.round("created_at", "month").head(2).run()
"dt_created_at_round_month" in rounded.columns

utc = ctx.chain().dt.tz_localize("created_at", "UTC").head(2).run()
"dt_created_at_tz_UTC" in utc.columns

back = (
    ctx.chain()
    .dt.tz_localize("created_at", "UTC")
    .dt.tz_convert("created_at", "America/New_York")
    .head(2)
    .run()
)
any("tzconvert" in c for c in back.columns)

parsed = ctx.chain().dt.strptime("date_text", "%Y-%m-%d").head(2).run()
"dt_date_text_strptime" in parsed.columns
```

Datetime checks, arithmetic, names, offsets, and resampling:

```python
checks = [
    ctx.chain().dt.is_month_start("created_at").head(2).run(),
    ctx.chain().dt.is_month_end("created_at").head(2).run(),
    ctx.chain().dt.is_year_start("created_at").head(2).run(),
    ctx.chain().dt.is_year_end("created_at").head(2).run(),
    ctx.chain().dt.is_quarter_start("created_at").head(2).run(),
    ctx.chain().dt.is_quarter_end("created_at").head(2).run(),
    ctx.chain().dt.days_in_month("created_at").head(2).run(),
    ctx.chain().dt.is_weekend("created_at").head(2).run(),
    ctx.chain().dt.is_weekday("created_at").head(2).run(),
    ctx.chain().dt.is_business_day("created_at").head(2).run(),
    ctx.chain().dt.week_of_month("created_at").head(2).run(),
    ctx.chain().dt.timestamp("created_at").head(2).run(),
    ctx.chain().dt.strftime("created_at", "%Y-%m-%d").head(2).run(),
    ctx.chain().dt.add("created_at", "1 day").head(2).run(),
    ctx.chain().dt.sub("created_at", "1 hour").head(2).run(),
    ctx.chain().dt.replace("created_at", year=2025).head(2).run(),
    ctx.chain().dt.normalize("created_at").head(2).run(),
    ctx.chain().dt.diff("created_at", "created_at", unit="day").head(2).run(),
    ctx.chain().dt.to_datetime("date_text", errors="coerce").head(2).run(),
    ctx.chain().dt.add_offset("created_at", months=1).head(2).run(),
]
all(len(frame) == 2 for frame in checks)

between = ctx.chain().dt.between("created_at", "2024-01-01", "2024-03-01").head(5).run()
len(between) >= 1

before = ctx.chain().dt.before("created_at", "2024-02-01").head(5).run()
len(before) >= 1

after = ctx.chain().dt.after("created_at", "2024-04-01").head(5).run()
len(after) >= 1

selected_year = ctx.chain().dt.select_year("created_at", [2024]).head(3).run()
len(selected_year) == 3

selected_month = ctx.chain().dt.select_month("created_at", [1, 2]).head(3).run()
len(selected_month) >= 1

from_epoch = ctx.chain().dt.from_timestamp(value=1704067200, tz="UTC").head(1).run()
len(from_epoch) == 1

monthly = (
    ctx.chain()
    .dt.resample("created_at", "ME", agg="sum", value_columns="amount")
    .run()
)
len(monthly) >= 1

regular = ctx.chain().dt.asfreq("created_at", "D").run()
len(regular) >= 1
```

## Window operations

Top-level windows operate on one numeric column and generate
`<column>_rolling_<func>_w<window>`, `<column>_expanding_<func>`, and EWM
columns. They are derived-column operations, so the source stays untouched.

```python
rolling = (
    ctx.chain()
    .rolling(column="amount", window=3, func="mean", order_by="id")
    .head(3)
    .run()
)
"amount_rolling_mean_w3" in rolling.columns
"amount_rolling_mean_w3" not in ctx.head(20).columns

expanding = (
    ctx.chain()
    .expanding(column="amount", func="mean", order_by="id", min_periods=1)
    .head(3)
    .run()
)
"amount_expanding_mean" in expanding.columns

ewm = ctx.chain().ewm(column="amount", span=3, func="mean", order_by="id").head(3).run()
"amount_ewm_mean" in ewm.columns
```

## Group-by chains

`.groupby(*columns)` produces a lazy builder supporting statistics,
aggregations, cumulative operations, group-wise fillna, and nested
`rolling` / `expanding` / `ewm` builders.

### Statistics and `map_feature`

```python
group_sum = ctx.chain().groupby("grp").sum("amount").sort_values("grp").head(2).run()
group_sum["grp"].tolist() == ["a", "b"]
"amount_sum" in group_sum.columns

group_agg = (
    ctx.chain()
    .groupby("grp", "region")
    .agg({"amount": ["sum", "mean"], "x": ["count"]})
    .head(3)
    .run()
)
len(group_agg) == 3

mapped = (
    ctx.chain()
    .groupby("grp")
    .mean("x", map_feature=True)
    .head(3)
    .run()
)
"x_mean" in mapped.columns
"x_mean" not in ctx.head(20).columns

# Generated output remains chainable into filters and terminals.
mapped_filtered = (
    ctx.chain()
    .groupby("grp")
    .mean("x", map_feature=True)
    .filter("x_mean >= 0")
    .head(5)
    .run()
)
len(mapped_filtered) >= 1
```

Builder stats cover the same family as whole-dataset stats:

```python
for method, column in (
    ("sum", "amount"),
    ("mean", "x"),
    ("min", "x"),
    ("max", "x"),
    ("count", "x"),
    ("median", "x"),
    ("mode", "segment"),
    ("std", "x"),
    ("var", "x"),
    ("sem", "x"),
    ("nunique", "category"),
    ("range", "x"),
    ("product", "amount"),
):
    result = getattr(ctx.chain().groupby("grp"), method)(column).head(2).run()
    len(result) >= 1

rates = ctx.chain().groupby("grp").event_rate("created_at", unit="day").head(2).run()
len(rates) >= 1
```

### Group-by cumulative operations

```python
for op in (
    "cumsum", "cumprod", "cummax", "cummin",
    "cummean", "cumcount", "cumstd", "cumvar",
):
    result = (
        getattr(ctx.chain().groupby("grp"), op)("amount", order_col="created_at")
        .head(2)
        .run()
    )
    len(result) >= 1

cumulative = (
    ctx.chain()
    .groupby("grp")
    .cumsum("amount", order_col="created_at")
    .head(3)
    .run()
)
any(c.startswith("cum_amount_sum") for c in cumulative.columns)
```

### Group-by fillna

```python
gb_filled = (
    ctx.chain()
    .groupby("grp")
    .fillna("x", method="mean")
    .head(2)
    .run()
)
"cleaned_x_mean_filled" in gb_filled.columns
```

### Group-by rolling, expanding, and EWM builders

```python
rolling_builders = {
    "mean": (),
    "sum": (),
    "min": (),
    "max": (),
    "count": (),
    "std": (),
    "var": (),
    "median": (),
    "quantile": (),
    "rank": (),
    "skew": (),
    "kurt": (),
    "nunique": (),
    "first": (),
    "last": (),
}
for method in rolling_builders:
    chain = ctx.chain().groupby("grp").rolling(5, order_by="id")
    if method == "quantile":
        chain = chain.quantile("amount", q=0.5)
    else:
        chain = getattr(chain, method)("amount")
    len(chain.head(2).run()) >= 1

# Builder `.agg(column, funcs)` computes multiple rolling functions at once.
multi_roll = (
    ctx.chain()
    .groupby("grp")
    .rolling(3, order_by="id")
    .agg("amount", ["mean", "sum"])
    .head(2)
    .run()
)
len(multi_roll) == 2

expanding_builders = (
    "mean", "sum", "min", "max", "count", "std", "var",
    "median", "rank", "skew", "kurt", "nunique", "first", "last",
)
for method in expanding_builders:
    chain = getattr(
        ctx.chain().groupby("grp").expanding(min_periods=1, order_by="id"),
        method,
    )("amount")
    len(chain.head(2).run()) >= 1

multi_expand = (
    ctx.chain()
    .groupby("grp")
    .expanding(min_periods=1, order_by="id")
    .agg("amount", ["mean", "sum"])
    .head(2)
    .run()
)
len(multi_expand) == 2

for method in ("mean", "sum", "std", "var"):
    chain = getattr(
        ctx.chain().groupby("grp").ewm(order_by="id", span=2),
        method,
    )("amount")
    len(chain.head(2).run()) >= 1
```

## Transform / feature engineering

Call transform methods directly; multi-column outputs work naturally as chain
steps too.

```python
ctx.chain().scale("x").head(1).run()
ctx.chain().minmax("x").head(1).run()
ctx.chain().robust_scale("x").head(1).run()
ctx.chain().maxabs_scale("x").head(1).run()
ctx.chain().normalize("x").head(1).run()
ctx.chain().log_transform("x").head(1).run()
ctx.chain().quantile_transform("x").head(1).run()
ctx.chain().power_transform("x").head(1).run()

ctx.chain().bin("x", 3).head(1).run()
ctx.chain().cut("x", 3).head(1).run()
ctx.chain().qcut("x", 3).head(1).run()

ctx.chain().label_encode("segment").head(1).run()
ctx.chain().frequency_encode("segment").head(1).run()
ctx.chain().ordinal_encode("segment").head(1).run()
ctx.chain().target_encode("segment", "amount").head(1).run()
ctx.chain().map("x * 2", columns=["x"]).head(1).run()

binarized = ctx.chain().binarize("ratio", condition="> 0").head(2).run()
print(binarized)

for chain in (
    ctx.chain().poly("x", degree=2),
    ctx.chain().interact("x", "y"),
    ctx.chain().onehot("segment", max_categories=3),
    ctx.chain().get_dummies("segment", max_categories=3),
    ctx.chain().cyclical_encode("created_at", features=["month", "dow"]),
):
    print(chain.head(2).run())
```

## Multi-table chains: `merge`, `join`, `concat`

`Chain` handles can be passed as the right side of `merge`/`join` or inside
`concat`; they are resolved to temporary contexts and cleaned up afterward.

```python
merged = (
    ctx.chain()
    .head(3)
    .merge(right.chain().head(2), on="grp")
    .head(5)
    .run()
)
len(merged) == 3
"quota" in merged.columns and "tier" in merged.columns

joined = (
    ctx.chain()
    .head(2)
    .join(right.chain().head(2), on="grp", how="left")
    .head(5)
    .run()
)
len(joined) == 2

combined = (
    ctx.chain()
    .select_dtypes(include=["numeric"])
    .head(2)
    .concat([right.chain().select_dtypes(include=["numeric"]).head(1)], axis=0)
    .head(5)
    .run()
)
len(combined) >= 2
```

## Reshape chains

Reshape operations produce new tables (and are cleaned up after terminal runs
or `collect()`).

```python
long = ctx.chain().melt(id_vars=["id"], value_vars=["x", "y"]).head(4).run()
{"id", "variable", "value"}.issubset(long.columns)

exploded = ctx.chain().explode("tags").head(4).run()
len(exploded) >= 4

pivoted = (
    ctx.chain()
    .pivot_table(index="grp", columns="category", values="amount", aggfunc="mean")
    .head(3)
    .run()
)
len(pivoted) >= 1

crosstabbed = ctx.chain().crosstab(index="grp", columns="category").head(3).run()
len(crosstabbed) >= 1

transposed = ctx.chain().transpose().head(5).run()
len(transposed) >= 1

ranked = ctx.chain().rank(columns=["x"]).head(3).run()
any(c.endswith("_rank") for c in ranked.columns)

group_ranked = ctx.chain().groupby_rank(groupby="grp", columns=["x"]).head(3).run()
len(group_ranked) == 3
```

## Statistics, inspection reports, and plots

### Aggregates and report terminals

Terminal stats return scalars, dicts, or report tables directly from `.run()`.
`datetime_diff` is a derived-column operation: it returns a two-column result
but adds its generated column in the chain's isolated workspace.

```python
# Single-column and whole-table stats
stat_calls = [
    ctx.chain().count("amount"),
    ctx.chain().count(),
    ctx.chain().min("amount"),
    ctx.chain().max("amount"),
    ctx.chain().mode("category"),
    ctx.chain().unique("region"),
    ctx.chain().nunique("grp"),
    ctx.chain().value_counts("category", top_n=3),
    ctx.chain().mean("amount"),
    ctx.chain().median("amount"),
    ctx.chain().sum("amount"),
    ctx.chain().std("amount"),
    ctx.chain().var("amount"),
    ctx.chain().sem("amount"),
    ctx.chain().mad("amount"),
    ctx.chain().iqr("amount"),
    ctx.chain().range("amount"),
    ctx.chain().skew("amount"),
    ctx.chain().kurtosis("amount"),
    ctx.chain().entropy("amount"),
    ctx.chain().quantile("amount", q=[0.25, 0.5, 0.75]),
    ctx.chain().autocorr("amount", lag=1),
    ctx.chain().coefficient_of_variation("amount"),
    ctx.chain().outliers_iqr("amount"),
    ctx.chain().outliers_zscore("amount", threshold=3.0),
    ctx.chain().proportions("segment"),
]
for call in stat_calls:
    value = call.run()
    value is not None

ctx.chain().mean("amount").run() > 0
corr_result = ctx.chain().corr().run()
cov_result = ctx.chain().cov().run()
hasattr(corr_result, "columns") and hasattr(corr_result, "shape")
hasattr(cov_result, "columns") and hasattr(cov_result, "shape")

dt_stats = [
    ctx.chain().datetime_diff("created_at").run(),
    ctx.chain().time_delta_stats("created_at").run(),
    ctx.chain().event_rate("created_at", unit="day").run(),
    ctx.chain().time_unit_counts("created_at", unit="month").run(),
    ctx.chain().weekday_weekend_counts("created_at").run(),
    ctx.chain().holiday_counts("created_at").run(),
]
all(value is not None for value in dt_stats)
```

### Inspection metadata and reports

```python
reports = [
    ctx.chain().info().run(),
    ctx.chain().describe().run(),
    ctx.chain().describe(columns=["x", "amount"]).run(),
    ctx.chain().null_analysis().run(),
    ctx.chain().data_quality_missing_values(["x", "amount"]).run(),
    ctx.chain().data_quality_completeness_score(["x", "amount"]).run(),
    ctx.chain().comprehensive_numeric_summary(["x", "amount"]).run(),
    ctx.chain().statistical_profile_report(["x", "amount"]).run(),
]
all(value is not None for value in reports)

# Property-style metadata terminals
"x" in ctx.chain().columns().run()
isinstance(ctx.chain().dtypes().run(), dict)
shape_value = ctx.chain().shape().run()
shape_tuple = shape_value["shape"] if isinstance(shape_value, dict) and "shape" in shape_value else shape_value
shape_tuple[0] == 10
ctx.chain().values().run() is not None

# Mutating metadata operations also stay isolated in the chain workspace.
renamed = ctx.chain().rename({"region": "area"}).head(2).run()
"area" in renamed.columns and "region" not in renamed.columns
"area" not in ctx.head(20).columns

casted = ctx.chain().astype(dtype_map={"code": "int"}).run()
casted["code"].iloc[0] == 10
ctx.head(20)["code"].iloc[0] == "10"

inserted = ctx.chain().insert("constant_col", 1).head(2).run()
inserted["constant_col"].tolist() == [1, 1]
"constant_col" not in ctx.head(20).columns
```

### Plotting terminals

All plot terminals return Plotly figures. Inline browser display is not needed
to use the figure object.

```python
figures = [
    ctx.chain().bar(x="segment", y="amount").run(),
    ctx.chain().bar_polar(r="amount", theta="segment").run(),
    ctx.chain().pie(names="segment", values="amount").run(),
    ctx.chain().line(x="created_at", y="amount").run(),
    ctx.chain().scatter(x="x", y="amount").run(),
    ctx.chain().scatter_3d(x="x", y="y", z="amount").run(),
]
all(hasattr(fig, "to_plotly_json") for fig in figures)
```

## Branching, `run_many()`, and `collect()`

A chain handle is immutable; reusing an earlier handle creates independent
branches over a shared snapshot prefix.

```python
base = ctx.chain().filter("x >= 10")
left = base.head(2).mean("x")
right = base.tail(2).mean("x")
left.run() == 20.0
right.run() == 52.5  # tail rows have x=25 and x=80
```

`run_many()` executes branches in one session. Shared prefix operations are
materialized once and branch entry tables are copied so a mutating branch
cannot leak into another branch.

```python
base = ctx.chain().filter("x >= 10")
mutating_branch = base.fillna("x", method="mean").head(2)
plain_branch = base.head(2)
mutated_result, plain_result = mutating_branch.run_many(plain_branch)
print(mutated_result)
print(plain_result)
```

`collect()` returns a new persistent dataset as a `ContextManager`. Delete it
when finished if you do not want it to remain in the registry.

```python
kept = ctx.chain().filter("region == 'North'").head(3).collect()
isinstance(kept, ContextManager)
kept._data_id != ctx._data_id
len(kept.head(10)) == 3
"filter_flag" not in kept.head(10).columns
mf.delete_table(data_id=kept._data_id)
```

`acollect()` is the async equivalent.

```python
async def collect_async():
    return await ctx.chain().head(2).acollect()

async_kept = asyncio.run(collect_async())
len(async_kept.head(10)) == 2
mf.delete_table(data_id=async_kept._data_id)
```

## Complex end-to-end chains

These examples mirror the multi-step chains used in `test_main.py`, with the
operation APIs called directly and expression-based filtering only.

```python
complex_result = (
    ctx.chain()
    .fillna("y", method="mean")
    .filter("x <= 10")
    .mean("cleaned_y_mean_filled")
    .run()
)
print(complex_result)
```

```python
filtered = (
    ctx.chain()
    .filter("created_at >= '2024-01-01' && created_at < '2024-03-01'")
    .filter("x > 0")
    .head(5)
    .run()
)
print(filtered)
```

```python
datetime_chain = (
    ctx.chain()
    .dt.year("created_at")
    .dt.month("created_at")
    .add("dt_created_at_year", "dt_created_at_month")
    .head(5)
    .run()
)
print(datetime_chain)
```

```python
cached_chain = (
    ctx.chain()
    .fillna("y", method="mean")
    .filter("x <= 10")
    .mean("cleaned_y_mean_filled")
)
print(cached_chain.run())
print(cached_chain.run())
```

## Caching, snapshots, and invalidation

Snapshots are stored per root dataset and node path. They stay valid while the
source table's fingerprint (row count + column set) and cache epoch match.
Clearing the source cache or deleting the source dataset removes snapshots.

```python
snapshot_table = f"{mf._backend.registry_schema}.memframe_chain_snapshots"

def ctx_snapshot_count():
    return asyncio.run(
        mf._backend.fetchval(
            f"SELECT COUNT(*) FROM {snapshot_table} "
            f"WHERE source_data_id = {mf._placeholder(1)}",
            ctx._data_id,
        )
    )

cached_chain = ctx.chain().filter("x >= 10").head(2).mean("x")
cached_chain.run() == 20.0
ctx_snapshot_count() > 0

# A second identical execution reuses valid snapshots and returns the same result.
cached_chain.run() == 20.0

# Explicit chain cache clear removes snapshots for this chain root.
cached_chain.clear_cache()
ctx_snapshot_count() == 0

# Sources of invalidation: mutating the source via memFrame changes epoch/columns.
ctx["x"] = ctx.add("x", 1)
ctx.chain().filter("x >= 10").head(2).mean("x").run() != 20.0
"x" in ctx.head(20).columns
```

`clear_cache()` is synchronous; `aclear_cache()` is awaitable.

```python
ctx.chain().head(2).run()
asyncio.run(ctx.chain().aclear_cache())
ctx_snapshot_count() == 0
```

## Errors and limits

Chains validate errors at execution time and always clean up temporary state.
Examples of guarded failures:

```python
# Putting a non-table result in the middle raises OperationError.
try:
    ctx.chain().mean("x").head(2).run()
except OperationError as exc:
    print("Non-table intermediate rejected:", exc)

# Collecting a non-table terminal result raises OperationError.
try:
    ctx.chain().mean("x").collect()
except OperationError as exc:
    print("Non-table collect rejected:", exc)

# Invalid chain operations fail cleanly without modifying the source.
before_columns = list(ctx.head(20).columns)
try:
    ctx.chain().iloc(row_indexer="bad:slice", col_indexer=0).run()
except OperationError as exc:
    print("Invalid chain step rejected:", exc)
print("Source columns unchanged:", list(ctx.head(20).columns) == before_columns)
```

Good to know:

- `.describe()`, `.mean()`, `.bar()`, etc. are lazy chain calls; always finish
  with `.run()` or `.arun()`. Calling `ctx.chain().filter(...).describe()`
  without `.run()` returns a `Chain` handle, not a DataFrame.
- `ctx.chain().mean("x").head(2)` is invalid because a scalar result cannot be
  chained. Put terminal operations last.
- `chunk_size` streaming is not part of chain intermediates; use terminal
  direct context calls for streaming iterators.
- Chain snapshots detect source changes through memFrame's fingerprint + epoch
  mechanism. Raw SQL edits that keep row count and column set identical are not
  detected (same limitation as the existing cache).
- `run_many` requires all branch handles to come from the same `ctx.chain()`
  root graph.
- The fluent `.on(...)` window builder is a direct-context API and is not a
  chain node; use `.rolling(...)`, `.expanding(...)`, and `.ewm(...)` with
  explicit chain arguments instead.
- Index DDL (`create_index`, `drop_index`, `set_order_by`, `list_indexes`,
  `index_capabilities`) and AI/SQL-runner entrypoints (`chat`, `run_sql`, ...)
  are dataset-management/terminal actions; invoke them directly on `ctx` or
  `mf` rather than in the middle of a chain.
- Read-only chains use a temporary cache alias; mutating/unknown chains clone
  the source working table. Operations add generated columns under their
  automatic names for later chain steps.

## Cleanup

The final block closes the in-memory connection used by this page.

```python
"filled" not in ctx.head(20).columns
"dt_created_at_year" not in ctx.head(20).columns
mf.close()
```
