# Column Assignment

memFrame has one assignment syntax for columns:

```python
ctx["name"] = value
```

The value is either a literal (scalar, list, tuple, or Series) or the result of
an operation that generates exactly one column. `ctx.col("name") = ...` is
invalid Python — `ctx.col(...)` is a function call, so use `ctx["name"]` for
assignment.

The same assignment syntax works in async code: await the operation result on
the right-hand side. `await ctx.aset(key, value)` is also available as an
explicitly awaitable form.

## Literal values

```python
ctx["revenue"] = 0                       # scalar broadcast
ctx["revenue"] = [1, 2, 3]               # list
ctx["revenue"] = (1.0, 2.0, 3.0)         # tuple
ctx["revenue"] = df["revenue"]           # pandas Series
```

Values are assigned positionally in `_mf_idx` row order; a Series index is
ignored. The column is created if missing, overwritten if it exists. The type
is inferred from the values (`BOOLEAN`, `BIGINT`, `DOUBLE PRECISION`,
`TIMESTAMP`, or `TEXT`). `NaN`, `NaT`, and `pd.NA` become SQL `NULL`.

The explicit form is [`insert` / `ainsert`](inspect.md#insert):

```python
ctx.insert(column="revenue", value=[1, 2, 3])
await ctx.ainsert(column="revenue", value=[1, 2, 3])
```

## Generated columns

Single-column operations can be assigned directly:

```python
ctx["clean"]  = ctx.fillna("score")
ctx["total"]  = ctx.add("a", "b")
ctx["ytd"]    = ctx.cumsum("sales")
ctx["flag"]   = ctx.compare("a > b")
ctx["scaled"] = ctx.scale("price")
```

The operation runs first under its normal automatic name; the assignment then
adopts that generated column under the requested name. This works for the
inspect `insert`, cleaning, grouped fillna, arithmetic, cumulative, datetime,
comparison, window, grouped statistics with `map_feature=True`, filter flags
(`create_flag=True`), and single-column transform operations. Multi-column and
table-level operations cannot be assigned (see below). The optional AI toolkit
exposes a model-facing `target_col` argument on arithmetic tools; it uses this
same adoption path internally.

Async form:

```python
ctx["clean"] = await ctx.afillna("score")
```

The explicit async assignment call is equivalent:

```python
await ctx.aset("clean", await ctx.afillna("score"))
```

### Automatic names

If you do not assign, the existing automatic name is used:

```python
ctx.fillna("score")        # cleaned_score_mean
ctx.add("a", "b")          # a_add_b
ctx.cumsum("sales")        # cum_sales_sum
ctx.dt.year("created_at")  # dt_created_at_year
ctx.compare("a > b")       # cmp_a_gt_b
ctx.rolling(3).sum("x")    # x_rolling_sum_w3
```

### One column only

An operation that generates zero or several columns cannot be assigned:

```python
ctx["x"] = ctx.dropna()       # rejected: row/table operation
ctx["x"] = ctx.head()         # rejected: no generated column
ctx["x"] = ctx.onehot("cat")  # rejected: multiple columns
```

For an in-place multi-column operation, the assignment raises and removes the
generated columns it just created, leaving the active table as it was.
Table-level operations are not undone; they usually return a new table and
leave the active dataset untouched.

`ctx["x"] = some_dataframe` is also rejected. Assign literal values or a
single-column operation result, not an arbitrary DataFrame.

## Cache behavior

Column assignment and the deep cache are coordinated:

- The **first** assignment consumes the auto name: the generated column is
  renamed to the assigned name and the operation's cache entry is retargeted to
  that column.
- Repeating the same operation hits the cache. A bare call returns the assigned
  column; an assignment to the same name is a no-op.
- Assigning the same operation to a **second** name copies the cached column
  and creates a new cache entry for the new name. Both columns remain. The
  newest cache entry wins, so a bare repeat returns one of the assigned names.
- If the source data or schema changes, the entry's fingerprint/epoch no longer
  matches and the operation recomputes.

With `MemFrame(deep_cache=False)` there is no deep cache to retarget; assignment
still renames the generated column, and repeats recompute.

## Inspect example

`insert` is the inspect operation that generates a single column, so its result
is assignable:

```python
ctx["region"] = ctx.insert(column="tmp_region", value=["retail", "enterprise"])
```

`tmp_region` is renamed to `region`; it does not remain in the table.

Table and metadata operations (`head`, `tail`, `sample`, `astype`, `rename`,
`drop`, `update`, reports) do not generate a single assignable column and are
rejected by assignment.
