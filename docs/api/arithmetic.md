# Arithmetic

> **Example data:** copy the setup cell from [Example Data](example-data.md) into Colab once, then run the examples below. Examples use that `ctx`; local frames are shown inline.

Source: `src/memframe/wrappers/analytix/arithmetic.py`

`ArithmeticWrapper` is the public arithmetic interface exposed through a
`ContextManager`. It provides pandas-like methods for binary arithmetic (add,
subtract, multiply, divide, modulo, power), unary transforms (absolute, negate,
round, ceil, floor, truncate), exp/log/root operations, trigonometric functions,
and complex operations (weighted sum, percentage change, normalize range).

Users normally call arithmetic methods directly on a dataset context returned by
an upload operation:

```python
# ctx is defined in the Example Data setup
ctx["total_income"] = ctx.add("salary", "bonus")
```

The same methods are also available from `ctx.arithmetic`.

The lower-level files are implementation details:

- `src/memframe/core/analytix/arithmetic.py` builds and executes backend-specific SQL.
- `src/memframe/core/orchestrator/analytix/arithmetic.py` resolves the active dataset
  context and passes persistence metadata.
- `src/memframe/wrappers/analytix/arithmetic.py` exposes synchronous and asynchronous
  public methods.

## Public API

Every arithmetic operation has synchronous and asynchronous forms:

| Synchronous | Asynchronous | Purpose |
| --- | --- | --- |
| `add(col1, col2)` | `await aadd(...)` | Add two columns or scalar values |
| `subtract(col1, col2)` | `await asubtract(...)` | Subtract second operand from first |
| `sub(col1, col2)` | `await asub(...)` | Alias for subtract |
| `mul(col1, col2)` | `await amul(...)` | Multiply two operands |
| `div(col1, col2)` | `await adiv(...)` | Divide first operand by second |
| `mod(col1, col2)` | `await amod(...)` | Modulo of first by second |
| `pow(col1, col2)` | `await apow(...)` | First operand to power of second |
| `abs(column)` | `await aabs(...)` | Absolute value |
| `negate(column)` | `await anegate(...)` | Negate values |
| `round(column, digits=0)` | `await around(...)` | Round to given digits |
| `ceil(column)` | `await aceil(...)` | Ceiling |
| `floor(column)` | `await afloor(...)` | Floor |
| `truncate(column, digits=0)` | `await atruncate(...)` | Truncate to given digits |
| `exp(column)` | `await aexp(...)` | Exponential transform |
| `log(column)` | `await alog(...)` | Natural logarithm |
| `log10(column)` | `await alog10(...)` | Base-10 logarithm |
| `sqrt(column)` | `await asqrt(...)` | Square root |
| `sin(column)` | — | Sine (sync only) |
| `cos(column)` | — | Cosine (sync only) |
| `tan(column)` | — | Tangent (sync only) |
| `asin(column)` | `await aasin(...)` | Arcsine |
| `acos(column)` | `await aacos(...)` | Arccosine |
| `atan(column)` | `await aatan(...)` | Arctangent |
| `atan2(col1, col2)` | `await aatan2(...)` | Two-argument arctangent |
| `weighted_sum(col1, col2, weight1=1, weight2=1)` | `await aweighted_sum(...)` | Weighted sum of two operands |
| `percentage_change(old_col, new_col)` | `await apercentage_change(...)` | Percentage change |
| `normalize_range(column)` | `await anormalize_range(...)` | Min-max normalize |

Public methods return the resulting DataFrame directly. Invalid operations
raise `OperationError`.

The result column is auto-named unless you assign it. Use
`ctx["name"] = ctx.add(...)` to choose the name, or call the operation without
an assignment to keep the automatic name. See
[Column Assignment](assignment.md) for the cache behavior.

## Usage Overview

```python
# ctx is defined in the Example Data setup

ctx["total_income"] = ctx.add("salary", "bonus")
```

```python
# ctx is defined in the Example Data setup

await ctx.aset(
    "normalized_salary",
    await ctx.anormalize_range("salary"),
)
```

## Binary Operations

### `add`, `subtract`, `sub`, `mul`, `div`

These methods combine two columns or a column with a scalar.

```python
ctx["total_income"] = ctx.add("salary", "bonus")
ctx["double_salary"] = ctx.mul("salary", 2)
ctx["salary_per_age"] = ctx.div("salary", "age")
```

```python
await ctx.aset("net_sales", await ctx.asubtract("sales", "bonus"))
await ctx.aset("sales_x_age", await ctx.amul("sales", "age"))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `col1` | `str`, `float`, or `int` | First operand (column name or scalar). |
| `col2` | `str`, `float`, or `int` | Second operand (column name or scalar). |

Numeric-looking text columns are automatically cast to numeric before the
operation.

### `mod`

Modulo between two operands. Uses `MOD()` on PostgreSQL and DuckDB, `modulo()`
on ClickHouse.

```python
ctx["salary_mod"] = ctx.mod("salary", 1000)
```

```python
await ctx.aset("age_mod", await ctx.amod("age", "8"))
```

### `pow`

Raises the first operand to the power of the second. Uses `POWER()` on
PostgreSQL and DuckDB, `pow()` on ClickHouse.

```python
ctx["age_squared"] = ctx.pow("age", 2)
```

```python
await ctx.aset("sales_cubed", await ctx.apow("sales", "3"))
```

## Unary Operations

### `abs`, `negate`

```python
ctx["abs_score"] = ctx.abs("score")
ctx["neg_score"] = ctx.negate("score")
```

```python
await ctx.aset("abs_score", await ctx.aabs("score"))
```

### `round`, `ceil`, `floor`, `truncate`

`round` rounds to the given number of decimal places. `ceil` and `floor` each
return the nearest integer. `truncate` truncates toward zero to the given
number of digits.

```python
ctx["rounded_score"] = ctx.round("score", 1)
ctx["ceil_score"] = ctx.ceil("score")
ctx["floor_score"] = ctx.floor("score")
ctx["truncated_score"] = ctx.truncate("score", 0)
```

```python
await ctx.aset("rounded_sales", await ctx.around("sales", 0))
```

Parameters:

| Parameter | Type | Description |
| --- | --- | --- |
| `column` | `str` | Numeric column to transform. |
| `digits` | `int` | Number of decimal places (for `round` and `truncate`). Defaults to 0. |

On PostgreSQL, `ROUND(double, integer)` does not exist — the column is cast to
`NUMERIC` internally.

## Exp / Log / Root

### `exp`, `log`, `log10`, `sqrt`

```python
ctx["exp_age"] = ctx.exp("age")
ctx["log_salary"] = ctx.log("salary")
ctx["log10_salary"] = ctx.log10("salary")
ctx["sqrt_age"] = ctx.sqrt("age")
```

```python
await ctx.aset("exp_age", await ctx.aexp("age"))
await ctx.aset("log10_salary", await ctx.alog10("salary"))
```

Natural logarithm uses `LN()` on PostgreSQL and DuckDB, `log()` on ClickHouse.
Base-10 log uses `LOG()` (one-arg) on PostgreSQL, `LOG10()` on DuckDB,
`log10()` on ClickHouse.
Negative or zero inputs produce `NULL`.

## Trigonometric Functions

### `sin`, `cos`, `tan`

Standard trigonometric functions operating on radian values.

The main example table has no `[-1, 1]` column, so these examples use a small
local frame:

| `angle` | `ratio` | `x` | `y` |
| --- | --- | --- | --- |
| `0.0` | `-1.0` | `1.0` | `1.0` |
| `0.5` | `-0.5` | `2.0` | `1.5` |
| `1.0` | `0.0` | `3.0` | `2.0` |
| `1.5` | `0.5` | `4.0` | `2.5` |
| `2.0` | `1.0` | `5.0` | `3.0` |

```python
trig = pd.DataFrame({
    "angle": [0.0, 0.5, 1.0, 1.5, 2.0],
    "ratio": [-1.0, -0.5, 0.0, 0.5, 1.0],
    "x": [1.0, 2.0, 3.0, 4.0, 5.0],
    "y": [1.0, 1.5, 2.0, 2.5, 3.0],
})
trig_ctx = mf.DataFrame(trig, filename="trig")

trig_ctx["sin_angle"] = trig_ctx.sin("angle")
trig_ctx["cos_angle"] = trig_ctx.cos("angle")
trig_ctx["tan_angle"] = trig_ctx.tan("angle")
```

### `asin`, `acos`, `atan`

Inverse trigonometric functions.

```python
trig_ctx["angle_asin"] = trig_ctx.asin("ratio")
trig_ctx["angle_acos"] = trig_ctx.acos("ratio")
trig_ctx["angle_atan"] = trig_ctx.atan("ratio")
```

### `atan2`

Two-argument arctangent of `col1 / col2`.

```python
trig_ctx["atan2_angle"] = trig_ctx.atan2("y", "x")
```

```python
await trig_ctx.aset("theta", await trig_ctx.aatan2("y", "x"))
```

## Complex Operations

### `weighted_sum`

Computes `(col1 * weight1 + col2 * weight2) / (weight1 + weight2)`.

```python
ctx["weighted"] = ctx.weighted_sum("salary", "bonus", 0.7, 0.3)
```

```python
await ctx.aset(
    "weighted_avg",
    await ctx.aweighted_sum("salary", "bonus", 0.5, 0.5),
)
```

### `percentage_change`

Computes `((new - old) / |old|) * 100`.

```python
ctx["pct_change"] = ctx.percentage_change("salary", "bonus")
```

```python
await ctx.aset("pct_change", await ctx.apercentage_change("salary", "bonus"))
```

### `normalize_range`

Applies min-max normalization: `(value - min) / (max - min)`.

```python
ctx["normalized_salary"] = ctx.normalize_range("salary")
```

```python
await ctx.aset("scaled_age", await ctx.anormalize_range("age"))
```

## Return Values and Errors

Public arithmetic methods return a preview DataFrame directly. The assignment
form `ctx["name"] = ctx.add(...)` returns `None` and raises `OperationError` on
failure. Generated table names and expression metadata remain internal to the
cache and AI layers.

## Generated Columns

Arithmetic is non-destructive to the source columns. Each operation:

1. Adds a result column to the active source table (auto-named, or the assigned
   name through `ctx["name"] = ...`).
2. Populates the result column using a SQL `UPDATE`.
3. Returns a preview DataFrame; table metadata remains internal.

Without an assignment the existing automatic name is used (for example
`salary_add_bonus`). See [Column Assignment](assignment.md) for naming and cache
behavior.

## Backend Behavior

Arithmetic supports DuckDB, PostgreSQL, and ClickHouse adapters:

- Identifiers are sanitized and quoted before SQL is generated.
- Numeric-looking text columns are auto-cast via backend-specific functions
  (`TRY_CAST` on DuckDB, regex + cast on PostgreSQL, `toFloat64OrNull` on
  ClickHouse).
- `ROUND` with decimal digits casts to `NUMERIC` on PostgreSQL.
- `MOD`/`POWER`/`LN`/`LOG10`/`TRUNC` use backend-specific function names.
- `percentage_change` and `normalize_range` use `1.0 *` to force floating-point
  division, avoiding integer truncation.
- ClickHouse uses `ALTER TABLE ... UPDATE` instead of standard `UPDATE`.

## Errors

Arithmetic methods raise `OperationError` for backend or validation failures:

- Division by zero produces `NULL` in the result column (division uses
  `NULLIF(denominator, 0)`).
- Negative or zero inputs to `log`/`log10` produce `NULL`.
- Negative inputs to `sqrt` produce `NULL`.
- Values outside `[-1, 1]` for `asin`/`acos` produce `NULL`.
- Unsupported backends raise `OperationError`.

## API Reference

::: memframe.wrappers.analytix.arithmetic.ArithmeticWrapper
    options:
      show_root_heading: true
      show_root_full_path: true
      members:
        - aadd
        - add
        - asubtract
        - subtract
        - asub
        - sub
        - amul
        - mul
        - adiv
        - div
        - amod
        - mod
        - apow
        - pow
        - aabs
        - abs
        - anegate
        - negate
        - around
        - round
        - aceil
        - ceil
        - afloor
        - floor
        - atruncate
        - truncate
        - aexp
        - exp
        - alog
        - log
        - alog10
        - log10
        - asqrt
        - sqrt
        - sin
        - cos
        - tan
        - aasin
        - asin
        - aacos
        - acos
        - aatan
        - atan
        - aatan2
        - atan2
        - aweighted_sum
        - weighted_sum
        - apercentage_change
        - percentage_change
        - anormalize_range
        - normalize_range
