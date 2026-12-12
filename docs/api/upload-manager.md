# Upload Manager

Source: `src/wrappers/upload.py`

`UploadWrapper` is the public upload interface exposed through `MemFrame`. It
ingests CSV files, Parquet files, and pandas DataFrames into the connected
DuckDB or PostgreSQL backend. Successful uploads are recorded in
`memframe_csv_registry.memframe_csv_registry` and return a `ContextManager` bound to the new dataset.

Each upload creates a physical `<data_id>__base` table with the immutable
`_mf_idx` and a public `<data_id>` view containing only user-visible columns.
Internal operations use the base table; `SELECT *` on the dataset view never
returns `_mf_idx`.

Users normally call these methods on a connected `MemFrame` instance. The
lower-level uploader methods in `src/core/ingestion/upload_manager.py` are
implementation details used by the wrapper.

Examples below assume an active `MemFrame` connection:

```python
from memframe import MemFrame

mf = MemFrame(connection_type="local", connection_params={"db_path": "memframe.duckdb"})
mf.connect()
```

## Public API

Every upload format has synchronous and asynchronous forms:

| Synchronous | Asynchronous | Input |
| --- | --- | --- |
| `upload_csv(path)` | `await aupload_csv(path)` | CSV file |
| `upload_parquet(path)` | `await aupload_parquet(path)` | Parquet file |
| `upload_df(df, filename=None)` | `await aupload_df(df, filename=None)` | pandas DataFrame |
| `upload_json(data, filename=None)` | `await aupload_json(data, filename=None)` | JSON-shaped dict/list payload |

All eight methods return a `ContextManager`.

### Upload a CSV

```python
dataset = mf.upload_csv("data/customers.csv")
```

```python
dataset = await mf.aupload_csv("data/customers.csv")
```

CSV ingestion:

1. Detects the source encoding.
2. Cleans and deduplicates column names.
3. Samples values to infer column types.
4. Loads values into a text staging table.
5. Safely casts each column into the final `memframe_upload` table.
6. Drops the staging table and records the upload.

Values that cannot be cast to an inferred type become `NULL` instead of
aborting the entire CSV upload.

### Upload Parquet

```python
dataset = mf.upload_parquet("data/events.parquet")
```

Parquet files are read with PyArrow. The upload manager normalizes column names,
infers types from a sample, creates the final table, and inserts the complete
Arrow table.

### Upload a pandas DataFrame

```python
dataset = mf.DataFrame(
    {
        "customer_id": [1, 2],
        "segment": ["retail", "enterprise"],
    },
    filename="customers.csv",
)
```

`mf.DataFrame(...)` is the pandas-style constructor and the preferred way to
upload in-memory data. If you already have a pandas DataFrame, the explicit
upload form is `mf.upload_df(frame, filename="customers.csv")`.

The DataFrame path normalizes in-memory data to an Arrow table and inserts it
directly; JSON-shaped dict/list inputs are routed through `upload_json`.
Inserts are batched (100,000 rows), and the target-schema cast is applied per
batch, so the uploaded table is not duplicated in memory for the cast.

### Upload JSON-shaped data

```python
dataset = mf.upload_json(payload, filename="customers")
dataset = await mf.aupload_json(payload, filename="customers")
```

`upload_json` turns a JSON-shaped in-memory payload into a dataset without you
building a pandas DataFrame first. It accepts:

| Shape | Example |
| --- | --- |
| Column dict of lists | `{"name": ["Alice", "Bob"], "age": [24, 27]}` |
| Row-labelled columns | `{"name": {0: "Alice", 1: "Bob"}, "age": {0: 24, 1: 27}}` |
| Records | `[{"name": "Alice", "age": 24}, {"name": "Bob", "age": 27}]` |
| Split table | `{"columns": ["name", "age"], "data": [["Alice", 24], ["Bob", 27]]}` |

`OrderedDict` works anywhere a dict is accepted, and column order is preserved.

```python
payload = {
    "columns": ["Name", "Age", "City"],
    "data": [
        ["Alice", 24, "New York"],
        ["Bob", 27, "Los Angeles"],
        ["Charlie", 22, "Chicago"],
        ["David", 32, "Houston"],
    ],
}
dataset = mf.upload_json(payload, filename="json_customers")
dataset.head()
```

Notes:

- A dict of dicts uses the inner keys as row labels. Labels are not stored —
  tables are unordered — so add an explicit id column when the labels matter.
- List-of-record inputs union their keys; a missing key becomes `NULL`.
- Dict/list payloads are converted directly to Arrow. pandas is never
  constructed for these shapes; it is used only when you pass a
  `pd.DataFrame` yourself.
- The split shape is recognized when the payload has exactly the keys
  `columns` and `data`, `columns` is a list of strings, and every entry of
  `data` is a list or tuple. Row widths must match, otherwise
  `ConfigurationError` is raised. A normal table whose only columns are
  literally `columns`/`data` is treated as columnar unless it matches this shape.
- Empty input, ragged rows, non-record lists, heterogeneous column shapes, and
  scalar dict values raise `ConfigurationError`.
- Column typing follows the normal upload path: Arrow inference first, then the
  heuristic detector. Nested dict/list cell values are stored as JSON text.
- `columns=` selects and orders columns; names not present in the payload are
  added as all-`NULL` columns. `dtype`/`dtypes` are applied at the database
  schema level, and `filename` behaves exactly like `upload_df`.
- `upload_json` accepts Python objects only; it does not parse JSON text or
  files. Use `upload_csv`/`upload_parquet` for files, or call `json.loads(...)`
  yourself first. A pandas DataFrame is also accepted and uploaded through the
  pandas path.

### From in-memory data

`mf.DataFrame(...)` is the pandas-style constructor: it accepts a dict in any
`upload_json` shape, a list of record dicts, a `pd.DataFrame`, or an existing
dataset context, and uploads it to the upload schema. JSON-like inputs are
converted directly to Arrow through `upload_json`; no pandas frame is built.
Other input types raise `ConfigurationError`. The pandas `index` parameter is
not supported; `filename` and `dtypes` are optional memFrame extensions.

Copying an existing dataset context (`mf.DataFrame(ctx)`) is done server-side
with `CREATE TABLE AS SELECT`: the full table is never downloaded into the
client, and `columns`, `dtype`, and `dtypes` are applied in SQL.

```python
dataset = mf.DataFrame({"id": [1, 2], "name": ["a", "b"]}, filename="built.csv")
dataset = mf.DataFrame([{"id": 1, "name": "a"}, {"id": 2, "name": "b"}])
dataset = mf.DataFrame({"columns": ["id", "name"], "data": [[1, "a"], [2, "b"]]})
dataset = mf.DataFrame(pd.DataFrame({"id": [1, 2]}), dtypes={"id": "BIGINT"})
dataset = mf.DataFrame(existing_dataset)   # server-side snapshot
```

## Column Names

Column names are normalized before table creation:

- Empty names become `column_<index>`.
- Leading and trailing whitespace and quote characters are removed.
- Characters other than letters, numbers, and `_` become `_`.
- Names beginning with a number receive a leading `_`.
- Duplicate names receive numeric suffixes such as `_1` and `_2`.

## Backend Behavior

For DuckDB, CSV data is first read with PyArrow and registered with the active
DuckDB connection. If PyArrow cannot read the source, ingestion falls back to
Python's CSV reader.

For PostgreSQL, CSV data is loaded with `COPY`. Rows with an unexpected number
of fields use a padding/truncation fallback before they are copied.

## Errors

- Uploading before connecting raises `RuntimeError`.
- A missing CSV or Parquet path raises `FileNotFoundError`.
- `upload_df` raises `ConfigurationError` for non-DataFrame values.
- `upload_json` raises `ConfigurationError` for unsupported shapes, empty
  input, ragged rows, or non-record lists.
- A DataFrame with no columns raises `ConfigurationError`.

## API Reference

::: memframe.client.MemFrame
    options:
      show_root_heading: true
      show_root_full_path: true
      members:
        - aupload_csv
        - upload_csv
        - aupload_parquet
        - upload_parquet
        - aupload_df
        - upload_df
        - aupload_json
        - upload_json
