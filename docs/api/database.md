# Dataset Operations

Source: `src/memframe/client.py`

`OpsWrapper` is the public dataset-operation interface exposed through
`MemFrame`. It manages uploaded datasets, tracks the active dataset, and reads
or records operation history. Each public method has an asynchronous
`a`-prefixed form and a synchronous form. The implementations live on
`OpsMixin` (`src/memframe/db_manager/ops.py`), which `MemFrame` inherits, and
the connection lifecycle lives on its `ConnectorManager`.

Examples below assume an active `MemFrame` connection:

```python
from memframe import MemFrame

mf = MemFrame(connection_type="local", connection_params={"db_path": "memframe.duckdb"})
mf.connect()
```

## Public API

| Synchronous | Asynchronous | Purpose |
| --- | --- | --- |
| `list_tables()` | `await alist_tables()` | List successful uploads |
| `set_active(data_id)` | `await aset_active(data_id)` | Set the active dataset (returns a `ContextManager`) |
| `get_active_table()` | `await aget_active_table()` | Read the active dataset ID |
| `delete_table(data_id=None, filename=None)` | `await adelete_table(data_id=None, filename=None)` | Delete an uploaded dataset |
| `list_operations(data_id=None)` | `await alist_operations(data_id=None)` | List operation history |
| `retrieve_operation(data_id, opidx)` | `await aretrieve_operation(data_id, opidx)` | Retrieve an operation's stored result |

## Dataset Management

### List Uploaded Datasets

```python
tables = mf.list_tables()
```

```python
tables = await mf.alist_tables()
```

The result is ordered from newest to oldest:

```python
[
    {"data_id": "a1b2c3", "filename": "customers.csv"},
    {"data_id": "d4e5f6", "filename": "orders.parquet"},
]
```

Only registry entries whose upload completed successfully are returned.

### Select the Active Dataset

```python
# set_active returns a ContextManager bound to the dataset
ctx = mf.set_active("a1b2c3")
ctx.select_dtypes(include="numeric")   # operate directly on the returned context
active_id = mf.get_active_table()      # still returns the active data_id string
```

```python
ctx = await mf.aset_active("a1b2c3")
```

Setting an active dataset first verifies that its upload table exists.
`set_active`/`aset_active` return a `ContextManager` you can use for subsequent
operations; methods that accept an optional `data_id` use the active dataset
when no ID is given. `get_active_table()` continues to return the active
`data_id` string.

### Delete a Dataset

Delete by `data_id`:

```python
mf.delete_table(data_id="a1b2c3")
```

Delete by original filename:

```python
mf.delete_table(filename="customers.csv")
```

Deletion drops the dataset's generated cache tables, drops its upload
table, removes its registry records, and clears the active dataset when
necessary.

!!! warning
    Dataset deletion is permanent.

## Operation History

List the recorded operations for a dataset:

```python
operations = mf.list_operations("a1b2c3")
```

Each record contains the operation index, type, class, method, decoded
parameters, cache metadata, columns, and generated/ref table details:

```python
{
    "data_id": "a1b2c3",
    "opidx": 3,
    "operation": "StatsWrapper.mean",
    "operation_type": "method_call",
    "class_name": "StatsWrapper",
    "method_name": "mean",
    "params": {"column": "salary"},
    "kwargs": {},
    "table_name": "a1b2c3__base",
    "generated_table_name": "a1b2c3__op_3",
    "schema": "memframe_cache",
    "cache_kind": "ref",
    "ref_schema": "memframe_upload",
    "ref_table": "a1b2c3__base",
    "involved_cols": ["salary"],
    "generated_cols": [],
    "result_cols": ["salary"],
    "is_deep_cache": True,
    "owns_table": False,
    "created_at": datetime(...),
}
```

`params` is decoded from the stored call signature and excludes internal cache
keys. `involved_cols`, `generated_cols`, and `result_cols` are decoded lists.
Legacy rows without class/method information fall back to `operation_type`.
When no `data_id` is supplied, `list_operations` uses the active dataset.

Retrieve the stored result of one operation:

```python
result = mf.retrieve_operation("a1b2c3", opidx=2)
```

The return value is the operation's cached result materialized in the active
`renderer` form: a plain-text preview table for `"inline"`, a
`pandas.DataFrame` for `"pandas"`, or a `polars.DataFrame` for `"polars"` when
the operation returned a table, or the recorded scalar/dict/list payload for
operations with an actual result. Sorted and filtered results keep their
stored row order, and preview limits apply as they do on a cache hit.

Pass `return_table=True` to get the generated/ref table name instead:

```python
table_name = mf.retrieve_operation("a1b2c3", opidx=2, return_table=True)
```

`DataNotFound` is raised when the operation is not recorded or no stored
result exists for it. Operations that were not deep-cached have no persisted
result to retrieve.

Operation recording is handled internally by memFrame when library operations
create generated tables.

## Errors

- Operations that require a database raise `RuntimeError` when not connected.
- Selecting an unknown `data_id` raises `DataNotFound`.
- Deletion requires either `data_id` or `filename`.
- Listing operations without a supplied or active dataset raises `ValueError`.

## API Reference

<div class="compact-api" markdown="1">

::: memframe.client.MemFrame
    options:
      show_root_heading: true
      show_root_full_path: true
      members:
        - alist_tables
        - list_tables
        - aset_active
        - set_active
        - aget_active_table
        - get_active_table
        - adelete_table
        - delete_table
        - alist_operations
        - list_operations
        - aretrieve_operation
        - retrieve_operation

</div>
