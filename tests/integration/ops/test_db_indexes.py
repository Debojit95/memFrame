if __name__ == "__main__":
    from _bootstrap import direct

    direct(__file__)

import uuid

import pandas as pd
import pytest

from memframe.exceptions import OperationError


def _name(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


@pytest.fixture
def indexed_ctx(connected_memframe):
    ctx = connected_memframe.upload_df(
        pd.DataFrame(
            {
                "id": [1, 2, 3],
                "name": ["alpha", "beta", "gamma"],
            }
        ),
        filename="db_indexes",
    )
    try:
        yield ctx
    finally:
        try:
            connected_memframe.delete_table(filename="db_indexes")
        except Exception:
            pass


def test_index_capabilities(indexed_ctx, backend_config):
    caps = indexed_ctx.index_capabilities()
    backend = backend_config["backend"]

    assert caps["backend"] == backend
    assert caps["default_index_type"] in caps["index_types"]
    if backend == "duckdb":
        assert set(caps["index_types"]) == {"art", "auto"}
        assert caps["supports"]["zonemap_automatic"] is True
    elif backend == "postgres":
        assert "spgist" in caps["index_types"]
        assert caps["supports"]["partial"] is True
    else:
        assert caps["supports"]["projection"] is True
        assert caps["supports"]["physical_order_by"] is True
        assert "projection_index_supported" in caps


def test_create_list_drop(indexed_ctx, backend_config):
    backend = backend_config["backend"]

    name = _name("idx_id")
    if backend == "clickhouse":
        created = indexed_ctx.create_index(
            columns=["id"], name=name, index_type="minmax"
        )
        assert created["source"] == "skipping"
        listed = indexed_ctx.list_indexes()
        assert any(row["name"] == name for row in listed)
        assert any(row["source"] == "order_by" for row in listed)
        assert indexed_ctx.drop_index(name)["dropped"] is True
        assert all(row["name"] != name for row in indexed_ctx.list_indexes())
    else:
        created = indexed_ctx.create_index(columns=["id"], name=name)
        assert created["source"] == "index"
        assert created["name"] == name
        assert any(row["name"] == name for row in indexed_ctx.list_indexes())
        assert indexed_ctx.drop_index(name)["dropped"] is True
        assert all(row["name"] != name for row in indexed_ctx.list_indexes())


def test_unique_index(indexed_ctx, backend_config):
    backend = backend_config["backend"]
    if backend == "clickhouse":
        with pytest.raises(OperationError, match="unique"):
            indexed_ctx.create_index(columns=["name"], unique=True)
        return

    created = indexed_ctx.create_index(
        columns=["name"], name=_name("idx_name"), unique=True
    )
    assert created["unique"] is True


def test_unique_index_rejects_duplicates(connected_memframe, backend_config):
    if backend_config["backend"] == "clickhouse":
        pytest.skip("ClickHouse has no unique secondary indexes")

    ctx = connected_memframe.upload_df(
        pd.DataFrame({"name": ["dup", "dup"]}), filename="db_indexes_dupes"
    )
    try:
        with pytest.raises(OperationError, match="create_index"):
            ctx.create_index(columns=["name"], unique=True)
    finally:
        connected_memframe.delete_table(filename="db_indexes_dupes")


def test_postgres_options(indexed_ctx, backend_config):
    if backend_config["backend"] != "postgres":
        pytest.skip("PostgreSQL-specific index options")

    partial = indexed_ctx.create_index(
        columns=["name"],
        name=_name("idx_partial"),
        where="id > 1",
        include=["id"],
    )
    assert partial["valid"] is True

    concurrent = indexed_ctx.create_index(
        columns=["id"], name=_name("idx_concurrent"), concurrently=True
    )
    assert concurrent["valid"] is True

    brin = indexed_ctx.create_index(
        columns=["id"], name=_name("idx_brin"), method="brin"
    )
    assert brin["method"] == "brin"


def test_postgres_method_matrix(indexed_ctx, backend_config):
    if backend_config["backend"] != "postgres":
        pytest.skip("PostgreSQL-specific index methods")

    # GiST has no default opclass for integer/text, and GIN has none for text;
    # both are covered in the expression-index test. The remaining core methods
    # run here.
    cases = {
        "btree": ["id"],
        "hash": ["id"],
        "spgist": ["name"],
        "brin": ["id"],
    }
    for method, columns in cases.items():
        name = _name(f"idx_m_{method}")
        created = indexed_ctx.create_index(
            columns=columns, name=name, method=method
        )
        assert created["index_type"] == method
        assert created["valid"] is True
        row = next(r for r in indexed_ctx.list_indexes() if r["name"] == name)
        assert row["columns"] == columns
        assert row["index_type"] == method


def test_postgres_metadata(indexed_ctx, backend_config):
    if backend_config["backend"] != "postgres":
        pytest.skip("PostgreSQL-specific index metadata")

    name = _name("idx_meta")
    indexed_ctx.create_index(
        columns=["id"], name=name, include=["name"]
    )
    row = next(r for r in indexed_ctx.list_indexes() if r["name"] == name)
    assert row["columns"] == ["id"]
    assert row["include"] == ["name"]
    assert row["valid"] is True


def test_postgres_invalid_combinations(indexed_ctx, backend_config):
    if backend_config["backend"] != "postgres":
        pytest.skip("PostgreSQL-specific index validation")

    with pytest.raises(OperationError, match="UNIQUE"):
        indexed_ctx.create_index(
            columns=["id"], unique=True, method="hash"
        )
    with pytest.raises(OperationError, match="INCLUDE"):
        indexed_ctx.create_index(
            columns=["id"], method="brin", include=["name"]
        )
    with pytest.raises(OperationError, match="not both"):
        indexed_ctx.create_index(
            columns=["id"], expression="lower(name)"
        )


def test_postgres_expression_indexes(indexed_ctx, backend_config):
    if backend_config["backend"] != "postgres":
        pytest.skip("PostgreSQL-specific expression indexes")

    name = _name("idx_lower")
    created = indexed_ctx.create_index(
        expression="lower(name)", name=name
    )
    assert created["index_type"] == "btree"
    assert created["expression"] == "lower(name)"
    assert created["columns"] is None
    row = next(r for r in indexed_ctx.list_indexes() if r["name"] == name)
    assert row["expression"] == "lower(name)"
    assert row["columns"] is None

    # GIN and GiST have no default opclass for text/integer, so cover them
    # with expressions that do have one.
    gin = indexed_ctx.create_index(
        expression="to_tsvector('simple', name)",
        method="gin",
        name=_name("idx_tsv"),
    )
    assert gin["index_type"] == "gin"

    gist = indexed_ctx.create_index(
        expression="point(id, id)",
        method="gist",
        name=_name("idx_point"),
    )
    assert gist["index_type"] == "gist"


def test_postgres_analyze(indexed_ctx, backend_config):
    if backend_config["backend"] != "postgres":
        pytest.skip("PostgreSQL-specific analyze option")

    created = indexed_ctx.create_index(
        columns=["id"], name=_name("idx_analyze"), analyze=True
    )
    assert created["analyzed"] is True


def test_clickhouse_default_projection(indexed_ctx, backend_config):
    if backend_config["backend"] != "clickhouse":
        pytest.skip("ClickHouse-specific projection indexes")

    name = _name("proj_name")
    created = indexed_ctx.create_index(columns=["name"], name=name)
    assert created["source"] == "projection_index"

    listed = indexed_ctx.list_indexes()
    projection = next(row for row in listed if row["name"] == name)
    assert projection["source"] == "projection_index"
    assert "_part_offset" in (projection.get("definition") or "")

    composite = _name("proj_composite")
    created_composite = indexed_ctx.create_index(
        columns=["id", "name"], name=composite
    )
    assert created_composite["source"] == "projection_index"

    explicit = _name("proj_explicit")
    created_explicit = indexed_ctx.create_index(
        columns=["id"], name=explicit, index_type="projection"
    )
    assert created_explicit["source"] == "projection_index"

    assert indexed_ctx.drop_index(name)["dropped"] is True
    assert indexed_ctx.drop_index(composite)["dropped"] is True
    assert indexed_ctx.drop_index(explicit)["dropped"] is True
    remaining = {row["name"] for row in indexed_ctx.list_indexes()}
    assert name not in remaining
    assert composite not in remaining
    assert explicit not in remaining


def test_clickhouse_skipping_index(indexed_ctx, backend_config):
    if backend_config["backend"] != "clickhouse":
        pytest.skip("ClickHouse-specific skipping indexes")

    bloom_name = _name("idx_name_bloom")
    created = indexed_ctx.create_index(
        columns=["name"],
        name=bloom_name,
        index_type="bloom_filter",
        granularity=2,
    )
    assert created["type"] == "bloom_filter"
    assert created["granularity"] == 2

    expr_name = _name("idx_name_expr")
    expression = indexed_ctx.create_index(
        expression="lower(name)",
        name=expr_name,
        index_type="minmax",
    )
    assert expression["expression"] == "lower(name)"

    listed = indexed_ctx.list_indexes()
    names = {row["name"] for row in listed}
    assert {bloom_name, expr_name} <= names

    # Unnamed expression indexes must not collide on the old "_skip_idx" name.
    first = indexed_ctx.create_index(
        expression="lower(name)", index_type="minmax"
    )
    second = indexed_ctx.create_index(
        expression="upper(name)", index_type="minmax"
    )
    assert first["name"] != second["name"]
    names = {row["name"] for row in indexed_ctx.list_indexes()}
    assert {first["name"], second["name"]} <= names

    set_name = _name("idx_set")
    set_index = indexed_ctx.create_index(
        columns=["id"], name=set_name, index_type="set(4)"
    )
    assert set_index["type"].lower().startswith("set")
    assert set_index["granularity"] == 1


def test_registry_has_no_index_cols(backend_config):
    import asyncio

    from memframe import MemFrame

    async def run():
        instance = MemFrame(
            connection_type=backend_config["connection_type"],
            connection_params=backend_config.get("params", {}),
        renderer="pandas")
        await instance.aconnect()
        try:
            backend = instance._backend
            if backend.backend == "clickhouse":
                rows = await backend.fetch(
                    "SELECT name FROM system.columns "
                    "WHERE database = ? AND table = 'memframe_csv_registry' "
                    "AND name = 'index_cols'",
                    backend.registry_schema,
                )
            else:
                p1 = backend.placeholder(1)
                p2 = backend.placeholder(2)
                rows = await backend.fetch(
                    "SELECT column_name FROM information_schema.columns "
                    f"WHERE table_schema = {p1} "
                    "AND table_name = 'memframe_csv_registry' "
                    f"AND column_name = {p2}",
                    backend.registry_schema,
                    "index_cols",
                )
            assert rows == []
        finally:
            await instance.aclose()

    asyncio.run(run())


def test_dropping_dataset_removes_indexes(connected_memframe, backend_config):
    ctx = connected_memframe.upload_df(
        pd.DataFrame({"id": [1, 2]}), filename="db_indexes_drop"
    )
    name = _name("idx_drop")
    if backend_config["backend"] == "clickhouse":
        ctx.create_index(columns=["id"], name=name, index_type="minmax")
    else:
        ctx.create_index(columns=["id"], name=name)
    connected_memframe.delete_table(filename="db_indexes_drop")

    with pytest.raises(Exception):
        ctx.list_indexes()
