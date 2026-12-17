import asyncio

import pyarrow as pa
import pyarrow.parquet as pq

from memframe import MemFrame


def test_parquet_upload_does_not_read_whole_file(tmp_path, monkeypatch):
    path = tmp_path / "stream.parquet"
    pq.write_table(pa.table({"a": list(range(5))}), path)

    import memframe.core.ingestion.upload.strategies.parquet as parquet_mod

    def boom(*args, **kwargs):
        raise AssertionError("parquet upload must stream batches, not read_table")

    monkeypatch.setattr(parquet_mod.pq, "read_table", boom)

    mf = MemFrame(
        connection_type="local",
        connection_params={"db_path": ":memory:"},
    renderer="pandas")
    asyncio.run(mf.aconnect())
    try:
        ctx = mf.upload_parquet(path)
        assert ctx.head(n=10)["a"].tolist() == [0, 1, 2, 3, 4]
    finally:
        asyncio.run(mf.aclose())
