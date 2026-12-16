"""Reproducible index benchmarks for the memFrame documentation.

Usage:
    python scripts/bench_indexes.py --backend duckdb
    python scripts/bench_indexes.py --backend postgres --rows 500000 --runs 5
    python scripts/bench_indexes.py --backend clickhouse
    python scripts/bench_indexes.py --backend all --rows 500000 --runs 3

The script prints a markdown table (and JSON with ``--json``). It is an
internal SQL-level benchmark harness; the user-facing
``docs/api/index-benefits.md`` walkthrough uses memFrame APIs only.

PostgreSQL and ClickHouse connection settings are read from ``.env.test``
(``POSTGRES_DB_PARAMS`` / ``CLICKHOUSE_DB_PARAMS``). DuckDB runs in memory.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from memframe import MemFrame


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------
def load_env_file(path: Path = Path(".env.test")) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def make_frame(rows: int, ordered_ts: bool = True, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ids = np.arange(rows)
    timestamps = pd.Timestamp("2024-01-01") + pd.to_timedelta(
        np.arange(rows) * 60, unit="s"
    )
    if not ordered_ts:
        timestamps = timestamps.to_series().sample(frac=1, random_state=seed).to_numpy()
    return pd.DataFrame(
        {
            "id": ids,
            "grp": rng.integers(0, 1000, rows),
            "ts": timestamps,
            "user_id": ids % 100_000,
            "email": [f"user{i % 50_000}@example.com" for i in range(rows)],
            "msg": np.where(
                np.arange(rows) % 100_000 == 0, "needle in haystack", "ordinary row"
            ),
        }
    )


async def table_of(ctx) -> Tuple[str, str]:
    table, schema = await ctx._get_active_context()
    return table, schema


async def checksum(backend, qualified: str) -> Tuple[int, int]:
    rows = await backend.fetch(
        f"SELECT count(*) AS n, COALESCE(sum(id), 0) AS s FROM {qualified}"
    )
    return int(rows[0][0]), int(rows[0][1])


# --8<-- [start:time_sql]
async def time_sql(
    backend, sql: str, runs: int, params: Tuple[Any, ...] = ()
) -> float:
    await backend.fetch(sql, *params)  # warm-up
    samples = []
    for _ in range(max(1, runs)):
        started = time.perf_counter()
        await backend.fetch(sql, *params)
        samples.append((time.perf_counter() - started) * 1000)
    return statistics.median(samples)
# --8<-- [end:time_sql]


def ms(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.2f} ms"


def speedup(before: Optional[float], after: Optional[float]) -> str:
    if not before or not after:
        return "n/a"
    return f"{before / after:.1f}x"


# ---------------------------------------------------------------------------
# Plan / statistics evidence
# ---------------------------------------------------------------------------
async def pg_plan(backend, sql: str) -> str:
    raw = await backend.fetchval(f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}")
    node = json.loads(raw)[0]["Plan"]

    def describe(plan: Dict[str, Any]) -> str:
        kind = plan.get("Node Type", "?")
        children = plan.get("Plans") or []
        if kind in {"Limit", "Gather", "Gather Merge"} and children:
            return describe(children[0])
        if kind == "Sort":
            return "Sort"
        index = plan.get("Index Name")
        return f"{kind} ({index})" if index else kind

    return describe(node)


async def duckdb_plan(backend, sql: str) -> str:
    rows = await backend.fetch(f"EXPLAIN {sql}")
    text = "\n".join(str(row[1]) if len(row) > 1 else str(row[0]) for row in rows)
    if "INDEX_SCAN" in text:
        return "INDEX_SCAN"
    if "SEQ_SCAN" in text:
        return "SEQ_SCAN"
    return "other"


async def ch_stats(backend, sql: str, runs: int) -> Tuple[float, Optional[int], Optional[int]]:
    marker = f"bench_{uuid.uuid4().hex[:8]}"
    marked = sql.replace("SELECT", f"SELECT /* {marker} */", 1)
    elapsed = await time_sql(backend, marked, runs)
    try:
        await backend.execute("SYSTEM FLUSH LOGS")
        rows = await backend.fetch(
            "SELECT max(read_rows), max(read_bytes) FROM system.query_log "
            "WHERE type = 'QueryFinish' AND query LIKE ?",
            f"%{marker}%",
        )
    except Exception:
        rows = []
    if not rows or rows[0][0] is None:
        return elapsed, None, None
    return elapsed, int(rows[0][0] or 0), int(rows[0][1] or 0)


async def ch_plan(backend, sql: str) -> str:
    try:
        rows = await backend.fetch(f"EXPLAIN indexes = 1 {sql}")
        text = "\n".join(str(row[0]) for row in rows)
        return "skip-index" if "Skip" in text else "scan"
    except Exception:
        return "n/a"


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
async def bench_duckdb(rows: int, runs: int) -> List[Dict[str, Any]]:
    mf = MemFrame(
        connection_type="local", connection_params={"db_path": ":memory:"}
    )
    await mf.aconnect()
    results: List[Dict[str, Any]] = []
    try:
        ctx = await mf.aupload_df(make_frame(rows), filename="bench_duckdb")
        table, schema = await table_of(ctx)
        backend = mf._backend
        qualified = backend.qualify_table(schema, table)
        expected = await checksum(backend, qualified)

        # --8<-- [start:duckdb_case]
        point_sql = f"SELECT * FROM {qualified} WHERE id = 12345"
        before = await time_sql(backend, point_sql, runs)
        before_plan = await duckdb_plan(backend, point_sql)
        await ctx.acreate_index(columns=["id"], name="bench_duckdb_id")
        after = await time_sql(backend, point_sql, runs)
        after_plan = await duckdb_plan(backend, point_sql)
        results.append(
            {
                "backend": "duckdb",
                "case": "ART point lookup",
                "before_ms": before,
                "after_ms": after,
                "before_plan": before_plan,
                "after_plan": after_plan,
            }
        )

        sort_sql = f"SELECT * FROM {qualified} ORDER BY ts DESC LIMIT 10"
        before = await time_sql(backend, sort_sql, runs)
        await ctx.acreate_index(columns=["ts"], name="bench_duckdb_ts")
        after = await time_sql(backend, sort_sql, runs)
        results.append(
            {
                "backend": "duckdb",
                "case": "ART + ORDER BY",
                "before_ms": before,
                "after_ms": after,
                "before_plan": "SEQ_SCAN + SORT",
                "after_plan": "SEQ_SCAN + SORT",
            }
        )

        started = time.perf_counter()
        await ctx.acreate_index(columns=["email"], name="bench_duckdb_email")
        build_ms = (time.perf_counter() - started) * 1000
        results.append(
            {
                "backend": "duckdb",
                "case": "ART build cost",
                "before_ms": 0.0,
                "after_ms": build_ms,
                "before_plan": "-",
                "after_plan": "CREATE INDEX",
            }
        )

        # Zonemaps: ordering changes how many row groups a range scan skips.
        shuffled = await mf.aupload_df(
            make_frame(rows, ordered_ts=False, seed=11), filename="bench_duckdb_shuffled"
        )
        shuffled_table, shuffled_schema = await table_of(shuffled)
        shuffled_q = backend.qualify_table(shuffled_schema, shuffled_table)
        range_sql = (
            f"SELECT count(*) FROM {shuffled_q} "
            "WHERE ts >= TIMESTAMP '2024-01-15 00:00:00' "
            "AND ts < TIMESTAMP '2024-01-16 00:00:00'"
        )
        shuffled_ms = await time_sql(backend, range_sql, runs)
        ordered_q = qualified
        ordered_sql = range_sql.replace(shuffled_q, ordered_q)
        ordered_ms = await time_sql(backend, ordered_sql, runs)
        results.append(
            {
                "backend": "duckdb",
                "case": "ordered vs shuffled range",
                "before_ms": shuffled_ms,
                "after_ms": ordered_ms,
                "before_plan": "shuffled zonemaps",
                "after_plan": "ordered zonemaps",
            }
        )
        # --8<-- [end:duckdb_case]
        if await checksum(backend, qualified) != expected:
            raise RuntimeError("duckdb checksum changed during the benchmark")
    finally:
        await mf.aclose()
    return results


async def bench_postgres(rows: int, runs: int) -> List[Dict[str, Any]]:
    params = json.loads(os.environ["POSTGRES_DB_PARAMS"])
    mf = MemFrame(connection_type="remote", connection_params=params)
    await mf.aconnect()
    results: List[Dict[str, Any]] = []
    try:
        ctx = await mf.aupload_df(make_frame(rows), filename="bench_postgres")
        table, schema = await table_of(ctx)
        backend = mf._backend
        qualified = backend.qualify_table(schema, table)
        await backend.execute(f"ANALYZE {qualified}")
        expected = await checksum(backend, qualified)

        # --8<-- [start:pg_cases]
        cases = [
            (
                "btree point lookup",
                f"SELECT * FROM {qualified} WHERE id = 12345",
                {"columns": ["id"]},
            ),
            (
                "btree range + equality",
                f"SELECT * FROM {qualified} WHERE grp = 42 "
                "AND ts >= TIMESTAMP '2024-02-01 00:00:00'",
                {"columns": ["grp", "ts"]},
            ),
            (
                "btree ORDER BY + LIMIT",
                f"SELECT * FROM {qualified} ORDER BY ts DESC LIMIT 10",
                {"columns": ["ts"]},
            ),
            (
                "expression index",
                f"SELECT * FROM {qualified} "
                "WHERE lower(email) = 'user42@example.com'",
                {"expression": "lower(email)"},
            ),
        ]

        for label, sql, options in cases:
            name = f"bench_pg_{uuid.uuid4().hex[:8]}"
            before = await time_sql(backend, sql, runs)
            before_plan = await pg_plan(backend, sql)
            await ctx.acreate_index(name=name, **options)
            await backend.execute(f"ANALYZE {qualified}")
            after = await time_sql(backend, sql, runs)
            after_plan = await pg_plan(backend, sql)
            await ctx.adrop_index(name)
            results.append(
                {
                    "backend": "postgres",
                    "case": label,
                    "before_ms": before,
                    "after_ms": after,
                    "before_plan": before_plan,
                    "after_plan": after_plan,
                }
            )
        # --8<-- [end:pg_cases]
        if await checksum(backend, qualified) != expected:
            raise RuntimeError("postgres checksum changed during the benchmark")
    finally:
        await mf.aclose()
    return results


async def bench_clickhouse(rows: int, runs: int) -> List[Dict[str, Any]]:
    params = json.loads(os.environ["CLICKHOUSE_DB_PARAMS"])
    mf = MemFrame(connection_type="remote", connection_params=params)
    await mf.aconnect()
    results: List[Dict[str, Any]] = []
    try:
        ctx = await mf.aupload_df(make_frame(rows), filename="bench_clickhouse")
        table, schema = await table_of(ctx)
        backend = mf._backend
        qualified = backend.qualify_table(schema, table)
        expected = await checksum(backend, qualified)

        # --8<-- [start:ch_cases]
        cases = [
            (
                "bloom_filter equality",
                f"SELECT * FROM {qualified} WHERE user_id = 42424",
                {"columns": ["user_id"], "index_type": "bloom_filter",
                 "granularity": 4},
            ),
            (
                "tokenbf_v1 token search",
                f"SELECT * FROM {qualified} "
                "WHERE hasToken(assumeNotNull(msg), 'needle')",
                {
                    "expression": "assumeNotNull(msg)",
                    "index_type": "tokenbf_v1(10240, 3, 0)",
                },
            ),
        ]

        for label, sql, options in cases:
            name = f"bench_ch_{uuid.uuid4().hex[:8]}"
            try:
                before_ms, before_rows, before_bytes = await ch_stats(
                    backend, sql, runs
                )
                before_plan = await ch_plan(backend, sql)
                await ctx.acreate_index(name=name, **options)
                after_ms, after_rows, after_bytes = await ch_stats(backend, sql, runs)
                after_plan = await ch_plan(backend, sql)
                await ctx.adrop_index(name)
                results.append(
                    {
                        "backend": "clickhouse",
                        "case": label,
                        "before_ms": before_ms,
                        "after_ms": after_ms,
                        "before_plan": before_plan,
                        "after_plan": after_plan,
                        "before_read_rows": before_rows,
                        "after_read_rows": after_rows,
                        "before_read_bytes": before_bytes,
                        "after_read_bytes": after_bytes,
                    }
                )
            except Exception as exc:
                try:
                    await ctx.adrop_index(name)
                except Exception:
                    pass
                results.append(
                    {
                        "backend": "clickhouse",
                        "case": label,
                        "error": str(exc),
                    }
                )

        # Physical ordering: rebuild the same table with ORDER BY user_id.
        point_sql = f"SELECT * FROM {qualified} WHERE user_id = 42424"
        tuple_ms, tuple_rows, _ = await ch_stats(backend, point_sql, runs)
        await ctx.aset_order_by(columns=["user_id"], dry_run=False, verify="count")
        ordered_ms, ordered_rows, _ = await ch_stats(backend, point_sql, runs)
        results.append(
            {
                "backend": "clickhouse",
                "case": "ORDER BY key vs tuple()",
                "before_ms": tuple_ms,
                "after_ms": ordered_ms,
                "before_plan": "ORDER BY tuple()",
                "after_plan": "ORDER BY user_id",
                "before_read_rows": tuple_rows,
                "after_read_rows": ordered_rows,
            }
        )
        # --8<-- [end:ch_cases]
        if await checksum(backend, qualified) != expected:
            raise RuntimeError("clickhouse checksum changed during the benchmark")
    finally:
        await mf.aclose()
    return results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def print_markdown(results: List[Dict[str, Any]]) -> None:
    print("| Backend | Case | Before | After | Speedup | Evidence |")
    print("| --- | --- | --- | --- | --- | --- |")
    for row in results:
        if row.get("error"):
            print(
                f"| {row['backend']} | {row['case']} | — | — | — | "
                f"skipped: {row['error'][:80]} |"
            )
            continue
        evidence = f"{row.get('before_plan')} -> {row.get('after_plan')}"
        before = ms(row.get("before_ms"))
        after = ms(row.get("after_ms"))
        if row.get("before_read_rows") is not None:
            before += f" / {row['before_read_rows']:,} rows"
        if row.get("after_read_rows") is not None:
            after += f" / {row['after_read_rows']:,} rows"
        print(
            f"| {row['backend']} | {row['case']} | {before} | {after} | "
            f"{speedup(row.get('before_ms'), row.get('after_ms'))} | {evidence} |"
        )


async def main_async(args: argparse.Namespace) -> int:
    load_env_file()
    backends = (
        ["duckdb", "postgres", "clickhouse"]
        if args.backend == "all"
        else [args.backend]
    )
    results: List[Dict[str, Any]] = []
    failures: List[str] = []
    for backend in backends:
        try:
            if backend == "duckdb":
                results.extend(await bench_duckdb(args.rows, args.runs))
            elif backend == "postgres":
                results.extend(await bench_postgres(args.rows, args.runs))
            else:
                results.extend(await bench_clickhouse(args.rows, args.runs))
        except Exception as exc:
            failures.append(f"{backend}: {exc}")
            print(f"warning: {backend} benchmark failed: {exc}", file=sys.stderr)

    if args.json:
        print(json.dumps(results, indent=2, default=str))
    else:
        print_markdown(results)

    if failures and args.strict:
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=["duckdb", "postgres", "clickhouse", "all"],
        default="duckdb",
    )
    parser.add_argument("--rows", type=int, default=500_000)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--json", action="store_true", help="Print JSON, not markdown")
    parser.add_argument(
        "--strict", action="store_true", help="Exit non-zero if a backend fails"
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Run a tiny correctness pass and exit (used by tests)",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.check_only:
        args.rows = min(args.rows, 20_000)
        args.runs = 1
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
