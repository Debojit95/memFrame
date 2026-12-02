"""Smoke-test the reproducible index benchmark harness."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_benchmark_script_runs():
    result = subprocess.run(
        [
            sys.executable,
            "scripts/bench_indexes.py",
            "--backend",
            "duckdb",
            "--check-only",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, result.stderr
    assert "warning:" not in result.stderr
    assert "ART point lookup" in result.stdout
    assert "ordered vs shuffled range" in result.stdout
