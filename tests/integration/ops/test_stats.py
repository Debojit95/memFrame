if __name__ == "__main__":
    from _bootstrap import direct

    direct(__file__)

# tests/test_stats.py

import os
import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import numpy as np
import pytest

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from src.memframe.client import MemFrame
from tests.db_test_utils import default_duckdb_test_path

# ----------------------------------------------------------------------
# Backend configuration - set environment variables for remote databases
# ----------------------------------------------------------------------
LOCAL_DB = "local"
REMOTE_DB = "remote"
DUCKDB_BACKEND = "duckdb"
POSTGRES_BACKEND = "postgres"
CLICKHOUSE_BACKEND = "clickhouse"

BACKEND_PARAMS = {
    LOCAL_DB: {"connection_type": "local", "params": {}},
    REMOTE_DB: {
        "connection_type": "remote",
        "params": {
            "backend": "postgres",
            "host": os.getenv("PGHOST", "localhost"),
            "port": int(os.getenv("PGPORT", 5432)),
            "user": os.getenv("PGUSER", "postgres"),
            "password": os.getenv("PGPASSWORD", "postgres"),
            "database": os.getenv("PGDATABASE", "memframe_test"),
        },
    },
}

BACKEND_ALIASES = {
    LOCAL_DB: DUCKDB_BACKEND,
    REMOTE_DB: POSTGRES_BACKEND,
    DUCKDB_BACKEND: DUCKDB_BACKEND,
    POSTGRES_BACKEND: POSTGRES_BACKEND,
    CLICKHOUSE_BACKEND: CLICKHOUSE_BACKEND,
}

# Choose which backends to run when the CLI does not provide --db-backend.
TEST_BACKENDS = [
    backend.strip()
    for backend in os.getenv("MEMFRAME_TEST_BACKENDS", "local").split(",")
    if backend.strip()
]
RESULT_DIR = Path(__file__).resolve().parent / "result"


def _usage_error(message: str) -> pytest.UsageError:
    return pytest.UsageError(f"Invalid stats DB configuration: {message}")


def _parse_connection_params(raw_params: str) -> Dict[str, Any]:
    if not raw_params:
        return {}
    try:
        params = json.loads(raw_params)
    except json.JSONDecodeError as exc:
        raise _usage_error(f"--db-params must be valid JSON: {exc}") from exc
    if not isinstance(params, dict):
        raise _usage_error("--db-params must be a JSON object")
    return params


def _normalize_backend_name(backend_name: str) -> str:
    normalized = str(backend_name).strip().lower()
    if normalized not in BACKEND_ALIASES:
        allowed = ", ".join(sorted(BACKEND_ALIASES))
        raise _usage_error(f"unknown backend '{backend_name}'. Use one of: {allowed}")
    return BACKEND_ALIASES[normalized]


def _infer_backend_from_params(params: Dict[str, Any]) -> str:
    backend = params.get("backend")
    if backend is not None:
        return _normalize_backend_name(str(backend))
    if "db_path" in params:
        return DUCKDB_BACKEND
    raise _usage_error("--db-params was provided without --db-backend")


def _validate_port(value: Any) -> int:
    try:
        port = int(value)
    except (TypeError, ValueError) as exc:
        raise _usage_error("Postgres param 'port' must be an integer") from exc
    if port < 1 or port > 65535:
        raise _usage_error("Postgres param 'port' must be between 1 and 65535")
    return port


def _validate_duckdb_params(params: Dict[str, Any]) -> Dict[str, Any]:
    allowed = {"db_path"}
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise _usage_error(f"DuckDB does not accept params: {', '.join(unknown)}")

    db_path = params.get("db_path", default_duckdb_test_path("integration"))
    if not isinstance(db_path, str) or not db_path.strip():
        raise _usage_error("DuckDB param 'db_path' must be a non-empty string")
    return {"db_path": db_path}


def _validate_postgres_params(params: Dict[str, Any]) -> Dict[str, Any]:
    allowed = {"backend", "host", "port", "user", "password", "database"}
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise _usage_error(f"Postgres does not accept params: {', '.join(unknown)}")

    merged = dict(BACKEND_PARAMS[REMOTE_DB]["params"])
    merged.update(params)
    merged["backend"] = POSTGRES_BACKEND

    for key in ("host", "user", "database"):
        value = merged.get(key)
        if not isinstance(value, str) or not value.strip():
            raise _usage_error(f"Postgres param '{key}' must be a non-empty string")
    password = merged.get("password")
    if not isinstance(password, str):
        raise _usage_error("Postgres param 'password' must be a string")
    merged["port"] = _validate_port(merged.get("port", 5432))
    return merged


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _validate_clickhouse_params(params: Dict[str, Any]) -> Dict[str, Any]:
    allowed = {"backend", "host", "port", "user", "password", "database", "secure", "timeout"}
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise _usage_error(f"ClickHouse does not accept params: {', '.join(unknown)}")

    merged: Dict[str, Any] = {
        "backend": CLICKHOUSE_BACKEND,
        "host": os.getenv("CLICKHOUSE_HOST", "localhost"),
        "port": os.getenv("CLICKHOUSE_PORT", 8123),
        "user": os.getenv("CLICKHOUSE_USER", "default"),
        "password": os.getenv("CLICKHOUSE_PASSWORD", ""),
        "secure": _env_bool("CLICKHOUSE_SECURE", False),
    }
    if os.getenv("CLICKHOUSE_DATABASE"):
        merged["database"] = os.getenv("CLICKHOUSE_DATABASE")
    if os.getenv("CLICKHOUSE_TIMEOUT"):
        merged["timeout"] = os.getenv("CLICKHOUSE_TIMEOUT")
    merged.update(params)
    merged["backend"] = CLICKHOUSE_BACKEND

    for key in ("host", "user"):
        value = merged.get(key)
        if not isinstance(value, str) or not value.strip():
            raise _usage_error(f"ClickHouse param '{key}' must be a non-empty string")
    password = merged.get("password")
    if not isinstance(password, str):
        raise _usage_error("ClickHouse param 'password' must be a string")
    database = merged.get("database")
    if database is not None and (not isinstance(database, str) or not database.strip()):
        raise _usage_error("ClickHouse param 'database' must be a non-empty string")
    secure = merged.get("secure", False)
    if isinstance(secure, str):
        secure = secure.strip().lower() in {"1", "true", "yes", "on"}
    if not isinstance(secure, bool):
        raise _usage_error("ClickHouse param 'secure' must be a boolean")
    merged["secure"] = secure
    if "timeout" in merged:
        try:
            merged["timeout"] = float(merged["timeout"])
        except (TypeError, ValueError) as exc:
            raise _usage_error("ClickHouse param 'timeout' must be a number") from exc
    merged["port"] = _validate_port(merged.get("port", 8123))
    return merged


def _build_backend_config(backend_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
    backend = _normalize_backend_name(backend_name)
    if backend == DUCKDB_BACKEND:
        return {
            "backend": DUCKDB_BACKEND,
            "connection_type": "local",
            "params": _validate_duckdb_params(params),
        }
    if backend == POSTGRES_BACKEND:
        return {
            "backend": POSTGRES_BACKEND,
            "connection_type": "remote",
            "params": _validate_postgres_params(params),
        }
    return {
        "backend": CLICKHOUSE_BACKEND,
        "connection_type": "remote",
        "params": _validate_clickhouse_params(params),
    }


def _selected_backend_configs(config) -> List[Dict[str, Any]]:
    raw_params = config.getoption("--db-params")
    params = _parse_connection_params(raw_params)
    cli_backend = config.getoption("--db-backend")

    if cli_backend:
        return [_build_backend_config(cli_backend, params)]
    if raw_params:
        return [_build_backend_config(_infer_backend_from_params(params), params)]
    return [_build_backend_config(backend_name, {}) for backend_name in TEST_BACKENDS]


def pytest_generate_tests(metafunc):
    if "backend_config" in metafunc.fixturenames:
        configs = _selected_backend_configs(metafunc.config)
        ids = [config["backend"] for config in configs]
        metafunc.parametrize("backend_config", configs, ids=ids, indirect=True)


# ----------------------------------------------------------------------
# Test data
# ----------------------------------------------------------------------
@pytest.fixture(scope="function")
def sample_df() -> pd.DataFrame:
    """DataFrame with numeric, categorical, and datetime columns, including NaNs."""
    dates = pd.date_range("2025-01-01", periods=5, freq="D")
    return pd.DataFrame({
        "score": [85.5, 92.3, 78.9, None, 88.0],
        "salary": [50000, 60000, 55000, None, 70000],
        "category": ["A", "B", "A", "C", "B"],
        "category2": ["X", "Y", "X", "Z", "Y"],
        "date": dates,
        "active": [True, False, True, None, False],
        "count_all": [1, 2, 3, 4, 5],  # non-null for testing count
    })

# ----------------------------------------------------------------------
# Backend fixtures
# ----------------------------------------------------------------------
@pytest.fixture(scope="function")
def backend_config(request) -> Dict[str, Any]:
    """Return the connection configuration for the current test."""
    config = getattr(request, "param", None)
    if config is None:
        config = _selected_backend_configs(request.config)[0]
    return {
        "backend": config["backend"],
        "connection_type": config["connection_type"],
        "params": dict(config.get("params", {})),
    }

@pytest.fixture(scope="function")
def connected_memframe(backend_config) -> MemFrame:
    """Create a MemFrame connected to the desired backend."""
    mf = MemFrame(
        connection_type=backend_config["connection_type"],
        connection_params=backend_config.get("params", {}),
    renderer="pandas")
    asyncio.run(mf.aconnect())
    try:
        yield mf
    finally:
        asyncio.run(mf.aclose())

@pytest.fixture(scope="function")
def uploaded_ctx(connected_memframe, sample_df) -> Any:
    """Upload the sample DataFrame and return a ContextManager."""
    return connected_memframe.upload_df(sample_df, filename="stats_dataset")

# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def get_result_value(result: Any) -> Any:
    """Extract the actual scalar/list/DataFrame from a library result dict."""
    if isinstance(result, dict):
        if result.get("is_error"):
            raise AssertionError(result.get("error_message") or f"Operation failed: {result}")
        if "result" in result:
            return get_result_value(result)
        if "value" in result:
            return result["value"]
        if "data" in result:
            return result["data"]
        return result
    return result

def get_result_df(result: Any) -> pd.DataFrame:
    """Extract DataFrame from result."""
    if isinstance(result, pd.DataFrame):
        return result
    if hasattr(result, "full_table"):
        return get_result_df(result.full_table())
    if hasattr(result, "to_pandas"):
        return result.to_pandas()
    if hasattr(result, "collect"):
        collected = result.collect()
        if isinstance(collected, pd.DataFrame):
            return collected
    if isinstance(result, dict):
        if result.get("is_error"):
            raise AssertionError(result.get("error_message") or f"Operation failed: {result}")
        for key in ("result", "data", "current_state"):
            if key in result:
                inner = result[key]
                if isinstance(inner, pd.DataFrame):
                    return inner
                if hasattr(inner, "to_pandas"):
                    return inner.to_pandas()
                if isinstance(inner, dict):
                    for inner_key in ("result", "data"):
                        nested = inner.get(inner_key)
                        if isinstance(nested, pd.DataFrame):
                            return nested
                        if hasattr(nested, "to_pandas"):
                            return nested.to_pandas()
        raise AssertionError(f"Cannot extract DataFrame from dict: {list(result.keys())}")
    raise AssertionError(f"Cannot extract DataFrame from type {type(result)}: {result}")

def normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    helper_cols = [c for c in out.columns if str(c).startswith("__")]
    if helper_cols:
        out = out.drop(columns=helper_cols)
    return out.reset_index(drop=True)

# ----------------------------------------------------------------------
# PDF helpers
# ----------------------------------------------------------------------
def _empty_pdf_df(message: str) -> pd.DataFrame:
    return pd.DataFrame({"info": [message]})


def _coerce_pdf_df(value: Any, empty_message: str) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value
    if isinstance(value, pd.Series):
        name = value.name if value.name is not None else "value"
        return value.rename(name).to_frame().reset_index(drop=True)
    if isinstance(value, dict):
        if isinstance(value.get("result"), pd.DataFrame):
            return value["result"]
        if isinstance(value.get("data"), pd.DataFrame):
            return value["data"]
        if value.get("is_error"):
            return pd.DataFrame({
                "is_error": [value.get("is_error")],
                "error_message": [value.get("error_message", "")],
            })
        try:
            return pd.DataFrame(value)
        except ValueError:
            return pd.DataFrame([value])
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return pd.DataFrame({"Result": list(value)})
    if value is None:
        return _empty_pdf_df(empty_message)
    return pd.DataFrame({"Result": [value]})


def _prepare_pdf_df(df: pd.DataFrame) -> pd.DataFrame:
    pdf_df = _coerce_pdf_df(df, "No data available").copy()
    for col in pdf_df.columns:
        if pd.api.types.is_datetime64_any_dtype(pdf_df[col]):
            pdf_df[col] = pdf_df[col].astype(str)
    return pdf_df

def render_df_to_pdf_page(
    pdf,
    title,
    method_call,
    original_df,
    memframe_df,
    pandas_df,
    backend,
    status="PASSED",
    error_message="",
    pandas_call="",
):
    sections = [
        ("Original", original_df.head(10)),
        ("MemFrame Result", memframe_df.head(10)),
        ("Pandas Result", pandas_df.head(10)),
    ]
    fig_height = max(8, 2 + sum(max(2, len(df) + 2) for _, df in sections) * 0.4)
    fig, axes = plt.subplots(3, 1, figsize=(16, fig_height))
    fig.suptitle(f"{title}  [{backend}]  {status}", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.965, f"Call: {method_call}", fontsize=10, family="monospace")
    if pandas_call:
        fig.text(0.01, 0.94, f"Pandas: {pandas_call}", fontsize=10, family="monospace")
    if error_message:
        fig.text(0.01, 0.915, f"Failure: {error_message}", fontsize=9, color="crimson")
    for ax, (label, df) in zip(axes, sections):
        ax.axis("off")
        ax.set_title(label, fontsize=10, loc="left")
        if df.empty:
            ax.text(0.01, 0.5, "(empty)", fontsize=9, transform=ax.transAxes)
            continue
        table = ax.table(cellText=df.values, colLabels=df.columns, cellLoc="center", loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1.1, 1.2)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    pdf.savefig(fig)
    plt.close(fig)

# ----------------------------------------------------------------------
# Test class
# ----------------------------------------------------------------------
class TestStatsOperations:
    _save_to_file = False
    _saved_results = []

    @pytest.fixture(scope="class", autouse=True)
    def setup_class(self, request, save_to_file):
        cls = request.cls
        cls._save_to_file = save_to_file
        cls._saved_results = []
        yield
        if cls._save_to_file and cls._saved_results:
            RESULT_DIR.mkdir(parents=True, exist_ok=True)
            pdf_path = RESULT_DIR / f"test_stats_report_{request.node.name}.pdf"
            with PdfPages(pdf_path) as pdf:
                for result in cls._saved_results:
                    render_df_to_pdf_page(
                        pdf,
                        result["test_name"],
                        result["method_call"],
                        result["original_df"],
                        result["memframe_result"],
                        result["pandas_result"],
                        result["backend"],
                        result.get("status", "PASSED"),
                        result.get("error_message", ""),
                        result.get("pandas_call", ""),
                    )
            print(f"\n\nTest report saved to: {pdf_path}\n")

    @pytest.fixture(autouse=True)
    def _capture_failed_pdf_result(self, request):
        self._current_pdf_records = []
        yield
        report = getattr(request.node, "rep_call", None)
        if report is not None and report.failed:
            error_message = self._format_report_failure(report)
            self._mark_current_pdf_records("FAILED", error_message)
            if self._save_to_file and not self._current_pdf_records:
                self._record_failure_from_report(request, error_message)
        else:
            self._mark_current_pdf_records("PASSED", "")
        self._current_pdf_records = []

    def _mark_current_pdf_records(self, status: str, error_message: str) -> None:
        for result in getattr(self, "_current_pdf_records", []):
            result["status"] = status
            result["error_message"] = error_message

    def _format_report_failure(self, report) -> str:
        lines = str(report.longrepr).splitlines()
        if not lines:
            return "Test failed"
        return lines[-1][:500]

    def _record_failure_from_report(self, request, error_message: str) -> None:
        frame_locals = getattr(request.node, "_stats_failure_locals", None)
        if frame_locals is None:
            frame_locals = getattr(request.node, "_failure_locals", {})

        original_df = _coerce_pdf_df(
            frame_locals.get("sample_df"),
            "sample_df was not available when this test failed",
        )

        memframe_value = None
        for name in ("res_df", "value", "actual", "actual_map", "counts", "result", "original"):
            if name in frame_locals:
                memframe_value = frame_locals[name]
                break
        memframe_df = _coerce_pdf_df(
            memframe_value,
            "No MemFrame result was available when this test failed",
        )

        pandas_value = None
        for name in (
            "expected",
            "expected_map",
            "expected_indices",
            "expected_vals",
            "expected_samp",
            "expected_pop",
            "expected_days",
            "sample_df",
        ):
            if name in frame_locals:
                pandas_value = frame_locals[name]
                break
        pandas_df = _coerce_pdf_df(
            pandas_value,
            "No pandas expected result was available when this test failed",
        )

        backend_config = frame_locals.get("backend_config") or {}
        self._record_result(
            test_name=request.node.name,
            method_call=request.node.name,
            original_df=original_df,
            memframe_result=memframe_df,
            pandas_result=pandas_df,
            backend=backend_config.get("connection_type", "unknown"),
            status="FAILED",
            error_message=error_message,
        )

    def _record_result(
        self,
        test_name,
        method_call,
        original_df,
        memframe_result,
        pandas_result,
        backend,
        status="PENDING",
        error_message="",
        pandas_call="",
    ):
        if self._save_to_file:
            result = {
                "test_name": test_name,
                "method_call": method_call,
                "original_df": _prepare_pdf_df(_coerce_pdf_df(original_df, "No original data")),
                "memframe_result": _prepare_pdf_df(_coerce_pdf_df(memframe_result, "No MemFrame result")),
                "pandas_result": _prepare_pdf_df(_coerce_pdf_df(pandas_result, "No pandas result")),
                "backend": backend,
                "status": status,
                "error_message": error_message,
                "pandas_call": pandas_call,
            }
            self._saved_results.append(result)
            current_records = getattr(self, "_current_pdf_records", None)
            if status == "PENDING" and current_records is not None:
                current_records.append(result)

    # ------------------------------------------------------------------
    # Basic statistics (count, min, max, mode, unique, nunique, value_counts)
    # ------------------------------------------------------------------
    def test_count(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.count("score")
        value = get_result_value(result)
        expected = sample_df["score"].count()
        assert value == expected
        self._record_result("count", 'count("score")', sample_df, value, expected, backend_config["connection_type"], pandas_call='df["score"].count()')

    def test_min(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.min("score")
        value = get_result_value(result)
        expected = sample_df["score"].min()
        assert value == pytest.approx(expected)
        self._record_result("min", 'min("score")', sample_df, value, expected, backend_config["connection_type"], pandas_call='df["score"].min()')

    def test_max(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.max("score")
        value = get_result_value(result)
        expected = sample_df["score"].max()
        assert value == pytest.approx(expected)
        self._record_result("max", 'max("score")', sample_df, value, expected, backend_config["connection_type"], pandas_call='df["score"].max()')

    def test_mode(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.mode("category", top_n=2)
        value = get_result_value(result)
        expected = sample_df["category"].mode().head(2).tolist()
        actual = value if isinstance(value, list) else [item[0] if isinstance(item, tuple) else item for item in value]
        assert sorted(actual) == sorted(expected)
        self._record_result("mode", 'mode("category", top_n=2)', sample_df, actual, expected, backend_config["connection_type"], pandas_call='df["category"].mode().head(2).tolist()')

    def test_unique(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.unique("category")
        value = get_result_value(result)
        expected = sample_df["category"].unique().tolist()
        assert sorted(value) == sorted(expected)
        self._record_result("unique", 'unique("category")', sample_df, value, expected, backend_config["connection_type"], pandas_call='df["category"].unique().tolist()')

    def test_nunique(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.nunique("category")
        value = get_result_value(result)
        expected = sample_df["category"].nunique()
        assert value == expected
        self._record_result("nunique", 'nunique("category")', sample_df, value, expected, backend_config["connection_type"], pandas_call='df["category"].nunique()')

    def test_value_counts(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.value_counts("category", top_n=10)
        value = get_result_value(result)
        if isinstance(value, list):
            counts = {k: v for k, v in value}
        elif isinstance(value, dict):
            counts = value
        else:
            raise ValueError("Unexpected format")
        expected = sample_df["category"].value_counts().to_dict()
        assert counts == expected
        self._record_result("value_counts", 'value_counts("category")', sample_df, counts, expected, backend_config["connection_type"], pandas_call='df["category"].value_counts().to_dict()')

    def test_value_counts_no_column(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.value_counts()
        value = get_result_value(result)
        assert isinstance(value, dict)
        for col in ("category", "category2", "score"):
            assert col in value
            expected = sample_df[col].value_counts().to_dict()
            assert value[col] == expected
        self._record_result("value_counts_no_column", 'value_counts()', sample_df, value, "per-column dicts", backend_config["connection_type"], pandas_call='{c: df[c].value_counts().to_dict() for c in df.columns}')

    # ------------------------------------------------------------------
    # Mean, median
    # ------------------------------------------------------------------
    def test_mean(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.mean("score")
        value = get_result_value(result)
        expected = sample_df["score"].mean()
        assert value == pytest.approx(expected, rel=1e-5)
        self._record_result("mean", 'mean("score")', sample_df, value, expected, backend_config["connection_type"], pandas_call='df["score"].mean()')

    def test_median(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.median("score")
        value = get_result_value(result)
        expected = sample_df["score"].median()
        assert value == pytest.approx(expected)
        self._record_result("median", 'median("score")', sample_df, value, expected, backend_config["connection_type"], pandas_call='df["score"].median()')

    # ------------------------------------------------------------------
    # Sum, std, var, sem, mad, iqr, range
    # ------------------------------------------------------------------
    def test_sum(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.sum("score")
        value = get_result_value(result)
        expected = sample_df["score"].sum()
        assert value == pytest.approx(expected)
        self._record_result("sum", 'sum("score")', sample_df, value, expected, backend_config["connection_type"], pandas_call='df["score"].sum()')

    def test_std(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.std("score")
        value = get_result_value(result)
        expected_pop = sample_df["score"].std(ddof=0)
        expected_samp = sample_df["score"].std(ddof=1)
        if abs(value - expected_pop) < 0.01:
            assert value == pytest.approx(expected_pop, rel=1e-3)
        else:
            assert value == pytest.approx(expected_samp, rel=1e-3)
        self._record_result("std", 'std("score")', sample_df, value, expected_samp, backend_config["connection_type"], pandas_call='df["score"].std(ddof=1)')

    def test_var(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.var("score")
        value = get_result_value(result)
        expected_pop = sample_df["score"].var(ddof=0)
        expected_samp = sample_df["score"].var(ddof=1)
        if abs(value - expected_pop) < 0.01:
            assert value == pytest.approx(expected_pop, rel=1e-3)
        else:
            assert value == pytest.approx(expected_samp, rel=1e-3)
        self._record_result("var", 'var("score")', sample_df, value, expected_samp, backend_config["connection_type"], pandas_call='df["score"].var(ddof=1)')

    def test_sem(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.sem("score")
        value = get_result_value(result)
        expected = sample_df["score"].sem()
        assert value == pytest.approx(expected, rel=1e-3)
        self._record_result("sem", 'sem("score")', sample_df, value, expected, backend_config["connection_type"], pandas_call='df["score"].sem()')

    def test_mad(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.mad("score")
        value = get_result_value(result)
        expected = (sample_df["score"] - sample_df["score"].mean()).abs().mean()
        assert value == pytest.approx(expected, rel=1e-3)
        self._record_result("mad", 'mad("score")', sample_df, value, expected, backend_config["connection_type"], pandas_call='(df["score"] - df["score"].mean()).abs().mean()')

    def test_iqr(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.iqr("score")
        value = get_result_value(result)
        expected = sample_df["score"].quantile(0.75) - sample_df["score"].quantile(0.25)
        assert value == pytest.approx(expected, rel=1e-3)
        self._record_result("iqr", 'iqr("score")', sample_df, value, expected, backend_config["connection_type"], pandas_call='df["score"].quantile(0.75) - df["score"].quantile(0.25)')

    def test_range(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.range("score")
        value = get_result_value(result)
        expected = sample_df["score"].max() - sample_df["score"].min()
        assert value == pytest.approx(expected)
        self._record_result("range", 'range("score")', sample_df, value, expected, backend_config["connection_type"], pandas_call='df["score"].max() - df["score"].min()')

    # ------------------------------------------------------------------
    # Skew, kurtosis, entropy, quantile, autocorr, coefficient_of_variation
    # ------------------------------------------------------------------
    def test_skew(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.skew("score")
        value = get_result_value(result)
        expected = sample_df["score"].skew()
        assert value == pytest.approx(expected, rel=0.1)
        self._record_result("skew", 'skew("score")', sample_df, value, expected, backend_config["connection_type"], pandas_call='df["score"].skew()')

    def test_kurtosis(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.kurtosis("score")
        value = get_result_value(result)
        expected = sample_df["score"].kurtosis()
        assert value == pytest.approx(expected, rel=0.1)
        self._record_result("kurtosis", 'kurtosis("score")', sample_df, value, expected, backend_config["connection_type"], pandas_call='df["score"].kurtosis()')

    def test_entropy(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.entropy("category")
        value = get_result_value(result)
        counts = sample_df["category"].value_counts(normalize=True)
        expected = -(counts * np.log(counts)).sum()
        assert value == pytest.approx(expected, rel=1e-3)
        self._record_result("entropy", 'entropy("category")', sample_df, value, expected, backend_config["connection_type"], pandas_call='-(counts * np.log(counts)).sum()  # counts = df["category"].value_counts(normalize=True)')

    def test_quantile(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.quantile("score", q=[0.25, 0.5, 0.75])
        value = get_result_value(result)
        expected = sample_df["score"].quantile([0.25, 0.5, 0.75]).tolist()
        if isinstance(value, dict):
            value = list(value.values())
        assert np.allclose(value, expected, rtol=0.01)
        self._record_result("quantile", 'quantile("score", q=[0.25,0.5,0.75])', sample_df, value, expected, backend_config["connection_type"], pandas_call='df["score"].quantile([0.25, 0.5, 0.75]).tolist()')

    def test_autocorr(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.autocorr("score", lag=1)
        value = get_result_value(result)
        expected = sample_df["score"].autocorr(lag=1)
        if pd.isna(expected):
            assert pd.isna(value)
        else:
            assert value == pytest.approx(expected, rel=0.1)
        self._record_result("autocorr", 'autocorr("score", lag=1)', sample_df, value, expected, backend_config["connection_type"], pandas_call='df["score"].autocorr(lag=1)')

    def test_coefficient_of_variation(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.coefficient_of_variation("score")
        value = get_result_value(result)
        expected = sample_df["score"].std(ddof=0) / sample_df["score"].mean()
        assert value == pytest.approx(expected, rel=1e-3)
        self._record_result("cv", 'cv("score")', sample_df, value, expected, backend_config["connection_type"], pandas_call='df["score"].std(ddof=0) / df["score"].mean()')

    # ------------------------------------------------------------------
    # Outliers
    # ------------------------------------------------------------------
    def test_outliers_iqr(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.outliers_iqr("score")
        stats = get_result_value(result)
        Q1 = sample_df["score"].quantile(0.25)
        Q3 = sample_df["score"].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        assert stats["column"] == "score"
        assert stats["q1"] == pytest.approx(Q1)
        assert stats["q3"] == pytest.approx(Q3)
        assert stats["iqr"] == pytest.approx(IQR)
        assert stats["lower_bound"] == pytest.approx(lower)
        assert stats["upper_bound"] == pytest.approx(upper)
        self._record_result("outliers_iqr", 'outliers_iqr("score")', sample_df, stats, None, backend_config["connection_type"], pandas_call='q1, q3 = df["score"].quantile(0.25), df["score"].quantile(0.75)')

    def test_outliers_zscore(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.outliers_zscore("score", threshold=2.0)
        stats = get_result_value(result)
        mean = sample_df["score"].mean()
        std = sample_df["score"].std(ddof=0)
        lower = mean - 2.0 * std
        upper = mean + 2.0 * std
        assert stats["column"] == "score"
        assert stats["mean"] == pytest.approx(mean)
        assert stats["std"] == pytest.approx(std)
        assert stats["threshold"] == 2.0
        assert stats["lower_bound"] == pytest.approx(lower)
        assert stats["upper_bound"] == pytest.approx(upper)
        self._record_result("outliers_zscore", 'outliers_zscore("score", threshold=2.0)', sample_df, stats, None, backend_config["connection_type"], pandas_call='np.abs((df["score"] - mean) / std) > 2.0')

    # ------------------------------------------------------------------
    # Multi-column correlations / covariance
    # ------------------------------------------------------------------
    def test_corr(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.corr(columns=["score", "salary"])
        res_df = get_result_df(result)
        expected = sample_df[["score", "salary"]].corr()
        pd.testing.assert_frame_equal(
            res_df.sort_index(axis=0).sort_index(axis=1),
            expected.sort_index(axis=0).sort_index(axis=1),
            check_dtype=False,
            check_names=False,
        )
        self._record_result("corr", 'corr(columns=["score","salary"])', sample_df, res_df, expected, backend_config["connection_type"], pandas_call='df[["score", "salary"]].corr()')

    def test_cov(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.cov(columns=["score", "salary"])
        res_df = get_result_df(result)
        expected = sample_df[["score", "salary"]].cov()
        pd.testing.assert_frame_equal(
            res_df.sort_index(axis=0).sort_index(axis=1),
            expected.sort_index(axis=0).sort_index(axis=1),
            check_dtype=False,
            check_names=False,
        )
        self._record_result("cov", 'cov(columns=["score","salary"])', sample_df, res_df, expected, backend_config["connection_type"], pandas_call='df[["score", "salary"]].cov()')

    # ------------------------------------------------------------------
    # Categorical statistics
    # ------------------------------------------------------------------
    def test_proportions(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.proportions("category")
        value = get_result_value(result)
        expected = sample_df["category"].value_counts(normalize=True).to_dict()
        assert value == pytest.approx(expected, rel=1e-3)
        self._record_result("proportions", 'proportions("category")', sample_df, value, expected, backend_config["connection_type"], pandas_call='df["category"].value_counts(normalize=True).to_dict()')

    # ------------------------------------------------------------------
    # Datetime statistics
    # ------------------------------------------------------------------
    def test_datetime_diff(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.datetime_diff("date")
        res_df = get_result_df(result)
        out_col = "date__diff_seconds"
        expected = sample_df["date"].diff().dt.total_seconds().astype(float).reset_index(drop=True)
        got = res_df[out_col].astype(float).reset_index(drop=True)
        mask = expected.notna()
        assert np.allclose(got[mask].values, expected[mask].values, rtol=0.01)
        self._record_result("datetime_diff", 'datetime_diff("date")', sample_df, res_df, expected, backend_config["connection_type"], pandas_call='df["date"].diff().dt.total_seconds()')

    def test_datetime_diff_rerun_is_narrow_and_cached(self, uploaded_ctx, sample_df, backend_config):
        first = uploaded_ctx.datetime_diff("date")
        second = uploaded_ctx.datetime_diff("date")
        forced = uploaded_ctx.datetime_diff("date", new_table="forced_diff_table")

        expected_columns = ["date", "date__diff_seconds"]
        assert list(first.columns) == expected_columns
        assert list(second.columns) == expected_columns
        assert list(forced.columns) == expected_columns
        assert first.shape == second.shape
        assert first.equals(second)
        assert first.equals(forced)
        assert "date__diff_seconds" in uploaded_ctx.dtypes

        self._record_result(
            "datetime_diff_rerun", 'datetime_diff("date") twice',
            sample_df, first, first, backend_config["connection_type"],
            pandas_call='df["date"].diff().dt.total_seconds()',
        )

    def test_time_delta_stats(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.time_delta_stats("date")
        value = get_result_value(result)
        assert isinstance(value, dict) or value is not None
        self._record_result("delta_stats", 'time_delta_stats("date")', sample_df, value, "stats", backend_config["connection_type"], pandas_call='df["date"].diff().describe()')

    def test_event_rate(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.event_rate("date", unit="day")
        value = get_result_value(result)
        assert isinstance(value, (float, int))
        self._record_result("event_rate", 'event_rate("date")', sample_df, value, "rate", backend_config["connection_type"], pandas_call='len(df) / ((df["date"].max() - df["date"].min()).days or 1)')

    def test_time_unit_counts(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.time_unit_counts("date", unit="day")
        value = get_result_value(result)
        assert isinstance(value, (dict, pd.DataFrame))
        self._record_result("time_unit_counts", 'time_unit_counts("date")', sample_df, value, "counts", backend_config["connection_type"], pandas_call='df["date"].dt.date.value_counts()')

    def test_weekday_weekend_counts(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.weekday_weekend_counts("date")
        value = get_result_value(result)
        assert isinstance(value, dict) or hasattr(value, "weekday")
        self._record_result("weekday_weekend", 'weekday_weekend_counts("date")', sample_df, value, "counts", backend_config["connection_type"], pandas_call='df["date"].dt.dayofweek.lt(5).value_counts()')

    def test_holiday_counts(self, uploaded_ctx, sample_df, backend_config):
        result = uploaded_ctx.holiday_counts("date")
        value = get_result_value(result)
        assert isinstance(value, (int, dict))
        self._record_result("holiday_counts", 'holiday_counts("date")', sample_df, value, "counts", backend_config["connection_type"], pandas_call='df["date"].dt.date.isin(holidays).value_counts()')

    # ----------------------------------------------------
    # Whole-table statistics (column omitted)
    # ----------------------------------------------------
    def test_mean_no_column(self, uploaded_ctx, sample_df, backend_config):
        value = get_result_value(uploaded_ctx.mean())
        assert set(value) == {"score", "salary", "count_all", "date"}
        for col in ("score", "salary", "count_all"):
            assert value[col] == pytest.approx(sample_df[col].mean(), rel=1e-5)
        self._record_result("mean_no_column", 'mean()', sample_df, value, "means", backend_config["connection_type"], pandas_call='{c: df[c].mean() for numeric/datetime c}')

    def test_mode_no_column(self, uploaded_ctx, sample_df, backend_config):
        value = get_result_value(uploaded_ctx.mode())
        assert "category" in value and "score" in value
        assert "date" not in value
        self._record_result("mode_no_column", 'mode()', sample_df, value, "modes", backend_config["connection_type"], pandas_call='{c: df[c].mode() for categorical/numeric c}')

    def test_sum_no_column_skips_text(self, uploaded_ctx, sample_df, backend_config):
        value = get_result_value(uploaded_ctx.sum())
        assert set(value) == {"score", "salary", "count_all"}
        assert value["salary"] == pytest.approx(sample_df["salary"].sum(), rel=1e-5)
        self._record_result("sum_no_column", 'sum()', sample_df, value, "sums", backend_config["connection_type"], pandas_call='{c: df[c].sum() for numeric c}')

    def test_count_no_column_covers_all(self, uploaded_ctx, sample_df, backend_config):
        value = get_result_value(uploaded_ctx.count())
        assert set(value) == set(sample_df.columns)
        assert value["category"] == 5
        self._record_result("count_no_column", 'count()', sample_df, value, "counts", backend_config["connection_type"], pandas_call='{c: df[c].count() for all c}')

    def test_proportions_no_column(self, uploaded_ctx, sample_df, backend_config):
        value = get_result_value(uploaded_ctx.proportions())
        assert set(value) == {"category", "category2", "active"}
        self._record_result("proportions_no_column", 'proportions()', sample_df, value, "proportions", backend_config["connection_type"], pandas_call='{c: proportions for categorical c}')

    def test_whole_table_eligibility_uses_db_types(self, connected_memframe, backend_config):
        df = pd.DataFrame({
            "num": [1.0, 2.0, 3.0],
            "numtext": ["10", "20", "30"],
            "cat": ["a", "a", "b"],
            "date": pd.date_range("2025-01-01", periods=3, freq="D"),
        })
        ctx = connected_memframe.upload_df(
            df, filename="stats_text_numeric", dtypes={"numtext": "TEXT"})

        mean = get_result_value(ctx.mean())
        assert set(mean) == {"num", "date"}
        assert "numtext" not in mean

        total = get_result_value(ctx.sum())
        assert set(total) == {"num"}

        mode = get_result_value(ctx.mode())
        assert {"num", "numtext", "cat"} <= set(mode)
        assert "date" not in mode

        self._record_result(
            "whole_table_eligibility", 'mean()/sum()/mode() with TEXT column',
            df, mean, "means", backend_config["connection_type"],
            pandas_call='mean: {c: df[c].mean() for numeric/datetime c}')

    def test_whole_table_no_compatible_column_fails(self, connected_memframe, backend_config):
        ctx = connected_memframe.upload_df(
            pd.DataFrame({"t": ["a", "b"]}), filename="stats_text_only")
        with pytest.raises(Exception, match="no compatible columns"):
            ctx.sum()
        self._record_result("whole_table_no_compatible", 'sum() on text-only frame', pd.DataFrame({"t": ["a", "b"]}), "OperationError", "error", backend_config["connection_type"], pandas_call='n/a — guard test')

