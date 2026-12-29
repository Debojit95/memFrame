from __future__ import annotations

import inspect
import logging
import weakref
from typing import TYPE_CHECKING, Any, Optional
from functools import wraps

if TYPE_CHECKING:
    from memframe.wrappers.analytix.datetime import DateTimeWrapper

from memframe.core.indexing import strip_hidden
from memframe.core.table import TableData
from memframe.core.ingestion.datatype_detector import Backend
from memframe.db_manager.adapters.base import DatabaseAdapter
from memframe.db_manager.adapters.postgresql import PostgresAdapter
from memframe.db_manager.adapters.duckdb import DuckDBAdapter
from memframe.db_manager.adapters.clickhouse import ClickHouseAdapter
from memframe.exceptions import (
    BackendNotSupported,
    ConfigurationError,
    ConnectionNotReady,
    DataNotFound,
    OperationError,
)
from memframe.utils.async_sync import async_to_sync
from memframe.core.analytix._response import is_operation_response, unwrap_response
from memframe.utils.render import render_iterator, render_table


logger = logging.getLogger("memFrame")


def _is_table(value: Any) -> bool:
    """True for neutral/pandas/polars tables without importing polars."""
    if isinstance(value, TableData):
        return True
    return hasattr(value, "columns") and (
        hasattr(value, "attrs") or hasattr(value, "schema")
    )


def _operation_meta(raw: dict) -> dict:
    """Assignment metadata carried by an operation response envelope."""
    generated = raw.get("generated_cols") or raw.get("new_columns") or []
    if not generated and raw.get("new_column"):
        generated = [raw["new_column"]]
    cache = raw.get("_cache") or {}
    metadata = raw.get("result_metadata") or {}
    return {
        "generated_cols": list(generated or []),
        "new_table": raw.get("new_table") or raw.get("generated_table_name"),
        "from_cache": bool(cache.get("from_cache", metadata.get("from_cache", False))),
        "assigned": bool(cache.get("assigned", False)),
        "opidx": cache.get("opidx"),
    }


def _public_value(value: Any, *, renderer: str = "inline", owner: Any = None) -> Any:
    """Unwrap an operation response, render its table, and tag it for assignment."""
    raw = value
    result = strip_hidden(unwrap_response(raw))
    meta = _operation_meta(raw) if is_operation_response(raw) else None
    if meta is not None and hasattr(result, "attrs"):
        result.attrs["memframe_op"] = meta

    if inspect.isasyncgen(result) or inspect.isgenerator(result):
        return render_iterator(result, renderer)

    rendered = render_table(result, renderer)
    if meta is not None and hasattr(rendered, "attrs"):
        rendered.attrs["memframe_op"] = meta
    if (
        meta is not None
        and rendered is not result
        and owner is not None
        and not hasattr(rendered, "attrs")
    ):
        owner._remember_result_meta(rendered, meta)
    return rendered


def _public_result(method):
    """Expose raw operation values while leaving AI wrappers unchanged."""
    receiver = getattr(method, "__self__", None)
    owner = getattr(receiver, "_ops_parent", None)
    mf = getattr(receiver, "_memframe", None)
    renderer = getattr(mf, "renderer", "inline") or "inline"

    @wraps(method)
    def wrapped(*args, **kwargs):
        value = method(*args, **kwargs)
        if inspect.isawaitable(value):
            async def resolve():
                return _public_value(await value, renderer=renderer, owner=owner)

            return resolve()
        return _public_value(value, renderer=renderer, owner=owner)

    return wrapped


class ContextManager:
    def __init__(
        self,
        memframe_instance,
        data_id: Optional[str] = None,
        _table_override: Optional[str] = None,
    ):
        self.memframe = memframe_instance
        if data_id is None and memframe_instance is not self:
            # ponytail: bind the active dataset at creation so a later
            # set_active() can't retarget an existing context mid-flight
            # (upload/aset_active contexts already behave this way).
            data_id = getattr(memframe_instance, "_active_id", None)
        self._data_id = data_id
        # ponytail: bare output-table name for merge/join/concat results, which
        # live as cache tables under the parent data_id without minting a
        # registry dataset. None for regular dataset contexts.
        self._table_override = _table_override
        self._adapter: Optional[DatabaseAdapter] = None
        self._wrappers = None

    def _remember_result_meta(self, value: Any, meta: dict) -> None:
        # ponytail: polars/inline tables have no .attrs, so keep an id-keyed
        # weakref map for the next `ctx[col] = result` assignment. Bounded to
        # 8 entries; the identity check prevents stale metadata matching a
        # recycled Python object id.
        try:
            ref = weakref.ref(value)
        except TypeError:
            return
        cache = getattr(self, "_result_meta", None)
        if cache is None:
            cache = self._result_meta = {}
        cache[id(value)] = (ref, meta)
        while len(cache) > 8:
            cache.pop(next(iter(cache)))

    def _pop_result_meta(self, value: Any) -> Optional[dict]:
        cache = getattr(self, "_result_meta", None)
        if not cache:
            return None
        entry = cache.pop(id(value), None)
        if entry is None:
            return None
        ref, meta = entry
        return meta if ref() is value else None

    def _lazy_init_wrappers(self):
        if self._wrappers is not None:
            return
        from memframe.wrappers.analytix.selection import SelectionWrapper
        from memframe.wrappers.analytix.index import IndexWrapper
        from memframe.wrappers.analytix.sql import SqlWrapper
        from memframe.wrappers.analytix.inspection import TableOpsWrapper
        from memframe.wrappers.analytix.cleaning import CleaningWrapper
        from memframe.wrappers.analytix.stats import StatsWrapper
        from memframe.wrappers.analytix.arithmetic import ArithmeticWrapper
        from memframe.wrappers.analytix.sorting import SortingWrapper
        from memframe.wrappers.analytix.reshape import ReshapingWrapper
        from memframe.wrappers.analytix.merging import MergeWrapper
        from memframe.wrappers.analytix.transform import TransformWrapper
        from memframe.wrappers.analytix.cumulative import CumulativeWrapper
        from memframe.wrappers.analytix.comparison import ComparisonWrapper
        from memframe.wrappers.analytix.filter import FilteringWrapper
        from memframe.wrappers.analytix.window import WindowWrapper
        from memframe.wrappers.analytix.groupby_stats import GroupByStatsWrapper
        from memframe.wrappers.analytix.groupby_cumulative import GroupByCumulativeWrapper
        from memframe.wrappers.analytix.groupby_window import GroupByWindowStatsWrapper
        from memframe.wrappers.analytix.groupby_fillna import GroupByFillnaWrapper
        from memframe.wrappers.plots.bar import BarWrapper
        from memframe.wrappers.plots.bar_polar import BarPolarWrapper
        from memframe.wrappers.plots.pie import PieWrapper
        from memframe.wrappers.plots.line import LineWrapper
        from memframe.wrappers.plots.scatter import ScatterWrapper
        from memframe.wrappers.plots.scatter3d import Scatter3DWrapper

        self._wrappers = [
            SelectionWrapper(self),
            IndexWrapper(self),
            SqlWrapper(self),
            TableOpsWrapper(self),
            CleaningWrapper(self),
            StatsWrapper(self),
            ArithmeticWrapper(self),
            SortingWrapper(self),
            ReshapingWrapper(self),
            MergeWrapper(self),
            TransformWrapper(self),
            CumulativeWrapper(self),
            ComparisonWrapper(self),
            FilteringWrapper(self),
            WindowWrapper(self),
            GroupByStatsWrapper(self),
            GroupByCumulativeWrapper(self),
            GroupByWindowStatsWrapper(self),
            GroupByFillnaWrapper(self),
            BarWrapper(self),
            BarPolarWrapper(self),
            PieWrapper(self),
            LineWrapper(self),
            ScatterWrapper(self),
            Scatter3DWrapper(self),
        ]

    dt: "DateTimeWrapper"

    def _builder_mode(self) -> bool:
        return bool(getattr(self.memframe, "sql_builder", False))

    def _builder_public_attr(self, name: str) -> Any:
        """Resolve a wrapper method as a builder-mode compiler callable."""
        from memframe.sqlbuilder.dispatch import (
            is_passthrough,
            make_operation_callable,
        )

        self._lazy_init_wrappers()
        for wrapper in self._wrappers:
            if not hasattr(wrapper, name):
                continue
            attribute = getattr(wrapper, name)
            if not callable(attribute):
                return attribute
            if is_passthrough(name):
                return _public_result(attribute)
            is_async = inspect.iscoroutinefunction(attribute)
            operation = name
            if (
                is_async
                and name.startswith("a")
                and len(name) > 1
                and hasattr(wrapper, name[1:])
            ):
                operation = name[1:]
            return make_operation_callable(
                self, operation, is_async=is_async
            )
        raise AttributeError(
            f"{self.__class__.__name__!r} object has no attribute {name!r}"
        )

    @property
    def dt(self) -> "DateTimeWrapper":
        # ponytail: datetime is `ctx.dt.*` only (no flat `ctx.year`)
        # — avoids `floor/ceil/round/add/sub` collision with ArithmeticWrapper.
        if self._builder_mode():
            from memframe.sqlbuilder.builders import BuilderDT

            return BuilderDT(self)
        if not hasattr(self, "_dt_wrapper"):
            from memframe.wrappers.analytix.datetime import DateTimeWrapper

            raw = DateTimeWrapper(self)

            class _DTProxy:
                def __init__(self, w):
                    object.__setattr__(self, "_w", w)

                def __getattr__(self, name):
                    attr = getattr(self._w, name)
                    return _public_result(attr) if callable(attr) else attr

                def __dir__(self):
                    return sorted(set(dir(self._w)))

            self._dt_wrapper = _DTProxy(raw)
        return self._dt_wrapper

    def _public_attr(self, name: str) -> Any:
        # ponytail: pandas-style attribute access (columns/dtypes/shape) over
        # the same sync bridge as the wrapper methods — one DB round-trip per
        # access, no caching. Properties below shadow the same-named methods.
        if self._builder_mode():
            raise OperationError(
                f"{name!r} is not supported in sql_builder mode yet"
            )
        self._lazy_init_wrappers()
        for w in self._wrappers:
            if hasattr(w, name):
                attribute = getattr(w, name)
                return _public_result(attribute)() if callable(attribute) else attribute
        raise AttributeError(f"{self.__class__.__name__!r} object has no attribute {name!r}")

    @property
    def columns(self) -> Any:
        return self._public_attr("columns")

    @property
    def dtypes(self) -> Any:
        return self._public_attr("dtypes")

    @property
    def shape(self) -> Any:
        value = self._public_attr("shape")
        # ponytail: today's method returns {"shape": (rows, cols)}; the
        # property returns the pandas-like bare tuple.
        if isinstance(value, dict) and "shape" in value:
            return value["shape"]
        return value

    def __setitem__(self, key: str, value: Any) -> None:
        """Assign values to a column: ``ctx["revenue"] = values``.

        A single-column operation result is adopted under the assigned name
        (``ctx["clean"] = ctx.fillna(column)``). Literal values are inserted
        positionally. In async code, await the operation on the right-hand
        side (``ctx["clean"] = await ctx.afillna(column)``);
        ``await ctx.aset(...)`` is also available as an explicit async form.
        """
        if not isinstance(key, str):
            raise TypeError("column name must be a string")
        if self._builder_mode():
            raise OperationError(
                "column assignment mutates the source table and is not "
                "supported in sql_builder mode; call ctx.insert(...) for "
                "read-only SQL or use chain().assign(...)"
            )
        meta = getattr(value, "attrs", {}).get("memframe_op")
        if meta is None:
            meta = self._pop_result_meta(value)
        if meta is not None:
            self._adopt_generated(key, meta)
            return
        if isinstance(value, dict) and is_operation_response(value):
            unwrap_response(value)
            self._adopt_generated(key, _operation_meta(value))
            return
        if _is_table(value):
            raise ConfigurationError(
                "DataFrame assignment is not supported; assign a literal value "
                "or a single-column operation result"
            )
        self.insert(key, value)

    async def aset(self, key: str, value: Any) -> None:
        """Explicitly awaitable form of ``ctx[key] = value``."""
        if not isinstance(key, str):
            raise TypeError("column name must be a string")
        if self._builder_mode():
            raise OperationError(
                "column assignment mutates the source table and is not "
                "supported in sql_builder mode; call ctx.insert(...) for "
                "read-only SQL or use chain().assign(...)"
            )
        meta = getattr(value, "attrs", {}).get("memframe_op")
        if meta is None:
            meta = self._pop_result_meta(value)
        if meta is not None:
            await self._aadopt_generated(key, meta)
            return
        if isinstance(value, dict) and is_operation_response(value):
            unwrap_response(value)
            await self._aadopt_generated(key, _operation_meta(value))
            return
        if _is_table(value):
            raise ConfigurationError(
                "DataFrame assignment is not supported; assign a literal value "
                "or a single-column operation result"
            )
        await self.ainsert(key, value)

    def chain(self):
        """Return a lazy, source-safe chain rooted at this dataset context."""
        from memframe.chaining import Chain

        return Chain(self)

    def groupby(self, *columns: str):
        # ponytail: unified GroupBy facade (stats + cumulative + window
        # builders) so the flat `groupby` name doesn't collide between
        # wrappers.
        if self._builder_mode():
            from memframe.sqlbuilder.builders import BuilderGroupBy

            return BuilderGroupBy(self, columns)
        from memframe.wrappers.analytix.groupby import GroupBy as UnifiedGroupBy
        from memframe.wrappers.analytix.groupby_cumulative import (
            GroupByCumulativeWrapper,
        )
        from memframe.wrappers.analytix.groupby_stats import GroupByStatsWrapper
        from memframe.wrappers.analytix.groupby_window import (
            GroupByWindowStatsWrapper,
        )

        if not columns:
            raise ValueError("Must provide at least one group-by column.")
        from memframe.wrappers.analytix.groupby_fillna import GroupByFillnaWrapper
        stats_builder = GroupByStatsWrapper(self).groupby(*columns)
        cum_builder = GroupByCumulativeWrapper(self).groupby(*columns)
        window_builder = GroupByWindowStatsWrapper(self).groupby(*columns)
        fillna_builder = GroupByFillnaWrapper(self).groupby(*columns)
        return UnifiedGroupBy(stats_builder, cum_builder, window_builder, fillna_builder)

    def __getattr__(self, name: str) -> Any:
        # `dt` is a property, not a wrapper method
        if name == "dt":
            return object.__getattribute__(self, "dt")
        if self._builder_mode():
            if name in ("on", "rolling", "expanding"):
                from memframe.sqlbuilder.window_builder import (
                    make_window_entry,
                    make_window_on,
                )

                if name == "on":
                    return make_window_on(self)
                return make_window_entry(self, name)
            return self._builder_public_attr(name)
        self._lazy_init_wrappers()
        for w in self._wrappers:
            if hasattr(w, name):
                attribute = getattr(w, name)
                return _public_result(attribute) if callable(attribute) else attribute
        raise AttributeError(f"{self.__class__.__name__!r} object has no attribute {name!r}")

    def __dir__(self):
        self._lazy_init_wrappers()
        names = set(super().__dir__())
        names.add("dt")
        names.add("index")
        for w in self._wrappers:
            names.update(w.__dir__())
        return sorted(names)

    async def aclear_cache(self) -> None:
        """Clear the active dataset's deep-cache tables and registry rows."""
        if self._builder_mode():
            raise OperationError(
                "cache administration is not supported in sql_builder mode"
            )
        data_id = self._data_id or getattr(self.memframe, "_active_id", None)
        if not data_id:
            from memframe.core.analytix.sql import SQL_CACHE_SCOPE

            data_id = SQL_CACHE_SCOPE
        await self.memframe._aclear_cache(data_id)

    @async_to_sync
    async def clear_cache(self) -> None:
        """Synchronously clear the active dataset's deep cache."""
        await self.aclear_cache()

    async def _ensure_adapter(self):
        if self._adapter is not None:
            return
        backend = self.memframe._backend
        pool = getattr(self.memframe, "_pool", None)
        if backend is None or pool is None:
            raise ConnectionNotReady("Not connected. Call await connect() first.")
        if backend.backend == Backend.DUCKDB:
            self._adapter = DuckDBAdapter(pool)
        elif backend.backend == Backend.POSTGRES:
            self._adapter = PostgresAdapter(pool)
        elif backend.backend == Backend.CLICKHOUSE:
            self._adapter = ClickHouseAdapter(pool)
        else:
            raise BackendNotSupported("Unsupported backend")
        self._adapter.preview_rows = getattr(self.memframe, "preview_rows", None)

    async def aclose(self):
        self._adapter = None

    # ── AI agent entrypoints (delegate to memframe_ai) ──────────

    async def achat(self, prompt: str, session_id: Optional[str] = None) -> dict:
        from memframe_ai.entrypoints import achat as _achat

        return await _achat(self, prompt, session_id)

    @async_to_sync
    async def chat(self, prompt: str, session_id: Optional[str] = None) -> dict:
        return await self.achat(prompt, session_id)

    async def aenable_agent(
        self,
        api_key: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        **overrides,
    ) -> Any:
        from memframe_ai.config import AISettings

        # Store settings; the agent fleet is built lazily on first achat.
        kwargs = {"api_key": api_key}
        if provider is not None:
            kwargs["provider"] = provider
        if model is not None:
            kwargs["model"] = model
        kwargs.update(overrides)
        settings = AISettings(**kwargs)
        self.memframe._ai_settings = settings
        from memframe_ai.instrument import configure_logfire

        configure_logfire(settings)
        return settings

    @async_to_sync
    async def enable_agent(self, api_key: str, provider: Optional[str] = None, model: Optional[str] = None, **overrides):
        return await self.aenable_agent(api_key, provider, model, **overrides)

    async def adashboard(
        self,
        sentence: str,
        show: bool = True,
        filename: str = "dashboard.html",
    ) -> str:
        # ponytail: reuses the planner->specialist pipeline (.achat) for the
        # heavy lifting; only compact summaries (DashboardManager.summarize)
        # ever reach the dashboard LLM, so raw data values are never tokenized.
        from memframe_ai.entrypoints import _get_settings
        from memframe.dashboard import DashboardManager
        import json
        import plotly.io as pio

        settings = _get_settings(self.memframe)  # raises if agent not enabled
        if not (self._data_id or getattr(self, "_active_id", None)):
            raise RuntimeError(
                "No active dataset. Call aset_active(data_id) or run on a dataset context."
            )
        from memframe_ai.instrument import span as _lf_span, flush_logfire

        with _lf_span("adashboard", sentence=sentence[:200], show=show):
            # ponytail: silence the chat pipeline's inline plot/table renders
            # while we collect them; only the composed dashboard figure is shown.
            from memframe.utils.plot_renderer import (
                in_notebook,
                suppress_inline_display,
            )

            with suppress_inline_display():
                resp = await self.achat(sentence)

            # ponytail: a guardrail-blocked query must not produce an empty dashboard;
            # return a graceful, themed page explaining why execution stopped instead.
            if resp.get("guardrail_blocked"):
                reason = (
                    resp.get("guardrail_reason")
                    or resp.get("answer")
                    or "Query blocked by the guardrail."
                )
                from memframe.dashboard.render import render_guardrail_blocked

                html = render_guardrail_blocked(reason)
                if show:
                    DashboardManager().show(html=html, filename=filename)
                return html

            # ponytail: plots already carry their figure; results may ALSO contain
            # figures (plot sub-queries record both), so skip figures there to avoid
            # duplicates. Only DataFrames/scalars from results become new widgets.
            dm = DashboardManager()
            seen: set = set()
            for p in resp.get("plots", []):
                fig = pio.from_json(json.dumps(p["spec"]))
                dm.add(p.get("title") or "Plot", fig)
            for r in resp.get("results", []) or []:
                if hasattr(r, "to_plotly_json") and hasattr(r, "to_html"):
                    continue  # figure already captured via resp["plots"]
                if hasattr(r, "shape") and hasattr(r, "columns"):
                    if id(r) in seen:
                        continue
                    seen.add(id(r))
                    dm.add(f"Result {r.shape[0]}x{r.shape[1]}", r)
                else:
                    dm.add("Result", r)
            # ponytail: scalar/dict/list sub-query results are surfaced in resp["values"]
            # (DataFrames/plots are handled above); harvest them so they render as metrics.
            for label, val in resp.get("values", []) or []:
                dm.add(label, val)

            design = await dm.design(settings)
            html = dm.render(design)
            flush_logfire()
            # ponytail: notebooks auto-render the returned figure via its mimebundle,
            # so skip the explicit display there (it would double-render). Terminals
            # have no renderer, so show() writes the HTML and opens a browser.
            if show and not in_notebook():
                dm.show(design=design, filename=filename)
            if design is not None and in_notebook():
                # ponytail: render the native figure through the working renderer
                # path (fig.show()); returning it lets Jupyter show it via its
                # native rich repr. The auto-display repr is neutralised in Colab.
                from memframe.utils.plot_renderer import smart_show

                fig = dm.render_figure(design)
                if show:
                    smart_show(fig)
                return fig
            return html

    @async_to_sync
    async def dashboard(
        self,
        sentence: str,
        show: bool = True,
        filename: str = "dashboard.html",
    ) -> str:
        return await self.adashboard(sentence, show=show, filename=filename)

    def cache_key(self) -> list:
        """Stable cache identity: dataset plus override table for merge outputs."""
        return [self._data_id, self._table_override]

    async def _resolve_override_context(self):        # ponytail: exact registry lookup first (bare cache names can repeat
        # across datasets), then an existence probe, so a deep-cache move from
        # the upload schema to the cache schema resolves either way.
        data_id = self._data_id or self.memframe._active_id
        if not data_id:
            raise DataNotFound("No active dataset and no explicit data_id provided.")
        backend = self.memframe._backend
        table = self._table_override
        rows = await backend.fetch(
            f"SELECT schema FROM {backend.cache_registry_table} "
            f"WHERE data_id = {backend.placeholder(1)} "
            f"AND generated_table_name = {backend.placeholder(2)} "
            f"ORDER BY opidx DESC LIMIT 1",
            data_id,
            table,
        )
        if rows and rows[0][0]:
            return table, rows[0][0]
        for schema in (backend.upload_schema, backend.cache_schema):
            if getattr(backend, "backend", None) == Backend.CLICKHOUSE:
                qualified = f"`{schema}`.`{table}`"
            else:
                qualified = f'{schema}."{table}"'
            if await backend.table_exists(qualified):
                return table, schema
        raise DataNotFound(
            f"Merged table '{table}' no longer exists. Merge outputs are cache: "
            "they are dropped when the parent dataset is deleted, and are never "
            "persisted when deep_cache=False."
        )

    async def _get_active_context(self):
        if self._table_override is not None:
            return await self._resolve_override_context()
        data_id = self._data_id or self.memframe._active_id
        if not data_id:
            raise DataNotFound("No active dataset and no explicit data_id provided.")
        backend = self.memframe._backend
        rows = await backend.fetch(
            f"SELECT COALESCE(base_table, table_name), "
            f"COALESCE(base_schema, schema) "
            f"FROM {backend.csv_registry_table} "
            f"WHERE data_id = {backend.placeholder(1)}",
            data_id,
        )
        if not rows:
            raise DataNotFound(f"No registry entry for {data_id}")
        table_name = rows[0][0]
        schema = rows[0][1] or backend.upload_schema
        return table_name, schema
