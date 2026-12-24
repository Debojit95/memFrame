"""Builder proxies for lazy ``dt`` and ``groupby`` operation compilation."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

from memframe.sqlbuilder import dispatch

DEFAULT_COLUMNS: Dict[str, str] = {
    "_mf_idx": "BIGINT",
    "id": "INTEGER",
    "grp": "VARCHAR",
    "x": "DOUBLE PRECISION",
    "y": "DOUBLE PRECISION",
    "created_at": "TIMESTAMP",
}


def _resolve_builder_name(
    requested: str, namespace: str
) -> Tuple[str, bool]:
    """Resolve sync/async builder names to a registered canonical op."""
    if dispatch.is_registered(requested, namespace=namespace):
        return requested, False
    if (
        requested.startswith("a")
        and len(requested) > 1
        and dispatch.is_registered(requested[1:], namespace=namespace)
    ):
        return requested[1:], True
    return requested, False


def _dt_known(name: str) -> bool:
    from memframe.wrappers.analytix.datetime import DateTimeWrapper

    return hasattr(DateTimeWrapper, name)


def _groupby_known(name: str, window: Mapping[str, Any] | None) -> bool:
    from memframe.wrappers.analytix.groupby_cumulative import (
        GroupByCumulativeBuilderWrapper,
    )
    from memframe.wrappers.analytix.groupby_fillna import GroupByFillnaBuilder
    from memframe.wrappers.analytix.groupby_stats import GroupByWrapper
    from memframe.wrappers.analytix.groupby_window import (
        GroupByEWMWrapper,
        GroupByExpandingWrapper,
        GroupByRollingWrapper,
    )

    window_classes = {
        "rolling": GroupByRollingWrapper,
        "expanding": GroupByExpandingWrapper,
        "ewm": GroupByEWMWrapper,
    }
    if window is not None:
        classes = (window_classes.get(str(window.get("kind"))),)
    else:
        classes = (
            GroupByWrapper,
            GroupByCumulativeBuilderWrapper,
            GroupByFillnaBuilder,
        )
    return any(
        cls is not None and hasattr(cls, name)
        for cls in classes
    )


class BuilderDT:
    """``ctx.dt`` proxy that compiles datetime operations instead of running them."""

    def __init__(self, context_manager: Any):
        object.__setattr__(self, "_context", context_manager)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if not _dt_known(name):
            raise AttributeError(
                f"'BuilderDT' object has no attribute {name!r}"
            )
        operation, is_async = _resolve_builder_name(name, "dt")
        return dispatch.make_builder_callable(
            self._context,
            operation,
            namespace="dt",
            is_async=is_async,
        )

    def __dir__(self) -> list[str]:
        from memframe.wrappers.analytix.datetime import DateTimeWrapper

        return sorted(name for name in dir(DateTimeWrapper) if not name.startswith("_"))


class BuilderGroupBy:
    """``ctx.groupby(...)`` proxy that compiles grouped operations lazily."""

    def __init__(
        self,
        context_manager: Any,
        group_cols: Any,
        window: Optional[Mapping[str, Any]] = None,
    ):
        columns = tuple(str(column) for column in group_cols)
        if not columns:
            raise ValueError("Must provide at least one group-by column.")
        object.__setattr__(self, "_context", context_manager)
        object.__setattr__(self, "_group_cols", columns)
        object.__setattr__(self, "_window", window)

    @property
    def group_cols(self) -> Tuple[str, ...]:
        return self._group_cols

    def _with_window(
        self, kind: str, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> "BuilderGroupBy":
        return BuilderGroupBy(
            self._context,
            self._group_cols,
            {"kind": kind, "args": tuple(args), "kwargs": dict(kwargs)},
        )

    def rolling(self, *args: Any, **kwargs: Any) -> "BuilderGroupBy":
        return self._with_window("rolling", args, kwargs)

    def expanding(self, *args: Any, **kwargs: Any) -> "BuilderGroupBy":
        return self._with_window("expanding", args, kwargs)

    def ewm(self, *args: Any, **kwargs: Any) -> "BuilderGroupBy":
        return self._with_window("ewm", args, kwargs)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if not _groupby_known(name, self._window):
            raise AttributeError(
                f"'BuilderGroupBy' object has no attribute {name!r}"
            )
        operation, is_async = _resolve_builder_name(name, "groupby")
        return dispatch.make_builder_callable(
            self._context,
            operation,
            namespace="groupby",
            group_cols=self._group_cols,
            window=self._window,
            is_async=is_async,
        )

    def __repr__(self) -> str:
        return f"BuilderGroupBy(columns={self._group_cols!r}, window={self._window!r})"
