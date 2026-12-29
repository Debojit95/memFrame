"""Fluent ``ctx.on(col)`` / window builder proxies for sql_builder mode."""

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Set

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch

_ROLLING_TERMINALS: Set[str] = {
    "apply", "sum", "mean", "min", "max", "count", "std", "var",
    "quantile", "median", "sem", "rank", "skew", "kurt", "nunique",
    "first", "last",
}
_EWM_TERMINALS: Set[str] = {"apply", "mean", "sum", "std", "var"}


def _take(args: list[Any], kwargs: Dict[str, Any], index: int, name: str, default: Any) -> Any:
    if len(args) > index:
        if name in kwargs:
            raise OperationError(
                f"got multiple values for argument '{name}'"
            )
        return args[index]
    return kwargs.pop(name, default)


def _finish_kwargs(kwargs: Dict[str, Any]) -> None:
    if kwargs:
        names = ", ".join(sorted(kwargs))
        raise OperationError(f"Unsupported window builder argument(s): {names}")


class BuilderWindow:
    """A lazy window builder that compiles on its terminal method call."""

    def __init__(
        self,
        context: Any,
        column: str,
        kind: str,
        options: Mapping[str, Any],
    ):
        object.__setattr__(self, "_context", context)
        object.__setattr__(self, "_column", column)
        object.__setattr__(self, "_kind", kind)
        object.__setattr__(self, "_options", dict(options))

    def _terminals(self) -> Set[str]:
        return _EWM_TERMINALS if self._kind == "ewm" else _ROLLING_TERMINALS

    def _spec(
        self,
        base: str,
        args: tuple[Any, ...],
        kwargs: Dict[str, Any],
    ) -> tuple[str, tuple[Any, ...], Dict[str, Any]]:
        positional = list(args)
        rest = dict(kwargs)
        options = dict(self._options)
        kind = self._kind
        column = self._column

        if kind == "ewm":
            if base == "apply":
                func = _take(positional, rest, 0, "func", "mean")
                order_by = _take(positional, rest, 1, "order_by", None)
            else:
                func = base
                order_by = _take(positional, rest, 0, "order_by", None)
            _finish_kwargs(rest)
            if not isinstance(func, (str, list, tuple)):
                raise OperationError("func must be a string or list of strings")
            call_kwargs = {
                "com": options.get("com"),
                "span": options.get("span"),
                "halflife": options.get("halflife"),
                "alpha": options.get("alpha"),
                "adjust": options.get("adjust", True),
                "ignore_na": options.get("ignore_na", False),
                "min_periods": options.get("min_periods", 0),
                "func": func,
                "order_by": order_by,
            }
            return "ewm", (column,), call_kwargs

        if base == "apply":
            func = _take(positional, rest, 0, "func", None)
            if func is None:
                raise OperationError("apply requires a function name")
            order_by = _take(positional, rest, 1, "order_by", None)
            q = _take(positional, rest, 2, "q", 0.5)
            func_kwargs = rest or None
            if func_kwargs:
                if not isinstance(func, str):
                    raise OperationError(
                        "func_kwargs requires a single function name"
                    )
                func_kwargs = {func: func_kwargs}
        else:
            func = base
            func_kwargs = None
            q = 0.5
            if base == "quantile":
                q = _take(positional, rest, 0, "q", 0.5)
                order_by = _take(positional, rest, 1, "order_by", None)
                interpolation = _take(
                    positional, rest, 2, "interpolation", "linear"
                )
                if interpolation != "linear":
                    raise OperationError(
                        "Only linear quantile interpolation is supported in "
                        "sql_builder mode"
                    )
            elif base == "rank":
                order_by = _take(positional, rest, 0, "order_by", None)
                method = _take(positional, rest, 1, "method", "average")
                ascending = _take(positional, rest, 2, "ascending", True)
                pct = _take(positional, rest, 3, "pct", False)
                func_kwargs = {
                    "rank": {
                        "method": method,
                        "ascending": ascending,
                        "pct": pct,
                    }
                }
            elif base in ("std", "var", "sem"):
                order_by = _take(positional, rest, 0, "order_by", None)
                ddof = _take(positional, rest, 1, "ddof", 1)
                func_kwargs = {base: {"ddof": ddof}}
            else:
                order_by = _take(positional, rest, 0, "order_by", None)
            _finish_kwargs(rest)

        if kind == "rolling":
            call_kwargs = {
                "order_by": order_by,
                "q": q,
                "min_periods": options.get("min_periods"),
                "center": options.get("center", False),
                "closed": options.get("closed"),
                "win_type": options.get("win_type"),
                "func_kwargs": func_kwargs,
            }
            return "rolling", (column, options.get("window"), func), call_kwargs

        call_kwargs = {
            "order_by": order_by,
            "q": q,
            "min_periods": options.get("min_periods", 1),
            "func_kwargs": func_kwargs,
        }
        return "expanding", (column, func), call_kwargs

    def __getattr__(self, name: str) -> Callable[..., Any]:
        if name.startswith("_"):
            raise AttributeError(name)
        terminals = self._terminals()
        if name in terminals:
            base = name
            is_async = False
        elif name.startswith("a") and name[1:] in terminals:
            base = name[1:]
            is_async = True
        else:
            raise AttributeError(
                f"'BuilderWindow' object has no attribute {name!r}"
            )

        def terminal(*args: Any, **kwargs: Any) -> Any:
            operation, call_args, call_kwargs = self._spec(
                base, args, dict(kwargs)
            )
            if is_async:
                return dispatch.acompile_operation(
                    self._context, operation, *call_args, **call_kwargs
                )
            return dispatch.compile_operation(
                self._context, operation, *call_args, **call_kwargs
            )

        terminal.__name__ = name
        return terminal

    def __dir__(self) -> list[str]:
        names = set(super().__dir__())
        for base in self._terminals():
            names.add(base)
            names.add(f"a{base}")
        return sorted(names)

    def __repr__(self) -> str:
        return (
            f"BuilderWindow(column={self._column!r}, kind={self._kind!r}, "
            f"options={self._options!r})"
        )


class BuilderWindowAccessor:
    """Object returned by ``ctx.on(column)`` in builder mode."""

    def __init__(self, context: Any, column: str):
        self._context = context
        self.column = column

    def rolling(
        self,
        window: int,
        min_periods: int | None = None,
        center: bool = False,
        closed: str | None = None,
        win_type: str | None = None,
    ) -> BuilderWindow:
        return BuilderWindow(
            self._context,
            self.column,
            "rolling",
            {
                "window": window,
                "min_periods": min_periods,
                "center": center,
                "closed": closed,
                "win_type": win_type,
            },
        )

    def expanding(self, min_periods: int = 1) -> BuilderWindow:
        return BuilderWindow(
            self._context,
            self.column,
            "expanding",
            {"min_periods": min_periods},
        )

    def ewm(
        self,
        com: float | None = None,
        span: float | None = None,
        halflife: float | None = None,
        alpha: float | None = None,
        adjust: bool = True,
        ignore_na: bool = False,
        min_periods: int = 0,
    ) -> BuilderWindow:
        return BuilderWindow(
            self._context,
            self.column,
            "ewm",
            {
                "com": com,
                "span": span,
                "halflife": halflife,
                "alpha": alpha,
                "adjust": adjust,
                "ignore_na": ignore_na,
                "min_periods": min_periods,
            },
        )


def make_window_on(context: Any) -> Callable[[str], BuilderWindowAccessor]:
    def on(column: str) -> BuilderWindowAccessor:
        return BuilderWindowAccessor(context, column)

    on.__name__ = "on"
    return on


def make_window_entry(context: Any, kind: str) -> Callable[..., Any]:
    if kind == "rolling":
        def rolling(
            column: str,
            window: int,
            func: Any = None,
            order_by: Any = None,
            q: float = 0.5,
            min_periods: int | None = None,
            center: bool = False,
            closed: str | None = None,
            win_type: str | None = None,
            func_kwargs: Any = None,
        ) -> Any:
            if func is None:
                return BuilderWindow(
                    context,
                    column,
                    "rolling",
                    {
                        "window": window,
                        "min_periods": min_periods,
                        "center": center,
                        "closed": closed,
                        "win_type": win_type,
                    },
                )
            return dispatch.compile_operation(
                context,
                "rolling",
                column,
                window,
                func,
                order_by=order_by,
                q=q,
                min_periods=min_periods,
                center=center,
                closed=closed,
                win_type=win_type,
                func_kwargs=func_kwargs,
            )

        rolling.__name__ = "rolling"
        return rolling

    def expanding(
        column: str,
        func: Any = None,
        order_by: Any = None,
        q: float = 0.5,
        min_periods: int = 1,
        func_kwargs: Any = None,
    ) -> Any:
        if func is None:
            return BuilderWindow(
                context,
                column,
                "expanding",
                {"min_periods": min_periods},
            )
        return dispatch.compile_operation(
            context,
            "expanding",
            column,
            func,
            order_by=order_by,
            q=q,
            min_periods=min_periods,
            func_kwargs=func_kwargs,
        )

    expanding.__name__ = "expanding"
    return expanding
