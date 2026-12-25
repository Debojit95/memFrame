"""Compile datetime namespace operations as read-only projections."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Optional

from memframe.core.analytix.datetime.base import DT_FIELD_MAP
from memframe.core.indexing import MF_IDX, assert_user_column
from memframe.exceptions import ConfigurationError, OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.expressions import sanitize_identifier
from memframe.sqlbuilder.query import (
    Relation,
    filter_relation,
    with_generated_column,
)
from memframe.sqlbuilder.render import finalize_sql, quote_identifier, render_literal

_FLOOR_UNITS = {
    "year": "year", "quarter": "quarter", "month": "month",
    "week": "week", "day": "day", "hour": "hour",
    "minute": "minute", "second": "second",
}
_CH_FLOOR = {
    "year": "toStartOfYear", "quarter": "toStartOfQuarter",
    "month": "toStartOfMonth", "week": "toMonday",
    "day": "toStartOfDay", "hour": "toStartOfHour",
    "minute": "toStartOfMinute", "second": "toStartOfSecond",
}
_CH_FIELD = {
    "year": "toYear", "month": "toMonth", "day": "toDayOfMonth",
    "hour": "toHour", "minute": "toMinute", "second": "toSecond",
    "dayofweek": "toDayOfWeek", "dow": "toDayOfWeek",
    "dayofyear": "toDayOfYear", "doy": "toDayOfYear",
    "week": "toISOWeek", "weekofyear": "toISOWeek", "quarter": "toQuarter",
}
_INTERVAL_MAP = {
    "year": "1 year", "quarter": "3 month", "month": "1 month",
    "week": "1 week", "day": "1 day", "hour": "1 hour",
    "minute": "1 minute", "second": "1 second",
}
_ROUND_HALF = {
    "year": "6 month", "quarter": "1.5 month", "month": "15 day",
    "week": "3.5 day", "day": "12 hour", "hour": "30 minute",
    "minute": "30 second", "second": "0.5 second",
}
_CH_ROUND_HALF = {
    "year": "6 MONTH", "quarter": "1 MONTH", "month": "15 DAY",
    "week": "3 DAY", "day": "12 HOUR", "hour": "30 MINUTE",
    "minute": "30 SECOND", "second": "0 SECOND",
}
_FREQ_ALIASES = {
    "s": "second", "second": "second", "seconds": "second",
    "t": "minute", "min": "minute", "minute": "minute", "minutes": "minute",
    "h": "hour", "hour": "hour", "hours": "hour",
    "d": "day", "day": "day", "days": "day",
    "w": "week", "week": "week", "weeks": "week",
    "m": "month", "me": "month", "month": "month", "months": "month",
    "ms": "month", "q": "quarter", "qe": "quarter", "quarter": "quarter",
    "quarters": "quarter", "a": "year", "y": "year", "ye": "year",
    "year": "year", "years": "year",
}
_DIFF_DIVISORS = {
    "millisecond": 0.001, "second": 1, "minute": 60, "hour": 3600,
    "day": 86400, "week": 604800, "month": 2592000,
    "quarter": 7889400, "year": 31536000,
}
_RESAMPLE_AGGS = {"count", "sum", "mean", "median", "min", "max", "std"}


def _q(dialect: str, name: str) -> str:
    return quote_identifier(name, dialect)


def _resolve_column(relation: Relation, name: Any) -> str:
    if not isinstance(name, str) or not name:
        raise OperationError("Column name must be a non-empty string")
    try:
        safe = sanitize_identifier(name, allow_qualified=False)
    except ConfigurationError as exc:
        raise OperationError(str(exc)) from exc
    try:
        assert_user_column(safe)
    except ValueError as exc:
        raise OperationError(str(exc)) from exc
    lowered = safe.lower()
    for column in relation.columns:
        if sanitize_identifier(column, allow_qualified=False).lower() == lowered:
            return str(column)
    raise OperationError(f"Column '{name}' not found in relation")


def _col(relation: Relation, name: str) -> str:
    return f"{_q(relation.dialect, '_src')}.{_q(relation.dialect, name)}"


def _base_expr(metadata, relation: Relation, column: str) -> str:
    ref = _col(relation, column)
    sql_type = str(metadata.column_types.get(column, "")).lower()
    if any(token in sql_type for token in ("date", "time", "timestamp")):
        return ref
    if relation.dialect == "clickhouse":
        return f"CAST({ref} AS DateTime)"
    return f"CAST({ref} AS TIMESTAMP)"


def _alias(relation: Relation, suffix: str, original: str) -> str:
    return sanitize_identifier(f"dt_{original}_{suffix}", allow_qualified=False)


def _extract_part(metadata, relation: Relation, col: str, field: str) -> str:
    field = field.lower()
    if field not in DT_FIELD_MAP:
        raise OperationError(f"Unsupported datetime field: {field}")
    expr = _base_expr(metadata, relation, col)
    if relation.dialect == "clickhouse":
        fn = _CH_FIELD[field]
        if field in ("dayofweek", "dow"):
            return f"{fn}({expr}) % 7"
        return f"{fn}({expr})"
    return f"EXTRACT({DT_FIELD_MAP[field]} FROM {expr})"


def _days_in_month_expr(metadata, relation: Relation, col: str) -> str:
    expr = _base_expr(metadata, relation, col)
    if relation.dialect == "clickhouse":
        return f"daysInMonth({expr})"
    return (
        f"EXTRACT(DAY FROM (DATE_TRUNC('month', {expr}) + "
        f"INTERVAL '1 month' - INTERVAL '1 day'))"
    )


def _coerce_dt(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    if isinstance(value, bool) or value is None:
        raise OperationError(f"datetime value required, got {value!r}")
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError as exc:
        raise OperationError(f"invalid datetime value: {value!r}") from exc


async def _metadata(state):
    return await state.context.source_metadata()


def _project(state, expression: str, target: str) -> Relation:
    return with_generated_column(state.relation, expression, target)


async def _compile_extract(state, column, field) -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    resolved = _resolve_column(relation, column)
    field = str(field).lower()
    expression = _extract_part(metadata, relation, resolved, field)
    return _project(state, expression, _alias(relation, field, resolved))


@dispatch.register_operation("extract", namespace="dt")
async def compile_extract(state, column: str, field: str) -> Relation:
    return await _compile_extract(state, column, field)


def _register_field(field: str):
    async def compiler(state, column: str) -> Relation:
        return await _compile_extract(state, column, field)

    compiler.__name__ = f"compile_dt_{field}"
    return compiler


for _field in (
    "year", "month", "day", "hour", "minute", "second",
    "dayofweek", "dayofyear", "week", "quarter",
):
    dispatch.register_operation(_field, namespace="dt")(_register_field(_field))


def _interval_prefix(interval: str, dialect: str) -> str:
    if dialect == "clickhouse":
        parts = str(interval).strip().split()
        if len(parts) != 2:
            raise OperationError(f"Unsupported interval: {interval!r}")
        unit = parts[1].rstrip("s").upper()
        return f"INTERVAL {parts[0]} {unit}"
    return f"INTERVAL '{interval}'"


@dispatch.register_operation("floor", namespace="dt")
async def compile_floor(state, column: str, unit: str) -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    resolved = _resolve_column(relation, column)
    unit = str(unit).lower()
    if unit not in _FLOOR_UNITS:
        raise OperationError(f"Unsupported floor unit: {unit}")
    expr = _base_expr(metadata, relation, resolved)
    if relation.dialect == "clickhouse":
        expression = f"{_CH_FLOOR[unit]}({expr})"
    else:
        expression = f"DATE_TRUNC('{unit}', {expr})"
    return _project(state, expression, _alias(relation, f"floor_{unit}", resolved))


@dispatch.register_operation("ceil", namespace="dt")
async def compile_ceil(state, column: str, unit: str) -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    resolved = _resolve_column(relation, column)
    unit = str(unit).lower()
    if unit not in _INTERVAL_MAP:
        raise OperationError(f"Unsupported ceil unit: {unit}")
    expr = _base_expr(metadata, relation, resolved)
    if relation.dialect == "clickhouse":
        floor_fn = _CH_FLOOR[unit]
        interval = _interval_prefix(_INTERVAL_MAP[unit], "clickhouse")
        expression = (
            f"IF({expr} = {floor_fn}({expr}), {expr}, "
            f"{floor_fn}({expr} + {interval}))"
        )
    else:
        interval = _INTERVAL_MAP[unit]
        expression = (
            f"CASE WHEN {expr} = DATE_TRUNC('{unit}', {expr}) THEN {expr} "
            f"ELSE DATE_TRUNC('{unit}', {expr} + INTERVAL '{interval}') END"
        )
    return _project(state, expression, _alias(relation, f"ceil_{unit}", resolved))


@dispatch.register_operation("round", namespace="dt")
async def compile_round(state, column: str, unit: str) -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    resolved = _resolve_column(relation, column)
    unit = str(unit).lower()
    if unit not in _ROUND_HALF:
        raise OperationError(f"Unsupported round unit: {unit}")
    expr = _base_expr(metadata, relation, resolved)
    if relation.dialect == "clickhouse":
        half = _CH_ROUND_HALF[unit]
        half_sql = _interval_prefix(half, "clickhouse") if " " in half else f"INTERVAL {half}"
        expression = f"{_CH_FLOOR[unit]}({expr} + {half_sql})"
    else:
        half = _ROUND_HALF[unit]
        expression = f"DATE_TRUNC('{unit}', {expr} + INTERVAL '{half}')"
    return _project(state, expression, _alias(relation, f"round_{unit}", resolved))


@dispatch.register_operation("tz_localize", namespace="dt")
async def compile_tz_localize(
    state, column: str, tz: Optional[str],
    ambiguous: str = "raise", nonexistent: str = "raise",
) -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    resolved = _resolve_column(relation, column)
    expr = _base_expr(metadata, relation, resolved)
    suffix = f"tz_{tz or 'naive'}"
    if tz is None:
        expression = (
            f"CAST({expr} AS TIMESTAMP)"
            if relation.dialect != "clickhouse"
            else f"CAST({expr} AS DateTime)"
        )
    elif relation.dialect == "clickhouse":
        expression = f"toTimezone({expr}, {render_literal(tz, relation.dialect)})"
    else:
        expression = f"({expr} AT TIME ZONE {render_literal(tz, relation.dialect)})"
    return _project(state, expression, _alias(relation, suffix, resolved))


@dispatch.register_operation("tz_convert", namespace="dt")
async def compile_tz_convert(state, column: str, tz: Optional[str]) -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    resolved = _resolve_column(relation, column)
    expr = _base_expr(metadata, relation, resolved)
    suffix = f"tzconvert_{tz or 'naive'}"
    if relation.dialect == "clickhouse":
        expression = (
            f"toTimezone({expr}, 'UTC')" if tz is None
            else f"toTimezone({expr}, {render_literal(tz, relation.dialect)})"
        )
    elif tz is None:
        expression = f"({expr} AT TIME ZONE 'UTC')"
    else:
        sql_type = str(metadata.column_types.get(resolved, "")).lower()
        if "timestamptz" in sql_type or "with time zone" in sql_type:
            expression = f"({expr} AT TIME ZONE {render_literal(tz, relation.dialect)})"
        else:
            expression = (
                f"(({expr} AT TIME ZONE 'UTC') AT TIME ZONE "
                f"{render_literal(tz, relation.dialect)})"
            )
    return _project(state, expression, _alias(relation, suffix, resolved))


def _bool_stat(state, metadata, column, suffix, condition_fn) -> Relation:
    relation = state.relation
    resolved = _resolve_column(relation, column)
    expression = condition_fn(metadata, relation, resolved)
    return _project(state, expression, _alias(relation, suffix, resolved))


@dispatch.register_operation("days_in_month", namespace="dt")
async def compile_days_in_month(state, column: str) -> Relation:
    metadata = await _metadata(state)
    return _bool_stat(
        state, metadata, column, "days_in_month",
        lambda md, rel, col: _days_in_month_expr(md, rel, col),
    )


def _register_bool(op: str, builder):
    async def compiler(state, column: str) -> Relation:
        metadata = await _metadata(state)
        return _bool_stat(state, metadata, column, op, builder)

    compiler.__name__ = f"compile_dt_{op}"
    return compiler


def _day_expr(md, rel, col):
    return _extract_part(md, rel, col, "day")


def _month_expr(md, rel, col):
    return _extract_part(md, rel, col, "month")


def _dow_expr(md, rel, col):
    return _extract_part(md, rel, col, "dayofweek")


def _is_weekend(md, rel, col):
    return f"({_dow_expr(md, rel, col)} IN (0, 6))"


dispatch.register_operation("week_of_month", namespace="dt")(
    _register_bool(
        "week_of_month",
        lambda md, rel, col: (
            f"(FLOOR(({_day_expr(md, rel, col)} - 1) / 7.0) + 1)"
        ),
    )
)
dispatch.register_operation("is_month_start", namespace="dt")(
    _register_bool("is_month_start", lambda md, rel, col: f"({_day_expr(md, rel, col)} = 1)")
)
dispatch.register_operation("is_month_end", namespace="dt")(
    _register_bool(
        "is_month_end",
        lambda md, rel, col: (
            f"({_day_expr(md, rel, col)} = {_days_in_month_expr(md, rel, col)})"
        ),
    )
)
dispatch.register_operation("is_year_start", namespace="dt")(
    _register_bool(
        "is_year_start",
        lambda md, rel, col: (
            f"({_month_expr(md, rel, col)} = 1 AND {_day_expr(md, rel, col)} = 1)"
        ),
    )
)
dispatch.register_operation("is_year_end", namespace="dt")(
    _register_bool(
        "is_year_end",
        lambda md, rel, col: (
            f"({_month_expr(md, rel, col)} = 12 AND "
            f"{_day_expr(md, rel, col)} = {_days_in_month_expr(md, rel, col)})"
        ),
    )
)
dispatch.register_operation("is_quarter_start", namespace="dt")(
    _register_bool(
        "is_quarter_start",
        lambda md, rel, col: (
            f"({_month_expr(md, rel, col)} IN (1, 4, 7, 10) "
            f"AND {_day_expr(md, rel, col)} = 1)"
        ),
    )
)
dispatch.register_operation("is_quarter_end", namespace="dt")(
    _register_bool(
        "is_quarter_end",
        lambda md, rel, col: (
            f"({_month_expr(md, rel, col)} IN (3, 6, 9, 12) "
            f"AND {_day_expr(md, rel, col)} = {_days_in_month_expr(md, rel, col)})"
        ),
    )
)
dispatch.register_operation("is_weekend", namespace="dt")(
    _register_bool("is_weekend", _is_weekend)
)
dispatch.register_operation("is_weekday", namespace="dt")(
    _register_bool("is_weekday", lambda md, rel, col: f"(NOT {_is_weekend(md, rel, col)})")
)
dispatch.register_operation("is_business_day", namespace="dt")(
    _register_bool("is_business_day", lambda md, rel, col: f"(NOT {_is_weekend(md, rel, col)})")
)


@dispatch.register_operation("day_name", namespace="dt")
async def compile_day_name(state, column: str) -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    resolved = _resolve_column(relation, column)
    expr = _base_expr(metadata, relation, resolved)
    if relation.dialect == "postgres":
        expression = f"TO_CHAR({expr}, 'FMDay')"
    elif relation.dialect == "clickhouse":
        expression = f"formatDateTime({expr}, '%A')"
    else:
        expression = f"DAYNAME({expr})"
    return _project(state, expression, _alias(relation, "day_name", resolved))


@dispatch.register_operation("month_name", namespace="dt")
async def compile_month_name(state, column: str) -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    resolved = _resolve_column(relation, column)
    expr = _base_expr(metadata, relation, resolved)
    if relation.dialect == "postgres":
        expression = f"TO_CHAR({expr}, 'FMMonth')"
    elif relation.dialect == "clickhouse":
        expression = f"formatDateTime({expr}, '%B')"
    else:
        expression = f"MONTHNAME({expr})"
    return _project(state, expression, _alias(relation, "month_name", resolved))


@dispatch.register_operation("timestamp", namespace="dt")
async def compile_timestamp(state, column: str) -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    resolved = _resolve_column(relation, column)
    expr = _base_expr(metadata, relation, resolved)
    if relation.dialect == "clickhouse":
        expression = f"toUnixTimestamp({expr})"
    elif relation.dialect == "postgres":
        expression = f"EXTRACT(EPOCH FROM {expr})"
    else:
        expression = f"epoch(CAST({expr} AS TIMESTAMP))"
    return _project(state, expression, _alias(relation, "timestamp", resolved))


@dispatch.register_operation("from_timestamp", namespace="dt")
async def compile_from_timestamp(
    state,
    column: Optional[str] = None,
    value: Optional[float] = None,
    tz: Optional[str] = None,
) -> Relation:
    relation = state.relation
    if column is None and value is None:
        raise OperationError("Provide either column or value")
    if column is not None:
        resolved = _resolve_column(relation, column)
        base = _col(relation, resolved)
        suffix_original = resolved
    else:
        base = render_literal(value, relation.dialect)
        suffix_original = "value"
    if column is not None:
        base = (
            f"CAST({base} AS Float64)"
            if relation.dialect == "clickhouse"
            else f"CAST({base} AS DOUBLE PRECISION)"
        )
    if relation.dialect == "clickhouse":
        expression = f"fromUnixTimestamp({base})"
        if tz:
            expression = f"toTimezone({expression}, {render_literal(tz, relation.dialect)})"
    else:
        expression = f"TO_TIMESTAMP({base})"
        if tz:
            expression = f"({expression} AT TIME ZONE {render_literal(tz, relation.dialect)})"
    return _project(
        state,
        expression,
        _alias(relation, "fromtimestamp", suffix_original),
    )


@dispatch.register_operation("strftime", namespace="dt")
async def compile_strftime(state, column: str, fmt: str) -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    resolved = _resolve_column(relation, column)
    expr = _base_expr(metadata, relation, resolved)
    literal_fmt = render_literal(fmt, relation.dialect)
    if relation.dialect == "postgres":
        pg_fmt = _python_to_pg_format(fmt)
        expression = f"TO_CHAR({expr}, {render_literal(pg_fmt, relation.dialect)})"
    elif relation.dialect == "clickhouse":
        expression = f"formatDateTime({expr}, {literal_fmt})"
    else:
        expression = f"STRFTIME({literal_fmt}, {expr})"
    return _project(state, expression, _alias(relation, "strftime", resolved))


def _python_to_pg_format(fmt: str) -> str:
    mapping = {
        "%Y": "YYYY", "%m": "MM", "%d": "DD", "%H": "HH24",
        "%M": "MI", "%S": "SS", "%f": "US",
    }
    for py, sql in mapping.items():
        fmt = fmt.replace(py, sql)
    return fmt


@dispatch.register_operation("strptime", namespace="dt")
async def compile_strptime(state, column: str, fmt: str) -> Relation:
    relation = state.relation
    resolved = _resolve_column(relation, column)
    expr = _col(relation, resolved)
    if relation.dialect == "clickhouse":
        expression = f"parseDateTimeBestEffort(toString({expr}))"
    elif relation.dialect == "postgres":
        pg_fmt = _python_to_pg_format(fmt)
        expression = (
            f"TO_TIMESTAMP(CAST({expr} AS TEXT), "
            f"{render_literal(pg_fmt, relation.dialect)})"
        )
    else:
        expression = (
            f"STRPTIME(CAST({expr} AS VARCHAR), "
            f"{render_literal(fmt, relation.dialect)})"
        )
    return _project(state, expression, _alias(relation, "strptime", resolved))


@dispatch.register_operation("add", namespace="dt")
async def compile_add(state, column: str, interval: str) -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    resolved = _resolve_column(relation, column)
    expr = _base_expr(metadata, relation, resolved)
    if relation.dialect == "clickhouse":
        expression = _clickhouse_interval_op(expr, interval, 1)
    else:
        expression = f"({expr} + {_interval_prefix(interval, relation.dialect)})"
    return _project(state, expression, _alias(relation, "add", resolved))


@dispatch.register_operation("sub", namespace="dt")
async def compile_sub(state, column: str, interval: str) -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    resolved = _resolve_column(relation, column)
    expr = _base_expr(metadata, relation, resolved)
    if relation.dialect == "clickhouse":
        expression = _clickhouse_interval_op(expr, interval, -1)
    else:
        expression = f"({expr} - {_interval_prefix(interval, relation.dialect)})"
    return _project(state, expression, _alias(relation, "sub", resolved))


def _clickhouse_interval_op(expr: str, interval: str, sign: int) -> str:
    parts = str(interval).strip().split()
    if len(parts) != 2:
        raise OperationError(f"Unsupported interval: {interval!r}")
    num, unit = parts
    unit = unit.rstrip("s").upper()
    amount = f"({sign} * {num})" if sign < 0 else num
    return f"date_add({unit}, {amount}, {expr})"


@dispatch.register_operation("replace", namespace="dt")
async def compile_replace(state, column: str, **kwargs: Any) -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    resolved = _resolve_column(relation, column)
    allowed = {"year", "month", "day", "hour", "minute", "second"}
    for key in kwargs:
        if key not in allowed:
            raise OperationError(f"Unsupported field: {key}")
    expr = _base_expr(metadata, relation, resolved)
    parts = []
    for field in ("year", "month", "day", "hour", "minute", "second"):
        if field in kwargs and kwargs[field] is not None:
            parts.append(str(int(kwargs[field])))
        elif relation.dialect == "clickhouse":
            parts.append(f"{_CH_FIELD[field]}({expr})")
        else:
            parts.append(f"CAST(EXTRACT({field.upper()} FROM {expr}) AS INTEGER)")
    func = "makeDateTime" if relation.dialect == "clickhouse" else "MAKE_TIMESTAMP"
    expression = f"{func}({', '.join(parts)})"
    return _project(state, expression, _alias(relation, "replace", resolved))


@dispatch.register_operation("normalize", namespace="dt")
async def compile_normalize(state, column: str) -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    resolved = _resolve_column(relation, column)
    expr = _base_expr(metadata, relation, resolved)
    if relation.dialect == "clickhouse":
        expression = f"toStartOfDay({expr})"
    else:
        expression = f"DATE_TRUNC('day', {expr})"
    return _project(state, expression, _alias(relation, "normalize", resolved))


@dispatch.register_operation("diff", namespace="dt")
async def compile_diff(state, col1: str, col2: str, unit: str = "day") -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    left = _resolve_column(relation, col1)
    right = _resolve_column(relation, col2)
    unit = str(unit).lower()
    if unit not in _DIFF_DIVISORS:
        raise OperationError(f"Unsupported diff unit: {unit}")
    left_expr = _base_expr(metadata, relation, left)
    right_expr = _base_expr(metadata, relation, right)
    divisor = _DIFF_DIVISORS[unit]
    if relation.dialect == "clickhouse":
        expression = f"dateDiff('second', {left_expr}, {right_expr}) / {divisor}"
    elif relation.dialect == "duckdb":
        expression = f"epoch(CAST({right_expr} AS TIMESTAMP) - CAST({left_expr} AS TIMESTAMP)) / {divisor}"
    else:
        expression = f"EXTRACT(EPOCH FROM ({right_expr} - {left_expr})) / {divisor}"
    target = sanitize_identifier(
        f"dt_{left}_{right}_diff_{unit}", allow_qualified=False
    )
    return _project(state, expression, target)


@dispatch.register_operation("to_datetime", namespace="dt")
async def compile_to_datetime(
    state,
    column: str,
    format: Optional[str] = None,
    errors: str = "raise",
    unit: Optional[str] = None,
    tz: Optional[str] = None,
) -> Relation:
    if errors not in ("raise", "coerce"):
        raise OperationError("errors must be 'raise' or 'coerce'")
    relation = state.relation
    resolved = _resolve_column(relation, column)
    expr = _col(relation, resolved)
    if format is not None:
        if relation.dialect == "postgres":
            pg_fmt = _python_to_pg_format(format)
            expression = f"TO_TIMESTAMP({expr}, {render_literal(pg_fmt, relation.dialect)})"
        elif relation.dialect == "clickhouse":
            expression = f"parseDateTimeBestEffort({expr})"
        else:
            expression = f"STRPTIME({expr}, {render_literal(format, relation.dialect)})"
    elif unit is not None:
        unit = str(unit).lower()
        divisisors = {"s": 1, "ms": 1000, "us": 1000000}
        if unit not in divisisors:
            raise OperationError("Unsupported unit; use 's', 'ms' or 'us'")
        divisor = divisisors[unit]
        if relation.dialect == "clickhouse":
            expression = f"fromUnixTimestamp(CAST({expr} AS Float64) / {divisor})"
        else:
            expression = f"TO_TIMESTAMP(CAST({expr} AS DOUBLE PRECISION) / {divisor})"
    elif errors == "coerce":
        if relation.dialect == "duckdb":
            expression = f"TRY_CAST({expr} AS TIMESTAMP)"
        elif relation.dialect == "postgres":
            expression = (
                f"CASE WHEN TRIM({expr}::TEXT) ~ '^[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}' "
                f"THEN CAST({expr} AS TIMESTAMP) ELSE NULL END"
            )
        else:
            expression = f"parseDateTimeBestEffortOrNull(toString({expr}))"
    else:
        if relation.dialect == "clickhouse":
            expression = f"parseDateTimeBestEffort({expr})"
        else:
            expression = f"CAST({expr} AS TIMESTAMP)"
    if tz:
        if relation.dialect == "clickhouse":
            expression = f"toTimezone({expression}, {render_literal(tz, relation.dialect)})"
        else:
            expression = f"({expression} AT TIME ZONE {render_literal(tz, relation.dialect)})"
    return _project(state, expression, _alias(relation, "todatetime", resolved))


def _row_order(relation: Relation):
    if MF_IDX not in relation.columns:
        return None
    return [
        f"{_q(relation.dialect, '_src')}.{_q(relation.dialect, MF_IDX)} ASC"
    ]


def _filter_by(state, expression: str) -> Relation:
    relation = state.relation
    return filter_relation(
        relation,
        expression,
        order_by=_row_order(relation),
    )


@dispatch.register_operation("between", namespace="dt")
async def compile_between(state, column: str, start: str, end: str) -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    resolved = _resolve_column(relation, column)
    expr = _base_expr(metadata, relation, resolved)
    start_sql = render_literal(_coerce_dt(start), relation.dialect)
    end_sql = render_literal(_coerce_dt(end), relation.dialect)
    return _filter_by(state, f"{expr} BETWEEN {start_sql} AND {end_sql}")


@dispatch.register_operation("before", namespace="dt")
async def compile_before(state, column: str, value: str) -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    resolved = _resolve_column(relation, column)
    expr = _base_expr(metadata, relation, resolved)
    value_sql = render_literal(_coerce_dt(value), relation.dialect)
    return _filter_by(state, f"{expr} < {value_sql}")


@dispatch.register_operation("after", namespace="dt")
async def compile_after(state, column: str, value: str) -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    resolved = _resolve_column(relation, column)
    expr = _base_expr(metadata, relation, resolved)
    value_sql = render_literal(_coerce_dt(value), relation.dialect)
    return _filter_by(state, f"{expr} > {value_sql}")


@dispatch.register_operation("select_year", namespace="dt")
async def compile_select_year(state, column: str, values: Any) -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    resolved = _resolve_column(relation, column)
    items = values if isinstance(values, (list, tuple)) else [values]
    if not items:
        raise OperationError("values must not be empty")
    try:
        nums = [int(item) for item in items]
    except (TypeError, ValueError) as exc:
        raise OperationError("values must be integers") from exc
    year_expr = _extract_part(metadata, relation, resolved, "year")
    return _filter_by(state, f"{year_expr} IN ({', '.join(str(n) for n in nums)})")


@dispatch.register_operation("select_month", namespace="dt")
async def compile_select_month(state, column: str, values: Any) -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    resolved = _resolve_column(relation, column)
    items = values if isinstance(values, (list, tuple)) else [values]
    if not items:
        raise OperationError("values must not be empty")
    try:
        nums = [int(item) for item in items]
    except (TypeError, ValueError) as exc:
        raise OperationError("values must be integers") from exc
    if any(month < 1 or month > 12 for month in nums):
        raise OperationError(f"months must be 1..12, got {values!r}")
    month_expr = _extract_part(metadata, relation, resolved, "month")
    return _filter_by(
        state, f"{month_expr} IN ({', '.join(str(n) for n in nums)})"
    )


@dispatch.register_operation("add_offset", namespace="dt")
async def compile_add_offset(
    state,
    column: str,
    years: int = 0,
    quarters: int = 0,
    months: int = 0,
    weeks: int = 0,
    days: int = 0,
    business_day: bool = False,
) -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    resolved = _resolve_column(relation, column)
    for name, value in (
        ("years", years), ("quarters", quarters), ("months", months),
        ("weeks", weeks), ("days", days),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise OperationError(f"{name} must be an integer")
    if not isinstance(business_day, bool):
        raise OperationError("business_day must be a bool")
    if business_day and any((years, quarters, months, weeks)):
        raise OperationError("business_day offsets only combine with 'days'")
    expr = _base_expr(metadata, relation, resolved)
    if business_day:
        if relation.dialect == "clickhouse":
            raise OperationError("business_day offsets are not supported for ClickHouse")
        dow = f"EXTRACT(DOW FROM {expr})"
        if days >= 0:
            roll = f"(CASE WHEN {dow} = 6 THEN 2 WHEN {dow} = 0 THEN 1 ELSE 0 END)"
            rolled = f"({expr} + {roll} * INTERVAL '1 day')"
            kk = f"GREATEST({days} - (CASE WHEN {dow} IN (0, 6) THEN 1 ELSE 0 END), 0)"
            w = f"((EXTRACT(DOW FROM {rolled}) + 6) % 7)"
            expression = (
                f"({rolled} + (({kk}) + 2 * FLOOR((({w}) + ({kk})) / 5)) "
                f"* INTERVAL '1 day')"
            )
        else:
            m = abs(days)
            rollback = f"(CASE WHEN {dow} = 6 THEN 1 WHEN {dow} = 0 THEN 2 ELSE 0 END)"
            rolled = f"({expr} - {rollback} * INTERVAL '1 day')"
            kk = f"GREATEST({m} - (CASE WHEN {dow} IN (0, 6) THEN 1 ELSE 0 END), 0)"
            wrev = f"(4 - ((EXTRACT(DOW FROM {rolled}) + 6) % 7))"
            expression = (
                f"({rolled} - (({kk}) + 2 * FLOOR((({wrev}) + ({kk})) / 5)) "
                f"* INTERVAL '1 day')"
            )
    else:
        terms = []
        if years:
            terms.append(f"INTERVAL '{years} years'")
        if quarters:
            terms.append(f"INTERVAL '{quarters * 3} months'")
        if months:
            terms.append(f"INTERVAL '{months} months'")
        if weeks:
            terms.append(f"INTERVAL '{weeks} weeks'")
        if days:
            terms.append(f"INTERVAL '{days} days'")
        if not terms:
            raise OperationError("at least one offset unit must be non-zero")
        if relation.dialect == "clickhouse":
            expression = expr
            for term in terms:
                inner = term[len("INTERVAL '"):-1]
                expression = f"({expression} + {_interval_prefix(inner, 'clickhouse')})"
        else:
            expression = "(" + expr + "".join(f" + {term}" for term in terms) + ")"
    return _project(state, expression, _alias(relation, "offset", resolved))


def _parse_freq(freq: str) -> str:
    key = str(freq).strip()
    if key == "MS":
        return "month"
    key = key.lower()
    if key not in _FREQ_ALIASES:
        raise OperationError(f"Unsupported freq: {freq!r}")
    return _FREQ_ALIASES[key]


def _resample_specs(agg, value_columns, relation):
    if isinstance(agg, dict):
        specs = []
        for col, fns in agg.items():
            resolved = _resolve_column(relation, col)
            for fn in (fns if isinstance(fns, (list, tuple)) else [fns]):
                fn = str(fn).lower()
                if fn not in _RESAMPLE_AGGS:
                    raise OperationError(f"Unsupported agg: {fn!r}")
                specs.append((f"{resolved}_{fn}", fn, resolved))
        if not specs:
            raise OperationError("agg dict must not be empty")
        return specs
    funcs = [agg] if isinstance(agg, str) else list(agg)
    specs = []
    for fn in funcs:
        fn = str(fn).lower()
        if fn not in _RESAMPLE_AGGS:
            raise OperationError(f"Unsupported agg: {fn!r}")
        if fn == "count" and value_columns is None:
            specs.append(("value", "count", None))
            continue
        if value_columns is None:
            raise OperationError(f"value_columns required for agg {fn!r}")
        cols = (
            value_columns
            if isinstance(value_columns, (list, tuple))
            else [value_columns]
        )
        for col in cols:
            resolved = _resolve_column(relation, col)
            name = "value" if len(funcs) == 1 and len(cols) == 1 else f"{resolved}_{fn}"
            specs.append((name, fn, resolved))
    if not specs:
        raise OperationError("agg must not be empty")
    return specs


@dispatch.register_operation("resample", namespace="dt")
async def compile_resample(
    state,
    column: str,
    freq: str,
    agg: Any = "count",
    value_columns: Any = None,
    group_by: Any = None,
    label: str = "left",
    closed: str = "left",
) -> Relation:
    metadata = await _metadata(state)
    relation = state.relation
    resolved = _resolve_column(relation, column)
    unit = _parse_freq(freq)
    if label not in ("left", "right"):
        raise OperationError("label must be 'left' or 'right'")
    if closed not in ("left", "right"):
        raise OperationError("closed must be 'left' or 'right'")
    groups = (
        [_resolve_column(relation, g) for g in group_by]
        if isinstance(group_by, (list, tuple))
        else ([_resolve_column(relation, group_by)] if group_by else [])
    )
    specs = _resample_specs(agg, value_columns, relation)
    dialect = relation.dialect
    expr = _base_expr(metadata, relation, resolved)
    if dialect == "clickhouse":
        bucket = f"date_trunc('{unit}', {expr})"
        if label == "right":
            bucket = f"({bucket} + {_interval_prefix(_INTERVAL_MAP[unit], dialect)})"
    else:
        bucket = f"DATE_TRUNC('{unit}', {expr})"
        if label == "right":
            bucket = f"({bucket} + {_interval_prefix(_INTERVAL_MAP[unit], dialect)})"
    select_items = [f"{bucket} AS {_q(dialect, resolved)}"]
    select_items += [_col(relation, group) for group in groups]
    group_items = [bucket] + [_col(relation, group) for group in groups]
    for out_name, func, col in specs:
        qname = _q(dialect, sanitize_identifier(out_name, allow_qualified=False))
        if func == "count" and col is None:
            select_items.append(f"COUNT(*) AS {qname}")
        else:
            col_expr = _col(relation, col)
            if func == "mean":
                agg_expr = f"AVG({col_expr})"
            elif func == "median":
                if dialect == "postgres":
                    agg_expr = f"PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY {col_expr})"
                elif dialect == "clickhouse":
                    agg_expr = f"quantile(0.5)({col_expr})"
                else:
                    agg_expr = f"MEDIAN({col_expr})"
            elif func == "std":
                agg_expr = (
                    f"stddevPop({col_expr})"
                    if dialect == "clickhouse"
                    else f"STDDEV_POP({col_expr})"
                )
            else:
                agg_expr = f"{func.upper()}({col_expr})"
            select_items.append(f"{agg_expr} AS {qname}")
    group_sql = ", ".join(group_items)
    sql = (
        f'SELECT {", ".join(select_items)} FROM ({relation.sql}) AS "_src" '
        f"GROUP BY {group_sql} ORDER BY {group_sql}"
    )
    output_cols = (
        (resolved,)
        + tuple(groups)
        + tuple(spec[0] for spec in specs)
    )
    return Relation(finalize_sql(sql), columns=output_cols, dialect=dialect)


@dispatch.register_operation("asfreq", namespace="dt")
async def compile_asfreq(
    state,
    column: str,
    freq: str,
    method: Optional[str] = None,
) -> Relation:
    relation = state.relation
    resolved = _resolve_column(relation, column)
    unit = _parse_freq(freq)
    if method not in (None, "ffill", "bfill"):
        raise OperationError("method must be None, 'ffill' or 'bfill'")
    if method is not None:
        raise OperationError(
            "asfreq method fill is not supported in sql_builder mode"
        )
    dialect = relation.dialect
    if dialect == "clickhouse":
        raise OperationError("asfreq is not supported for ClickHouse in sql_builder mode")
    other_cols = [
        str(col) for col in relation.columns
        if col not in (resolved, MF_IDX)
    ]
    lo_expr = f"{_q(dialect, '_lo')}.{_q(dialect, resolved)}"
    hi_expr = f"{_q(dialect, '_hi')}.{_q(dialect, resolved)}"
    join_cond = (
        f"DATE_TRUNC('{unit}', {_q(dialect, '_s')}.{_q(dialect, resolved)}) "
        f"= g.bucket"
    )
    if dialect == "duckdb":
        grid = (
            f"(SELECT UNNEST(generate_series(DATE_TRUNC('{unit}', "
            f"(SELECT MIN({lo_expr}) FROM ({relation.sql}) AS \"_lo\")), "
            f"(SELECT MAX({hi_expr}) FROM ({relation.sql}) AS \"_hi\"), "
            f"INTERVAL '1 {unit}')) AS bucket)"
        )
    else:
        grid = (
            f"(SELECT generate_series(DATE_TRUNC('{unit}', "
            f"(SELECT MIN({lo_expr}) FROM ({relation.sql}) AS \"_lo\")), "
            f"(SELECT MAX({hi_expr}) FROM ({relation.sql}) AS \"_hi\"), "
            f"INTERVAL '1 {unit}') AS bucket)"
        )
    select_items = [f"g.bucket AS {_q(dialect, resolved)}"]
    for col in other_cols:
        select_items.append(
            f'"_s".{_q(dialect, col)} AS {_q(dialect, col)}'
        )
    sql = (
        f"SELECT {', '.join(select_items)} FROM {grid} AS g "
        f'LEFT JOIN ({relation.sql}) AS "_s" ON {join_cond} '
        f"ORDER BY g.bucket"
    )
    return Relation(
        finalize_sql(sql),
        columns=(resolved, *other_cols),
        dialect=dialect,
    )
