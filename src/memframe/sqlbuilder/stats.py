"""Compile statistics operations into standalone SQL queries."""

from __future__ import annotations

from typing import Any, List, Optional

from memframe.core.indexing import MF_IDX, assert_user_column, visible_columns
from memframe.exceptions import ConfigurationError, OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.expressions import sanitize_identifier
from memframe.sqlbuilder.query import (
    Relation,
    select_expressions,
    with_generated_column,
)
from memframe.sqlbuilder.render import finalize_sql, quote_identifier, render_literal

_ALLOWED = {
    "count": {"numeric", "categorical", "datetime"},
    "min": {"numeric", "datetime"},
    "max": {"numeric", "datetime"},
    "mean": {"numeric", "datetime"},
    "median": {"numeric", "datetime"},
    "sum": {"numeric"},
    "std": {"numeric"},
    "var": {"numeric"},
    "sem": {"numeric"},
    "mad": {"numeric"},
    "iqr": {"numeric"},
    "range": {"numeric"},
    "skew": {"numeric"},
    "kurtosis": {"numeric"},
    "entropy": {"numeric", "categorical"},
    "quantile": {"numeric"},
    "autocorr": {"numeric"},
    "coefficient_of_variation": {"numeric"},
    "outliers_iqr": {"numeric"},
    "outliers_zscore": {"numeric"},
    "mode": {"numeric", "categorical"},
    "unique": {"numeric", "categorical"},
    "nunique": {"numeric", "categorical", "datetime"},
    "value_counts": {"numeric", "categorical", "datetime"},
    "proportions": {"categorical"},
}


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


def _classify(sql_type: Any) -> str:
    if not sql_type:
        return "categorical"
    base = str(sql_type).strip().lower()
    while base.endswith(")") and (
        base.startswith("nullable(") or base.startswith("lowcardinality(")
    ):
        base = base.split("(", 1)[1][:-1].strip()
    base = base.split("(", 1)[0].strip()
    if base == "interval" or base in ("bool", "boolean"):
        return "categorical"
    if base.startswith(("timestamp", "datetime", "date", "time")):
        return "datetime"
    if base.startswith((
        "int", "uint", "bigint", "smallint", "tinyint", "mediumint",
        "hugeint", "float", "double", "real", "decimal", "numeric",
        "money", "serial", "number",
    )):
        return "numeric"
    return "categorical"


def _family(metadata, column: str) -> str:
    if column in metadata.column_types:
        return _classify(metadata.column_types[column])
    return "numeric"


def _fn(name: str, dialect: str) -> str:
    if dialect == "clickhouse":
        return {
            "STDDEV_POP": "stddevPop",
            "VAR_POP": "varPop",
            "STDDEV_SAMP": "stddevSamp",
            "SQRT": "sqrt",
            "AVG": "avg",
            "ABS": "abs",
            "SUM": "sum",
            "LN": "log",
            "EXP": "exp",
            "CORR": "corr",
            "COUNT": "count",
            "POWER": "power",
        }.get(name, name.lower())
    if dialect == "postgres":
        return name
    return name


def _double_cast(dialect: str, expr: str) -> str:
    if dialect == "clickhouse":
        return f"toFloat64({expr})"
    if dialect == "postgres":
        return f"CAST({expr} AS DOUBLE PRECISION)"
    return f"CAST({expr} AS DOUBLE)"


def _median(dialect: str, expr: str) -> str:
    if dialect == "postgres":
        return f"PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY {expr})"
    if dialect == "clickhouse":
        return f"quantile(0.5)({expr})"
    return f"MEDIAN({expr})"


def _quantile(dialect: str, expr: str, qt: float) -> str:
    if dialect == "postgres":
        return f"PERCENTILE_CONT({qt}) WITHIN GROUP (ORDER BY {expr})"
    if dialect == "clickhouse":
        return f"quantile({qt})({expr})"
    return f"QUANTILE_CONT({expr}, {qt})"


def _epoch(dialect: str, expr: str) -> str:
    if dialect == "clickhouse":
        return f"toUnixTimestamp({expr})"
    if dialect == "postgres":
        return f"EXTRACT(EPOCH FROM {expr})"
    return f"epoch(CAST({expr} AS TIMESTAMP))"


def _from_epoch(dialect: str, expr: str) -> str:
    if dialect == "clickhouse":
        return f"toDateTime({expr})"
    if dialect == "postgres":
        return f"to_timestamp({expr})"
    return f"TO_TIMESTAMP({expr})"


def _lag(dialect: str, expr: str, lag: int) -> str:
    if dialect == "clickhouse":
        return f"lagInFrame({expr}, {lag})"
    return f"LAG({expr}, {lag})"


def _alias(relation: Relation, name: str) -> str:
    return f"{_q(relation.dialect, '_src')}.{_q(relation.dialect, name)}"


def _target_columns(state, column, op, *, metadata=None):
    relation = state.relation
    if column is not None:
        resolved = _resolve_column(relation, column)
        family = _family(metadata, resolved) if metadata is not None else "numeric"
        if family not in _ALLOWED[op]:
            raise OperationError(
                f"{op} needs one of {sorted(_ALLOWED[op])}; "
                f"'{resolved}' is {family}"
            )
        return [resolved]
    chosen = []
    for col in visible_columns(relation.columns):
        family = _family(metadata, str(col)) if metadata is not None else "numeric"
        if family in _ALLOWED[op]:
            chosen.append(str(col))
    if not chosen:
        raise OperationError(f"{op} found no compatible columns")
    return chosen


def _scalar_relation(state, expressions: List[str], columns: List[str], *, where: Optional[str] = None) -> Relation:
    relation = state.relation
    dialect = relation.dialect
    # Aggregate expressions already reference the wrapped subquery alias _src.
    wrapped = select_expressions(
        relation,
        [f"{expr} AS {_q(dialect, name)}" for expr, name in zip(expressions, columns)],
        columns=columns,
        where=where,
    )
    return wrapped


async def _metadata(state):
    return await state.context.source_metadata()


def _simple_aggregate_expr(state, op: str, col: str, family: str) -> str:
    dialect = state.relation.dialect
    expr = _alias(state.relation, col)
    if op == "count":
        return f"COUNT({expr})"
    if op == "min":
        return f"MIN({expr})"
    if op == "max":
        return f"MAX({expr})"
    if op in {"mean", "median"}:
        if family == "datetime":
            epoch = _epoch(dialect, expr)
            agg = f"AVG({epoch})" if op == "mean" else _median(dialect, epoch)
            return _from_epoch(dialect, agg)
        return f"AVG({expr})" if op == "mean" else _median(dialect, expr)
    if op == "sum":
        return f"SUM({expr})"
    if op == "std":
        return f"{_fn('STDDEV_POP', dialect)}({expr})"
    if op == "var":
        return f"{_fn('VAR_POP', dialect)}({expr})"
    if op == "sem":
        return (
            f"{_fn('STDDEV_SAMP', dialect)}({expr}) / "
            f"{_fn('SQRT', dialect)}({_fn('COUNT', dialect)}({expr}))"
        )
    if op == "range":
        return f"MAX({expr}) - MIN({expr})"
    if op == "iqr":
        q1 = _quantile(dialect, expr, 0.25)
        q3 = _quantile(dialect, expr, 0.75)
        return f"{q3} - {q1}"
    if op == "coefficient_of_variation":
        return (
            f"{_fn('STDDEV_POP', dialect)}({expr}) / "
            f"{_fn('AVG', dialect)}({expr})"
        )
    if op == "nunique":
        return f"COUNT(DISTINCT {expr})"
    if op == "mad":
        avg_inner = f"{_q(dialect, '_src_avg')}.{_q(dialect, col)}"
        return (
            f"{_fn('AVG', dialect)}({_fn('ABS', dialect)}("
            f"{expr} - (SELECT {_fn('AVG', dialect)}({avg_inner}) "
            f"FROM ({state.relation.sql}) AS \"_src_avg\")))"
        )
    if op == "skew":
        if dialect == "duckdb":
            return f"SKEWNESS({expr})"
        col_expr = _double_cast(dialect, expr)
        inner_expr = _double_cast(
            dialect, f"{_q(dialect, '_s')}.{_q(dialect, col)}"
        )
        return (
            f"{_fn('AVG', dialect)}({_fn('POWER', dialect)}("
            f"{col_expr} - (SELECT {_fn('AVG', dialect)}({inner_expr}) "
            f"FROM ({state.relation.sql}) AS \"_s\"), 3))"
        )
    if op == "kurtosis":
        if dialect == "duckdb":
            return f"KURTOSIS({expr})"
        col_expr = _double_cast(dialect, expr)
        inner_expr = _double_cast(
            dialect, f"{_q(dialect, '_s')}.{_q(dialect, col)}"
        )
        return (
            f"{_fn('AVG', dialect)}({_fn('POWER', dialect)}("
            f"{col_expr} - (SELECT {_fn('AVG', dialect)}({inner_expr}) "
            f"FROM ({state.relation.sql}) AS \"_s\"), 4))"
        )
    raise OperationError(f"Unsupported simple aggregate: {op}")


@dispatch.register_operation("count")
async def compile_count(state, column: Optional[str] = None) -> Relation:
    metadata = await _metadata(state)
    cols = _target_columns(state, column, "count", metadata=metadata)
    names = [cols[0]] if column is not None else cols
    exprs = [_simple_aggregate_expr(state, "count", c, _family(metadata, c)) for c in cols]
    return _scalar_relation(state, exprs, names)


def _register_simple(op: str):
    async def compiler(state, column: Optional[str] = None) -> Relation:
        metadata = await _metadata(state)
        cols = _target_columns(state, column, op, metadata=metadata)
        names = [op if column is not None else c for c in cols]
        exprs = [
            _simple_aggregate_expr(state, op, c, _family(metadata, c))
            for c in cols
        ]
        return _scalar_relation(state, exprs, names)

    compiler.__name__ = f"compile_{op}"
    return compiler


for _op in (
    "min", "max", "mean", "median", "sum", "std", "var", "sem", "mad",
    "iqr", "range", "skew", "kurtosis", "nunique", "coefficient_of_variation",
):
    dispatch.register_operation(_op)(_register_simple(_op))


@dispatch.register_operation("entropy")
async def compile_entropy(state, column: Optional[str] = None) -> Relation:
    metadata = await _metadata(state)
    cols = _target_columns(state, column, "entropy", metadata=metadata)
    dialect = state.relation.dialect
    exprs = []
    for col in cols:
        expr = (
            f"-SUM((c.cnt * 1.0 / t.tot) * "
            f"{_fn('LN', dialect)}(c.cnt * 1.0 / t.tot))"
        )
        # Build per-column subquery manually because it needs grouped counts.
        sub = (
            f"WITH counts AS (SELECT {expr_col(state.relation, col)} AS v, COUNT(*) AS cnt "
            f"FROM ({state.relation.sql}) AS \"_src_g\" WHERE {expr_col(state.relation, col)} IS NOT NULL "
            f"GROUP BY {expr_col(state.relation, col)}), "
            f"total AS (SELECT SUM(cnt) AS tot FROM counts) "
            f"SELECT {expr} FROM counts c CROSS JOIN total t"
        )
        exprs.append(sub)
    if len(exprs) == 1:
        return Relation(finalize_sql(exprs[0]), columns=(cols[0] if column is None else "entropy",), dialect=dialect)
    branches = []
    for col, sub in zip(cols, exprs):
        branches.append(
            f'SELECT {render_literal(col, dialect)} AS "column", ({sub}) AS "value"'
        )
    return Relation(finalize_sql(" UNION ALL ".join(branches)), columns=("column", "value"), dialect=dialect)


def expr_col(relation: Relation, col: str) -> str:
    return f"{_q(relation.dialect, '_src_g')}.{_q(relation.dialect, col)}"


@dispatch.register_operation("quantile")
async def compile_quantile(state, column: Optional[str] = None, q: Optional[List[float]] = None) -> Relation:
    metadata = await _metadata(state)
    cols = _target_columns(state, column, "quantile", metadata=metadata)
    if column is None and len(cols) > 1:
        # Keep a deterministic single result set for multiple columns.
        cols = [cols[0]]
    col = cols[0]
    dialect = state.relation.dialect
    quantiles = [0.25, 0.5, 0.75] if q is None else [float(item) for item in q]
    if not quantiles:
        raise OperationError("q must contain at least one quantile")
    expr = _alias(state.relation, col)
    exprs = []
    names = []
    for qt in quantiles:
        name = f"p_{int(qt * 100)}"
        exprs.append(_quantile(dialect, expr, qt))
        names.append(name)
    return _scalar_relation(state, exprs, names)


@dispatch.register_operation("autocorr")
async def compile_autocorr(state, column: Optional[str] = None, lag: int = 1) -> Relation:
    if isinstance(lag, bool) or not isinstance(lag, int):
        raise OperationError("lag must be an integer")
    metadata = await _metadata(state)
    cols = _target_columns(state, column, "autocorr", metadata=metadata)
    col = cols[0]
    dialect = state.relation.dialect
    qcol = _q(dialect, col)
    relation_sql = state.relation.sql
    lag_expr = _lag(dialect, qcol, lag)
    sql = (
        f"WITH lagged AS (SELECT {qcol} AS cur, {lag_expr} OVER (ORDER BY "
        f"{_q(dialect, MF_IDX)} ASC) AS prev FROM ({relation_sql}) AS \"_src\") "
        f"SELECT {_fn('CORR', dialect)}(cur, prev) AS \"autocorr\" "
        f"FROM lagged WHERE cur IS NOT NULL AND prev IS NOT NULL"
    )
    return Relation(finalize_sql(sql), columns=("autocorr",), dialect=dialect)


@dispatch.register_operation("outliers_iqr")
async def compile_outliers_iqr(state, column: Optional[str] = None) -> Relation:
    metadata = await _metadata(state)
    cols = _target_columns(state, column, "outliers_iqr", metadata=metadata)
    col = cols[0]
    dialect = state.relation.dialect
    expr = _alias(state.relation, col)
    q1 = _quantile(dialect, expr, 0.25)
    q3 = _quantile(dialect, expr, 0.75)
    sql = (
        f'SELECT "_q".q1, "_q".q3, ("_q".q3 - "_q".q1) AS "iqr", '
        f'("_q".q1 - 1.5 * ("_q".q3 - "_q".q1)) AS "lower_bound", '
        f'("_q".q3 + 1.5 * ("_q".q3 - "_q".q1)) AS "upper_bound" '
        f'FROM (SELECT {q1} AS q1, {q3} AS q3 FROM ({state.relation.sql}) AS "_src") AS "_q"'
    )
    return Relation(finalize_sql(sql), columns=("q1", "q3", "iqr", "lower_bound", "upper_bound"), dialect=dialect)


@dispatch.register_operation("outliers_zscore")
async def compile_outliers_zscore(state, column: Optional[str] = None, threshold: float = 3.0) -> Relation:
    metadata = await _metadata(state)
    cols = _target_columns(state, column, "outliers_zscore", metadata=metadata)
    col = cols[0]
    dialect = state.relation.dialect
    expr = _alias(state.relation, col)
    fn = _fn("STDDEV_POP", dialect)
    threshold_sql = render_literal(threshold, dialect)
    sql = (
        f'SELECT "_z".mean, "_z".std, {threshold_sql} AS "threshold", '
        f'("_z".mean - {threshold_sql} * "_z".std) AS "lower_bound", '
        f'("_z".mean + {threshold_sql} * "_z".std) AS "upper_bound" '
        f'FROM (SELECT {_fn("AVG", dialect)}({expr}) AS mean, {fn}({expr}) AS std '
        f'FROM ({state.relation.sql}) AS "_src") AS "_z"'
    )
    return Relation(
        finalize_sql(sql),
        columns=("mean", "std", "threshold", "lower_bound", "upper_bound"),
        dialect=dialect,
    )


@dispatch.register_operation("mode")
async def compile_mode(state, column: Optional[str] = None, top_n: int = 1) -> Relation:
    metadata = await _metadata(state)
    cols = _target_columns(state, column, "mode", metadata=metadata)
    col = cols[0]
    dialect = state.relation.dialect
    expr = _alias(state.relation, col)
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n <= 0:
        raise OperationError("top_n must be a positive integer")
    sql = (
        f'SELECT {expr} AS "mode", COUNT(*) AS "freq" '
        f'FROM ({state.relation.sql}) AS "_src" '
        f'WHERE {expr} IS NOT NULL GROUP BY {expr} '
        f'ORDER BY "freq" DESC LIMIT {top_n}'
    )
    return Relation(finalize_sql(sql), columns=("mode", "freq"), dialect=dialect)


@dispatch.register_operation("unique")
async def compile_unique(state, column: Optional[str] = None) -> Relation:
    metadata = await _metadata(state)
    cols = _target_columns(state, column, "unique", metadata=metadata)
    dialect = state.relation.dialect
    if column is None and len(cols) > 1:
        branches = [
            f'SELECT {render_literal(col, dialect)} AS "column", {_q(dialect, col)} AS "value" '
            f'FROM ({state.relation.sql}) AS "_src" WHERE {_q(dialect, col)} IS NOT NULL'
            for col in cols
        ]
        sql = " UNION ALL ".join(branches) + ' ORDER BY "column", "value"'
        return Relation(finalize_sql(sql), columns=("column", "value"), dialect=dialect)
    col = cols[0]
    expr = _q(dialect, col)
    sql = (
        f'SELECT DISTINCT {expr} AS "value" FROM ({state.relation.sql}) AS "_src" '
        f'WHERE {expr} IS NOT NULL ORDER BY "value"'
    )
    return Relation(finalize_sql(sql), columns=("value",), dialect=dialect)


@dispatch.register_operation("value_counts")
async def compile_value_counts(
    state, column: Optional[str] = None, top_n: int = 10
) -> Relation:
    metadata = await _metadata(state)
    cols = _target_columns(state, column, "value_counts", metadata=metadata)
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n <= 0:
        raise OperationError("top_n must be a positive integer")
    dialect = state.relation.dialect
    col = cols[0]
    expr = _alias(state.relation, col)
    sql = (
        f'SELECT {expr} AS "value", COUNT(*) AS "count" '
        f'FROM ({state.relation.sql}) AS "_src" WHERE {expr} IS NOT NULL '
        f'GROUP BY {expr} ORDER BY "count" DESC LIMIT {top_n}'
    )
    return Relation(finalize_sql(sql), columns=("value", "count"), dialect=dialect)


@dispatch.register_operation("proportions")
async def compile_proportions(state, column: Optional[str] = None) -> Relation:
    metadata = await _metadata(state)
    cols = _target_columns(state, column, "proportions", metadata=metadata)
    col = cols[0]
    dialect = state.relation.dialect
    expr = _alias(state.relation, col)
    total = (
        f"(SELECT COUNT(*) FROM ({state.relation.sql}) AS \"_t\" "
        f"WHERE {_q(dialect, '_t')}.{_q(dialect, col)} IS NOT NULL)"
    )
    sql = (
        f'SELECT {expr} AS "category", COUNT(*) AS "cnt", '
        f'(COUNT(*) * 1.0 / {total}) AS "proportion" '
        f'FROM ({state.relation.sql}) AS "_src" WHERE {expr} IS NOT NULL '
        f'GROUP BY {expr} ORDER BY "cnt" DESC'
    )
    return Relation(finalize_sql(sql), columns=("category", "cnt", "proportion"), dialect=dialect)


@dispatch.register_operation("corr")
async def compile_corr(state, columns: Optional[List[str]] = None) -> Relation:
    metadata = await _metadata(state)
    return _assoc_matrix(state, columns, "corr", metadata)


@dispatch.register_operation("cov")
async def compile_cov(state, columns: Optional[List[str]] = None) -> Relation:
    metadata = await _metadata(state)
    return _assoc_matrix(state, columns, "cov", metadata)


def _assoc_matrix(state, columns, kind: str, metadata) -> Relation:
    relation = state.relation
    dialect = relation.dialect
    if columns is None:
        names = [
            str(col) for col in visible_columns(relation.columns)
            if (metadata is not None and _family(metadata, str(col)) == "numeric")
        ]
        if not names:
            names = [str(col) for col in visible_columns(relation.columns)]
    else:
        names = [_resolve_column(relation, c) for c in columns]
    if not names:
        raise OperationError("corr/cov needs at least one numeric column")
    cast = lambda col: _double_cast(dialect, _alias(relation, col))  # noqa: E731
    fn = "CORR" if kind == "corr" else "COVAR_SAMP"
    if dialect == "clickhouse":
        fn = "corr" if kind == "corr" else "covarSamp"
    branches = []
    for row_col in names:
        vals = ", ".join(
            f'{_fn(fn, dialect)}({cast(row_col)}, {cast(col)}) AS {_q(dialect, col)}'
            for col in names
        )
        branches.append(
            f'SELECT {render_literal(row_col, dialect)} AS "_index", {vals} '
            f'FROM ({relation.sql}) AS "_src"'
        )
    sql = " UNION ALL ".join(branches)
    return Relation(
        finalize_sql(sql),
        columns=("_index", *names),
        dialect=dialect,
    )


@dispatch.register_operation("datetime_diff")
async def compile_datetime_diff(state, column: str, new_table: str = None) -> Relation:
    relation = state.relation
    resolved = _resolve_column(relation, column)
    dialect = relation.dialect
    target = sanitize_identifier(f"{resolved}__diff_seconds", allow_qualified=False)
    epoch = _epoch(dialect, _alias(relation, resolved))
    lag = _lag(dialect, epoch, 1)
    expression = f"({epoch} - {lag} OVER (ORDER BY {_alias(relation, resolved)}))"
    return with_generated_column(relation, expression, target)


@dispatch.register_operation("time_delta_stats")
async def compile_time_delta_stats(state, column: str) -> Relation:
    relation = state.relation
    resolved = _resolve_column(relation, column)
    dialect = relation.dialect
    qcol = _q(dialect, resolved)
    epoch_b = _epoch(dialect, f'b.{qcol}')
    epoch_a = _epoch(dialect, f'a.{qcol}')
    median_expr = _median(dialect, "d")
    sql = (
        f"WITH ordered AS (SELECT {qcol}, ROW_NUMBER() OVER (ORDER BY {qcol}) AS rn "
        f"FROM ({relation.sql}) AS \"_src\" WHERE {_alias(relation, resolved)} IS NOT NULL), "
        f"diffs AS (SELECT ({epoch_b} - {epoch_a}) AS d FROM ordered a "
        f"JOIN ordered b ON a.rn + 1 = b.rn) "
        f"SELECT COUNT(d) AS cnt, MIN(d) AS min_d, MAX(d) AS max_d, "
        f"AVG(d) AS avg_d, {median_expr} AS median_d, "
        f"{_fn('STDDEV_POP', dialect)}(d) AS std_d "
        f"FROM diffs WHERE d IS NOT NULL"
    )
    return Relation(
        finalize_sql(sql),
        columns=("cnt", "min_d", "max_d", "avg_d", "median_d", "std_d"),
        dialect=dialect,
    )


@dispatch.register_operation("event_rate")
async def compile_event_rate(state, column: str, unit: str = "day") -> Relation:
    relation = state.relation
    resolved = _resolve_column(relation, column)
    dialect = relation.dialect
    units = {"second": 1, "minute": 60, "hour": 3600, "day": 86400, "week": 604800}
    seconds_per = units.get(str(unit).lower())
    if seconds_per is None:
        seconds_per = 86400
    expr = _alias(relation, resolved)
    rate = (
        f"COUNT({expr}) * {seconds_per} * 1.0 / "
        f"NULLIF(({_epoch(dialect, f'MAX({expr})')} - {_epoch(dialect, f'MIN({expr})')}), 0)"
    )
    relation_out = _scalar_relation(
        state,
        [rate],
        ["event_rate"],
        where=f"{expr} IS NOT NULL",
    )
    return relation_out


@dispatch.register_operation("time_unit_counts")
async def compile_time_unit_counts(state, column: str, unit: str = "day") -> Relation:
    relation = state.relation
    resolved = _resolve_column(relation, column)
    dialect = relation.dialect
    key = str(unit).lower()
    expr = _alias(relation, resolved)
    if dialect == "clickhouse":
        mapping = {
            "hour": "toHour", "day": "toDayOfMonth", "month": "toMonth",
            "year": "toYear", "dow": "toDayOfWeek", "quarter": "toQuarter",
        }
        unit_expr = f"{mapping.get(key, 'toDayOfMonth')}({expr})"
    else:
        mapping = {
            "hour": "HOUR", "day": "DAY", "month": "MONTH",
            "year": "YEAR", "dow": "DOW", "quarter": "QUARTER",
        }
        unit_expr = f"EXTRACT({mapping.get(key, 'DAY')} FROM {expr})"
    sql = (
        f'SELECT {unit_expr} AS "time_unit", COUNT(*) AS "cnt" '
        f'FROM ({relation.sql}) AS "_src" WHERE {expr} IS NOT NULL '
        f'GROUP BY {unit_expr} ORDER BY "time_unit"'
    )
    return Relation(finalize_sql(sql), columns=("time_unit", "cnt"), dialect=dialect)


@dispatch.register_operation("weekday_weekend_counts")
async def compile_weekday_weekend_counts(state, column: str) -> Relation:
    relation = state.relation
    resolved = _resolve_column(relation, column)
    dialect = relation.dialect
    expr = _alias(relation, resolved)
    if dialect == "clickhouse":
        bucket = (
            f"CASE WHEN toDayOfWeek({expr}) IN (6,7) THEN 'weekend' "
            f"ELSE 'weekday' END"
        )
    else:
        bucket = (
            f"CASE WHEN EXTRACT(DOW FROM {expr}) IN (0,6) THEN 'weekend' "
            f"ELSE 'weekday' END"
        )
    sql = (
        f'SELECT {bucket} AS "type", COUNT(*) AS "cnt" '
        f'FROM ({relation.sql}) AS "_src" WHERE {expr} IS NOT NULL '
        f"GROUP BY {bucket}"
    )
    return Relation(finalize_sql(sql), columns=("type", "cnt"), dialect=dialect)


@dispatch.register_operation("holiday_counts")
async def compile_holiday_counts(state, column: str) -> Relation:
    relation = state.relation
    resolved = _resolve_column(relation, column)
    dialect = relation.dialect
    expr = _alias(relation, resolved)
    if dialect == "clickhouse":
        month = f"toMonth({expr})"
        day = f"toDayOfMonth({expr})"
    else:
        month = f"EXTRACT(MONTH FROM {expr})"
        day = f"EXTRACT(DAY FROM {expr})"
    bucket = (
        f"CASE WHEN {month} = 1 AND {day} = 1 THEN 'New Year' "
        f"WHEN {month} = 12 AND {day} = 25 THEN 'Christmas' "
        f"ELSE 'non-holiday' END"
    )
    sql = (
        f'SELECT {bucket} AS "holiday", COUNT(*) AS "cnt" '
        f'FROM ({relation.sql}) AS "_src" WHERE {expr} IS NOT NULL '
        f"GROUP BY {bucket}"
    )
    return Relation(finalize_sql(sql), columns=("holiday", "cnt"), dialect=dialect)
