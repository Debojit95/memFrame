"""Arithmetic operations compile to non-mutating projection SQL."""

import pytest

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from tests.unit.sqlbuilder_helpers import FakeContextManager

PUBLIC_OPERATIONS = [
    "add", "subtract", "sub", "mul", "div", "mod", "pow",
    "abs", "negate", "round", "ceil", "floor", "truncate",
    "exp", "log", "log10", "sqrt", "sin", "cos", "tan",
    "asin", "acos", "atan", "atan2", "weighted_sum",
    "percentage_change", "normalize_range",
]


def test_all_arithmetic_operations_are_registered():
    assert not [
        name for name in PUBLIC_OPERATIONS
        if not dispatch.is_registered(name)
    ]


def test_add_and_div_compile_as_projections_with_generated_columns():
    ctx = FakeContextManager()
    added = ctx.add("x", 2)
    assert added.startswith(
        'SELECT "id", "grp", "x", "y", "created_at", "x_add__2" FROM ('
    )
    assert '"_src"."x" + (2)' in added
    assert 'AS "x_add__2"' in added
    assert "_mf_idx" not in added.split(" FROM ", 1)[0]

    divided = ctx.div("x", "y")
    assert '"_src"."x" / NULLIF("_src"."y", 0)' in divided
    assert 'AS "x_div_y"' in divided


def test_subtract_and_sub_share_generated_name_and_casting():
    ctx = FakeContextManager(
        column_types={"_mf_idx": "BIGINT", "code": "VARCHAR", "y": "DOUBLE PRECISION"}
    )
    for method in ("subtract", "sub"):
        sql = getattr(ctx, method)("code", "y")
        assert 'TRY_CAST("_src"."code" AS DOUBLE)' in sql
        assert 'AS "code_sub_y"' in sql


@pytest.mark.parametrize(
    ("method", "args", "fragment", "target"),
    [
        ("mul", ("x", 2.5), '"_src"."x" * (2.5)', "x_mul__2_5"),
        ("mod", ("x", "y"), 'MOD("_src"."x", "_src"."y")', "x_mod_y"),
        ("pow", ("x", 2), 'POWER("_src"."x", (2))', "x_pow__2"),
        ("abs", ("x",), 'ABS("_src"."x")', "x_abs"),
        ("negate", ("y",), '-("_src"."y")', "y_neg"),
        ("round", ("x", 2), 'ROUND("_src"."x", 2)', "x_round2"),
        ("ceil", ("x",), 'CEIL("_src"."x")', "x_ceil"),
        ("floor", ("x",), 'FLOOR("_src"."x")', "x_floor"),
        ("truncate", ("x", 2), 'TRUNC("_src"."x", 2)', "x_trunc2"),
        ("exp", ("y",), 'EXP("_src"."y")', "y_exp"),
        ("log", ("x",), 'CASE WHEN "_src"."x" > 0 THEN LN("_src"."x")', "x_ln"),
        ("log10", ("x",), 'CASE WHEN "_src"."x" > 0 THEN LOG10("_src"."x")', "x_log10"),
        ("sqrt", ("x",), 'CASE WHEN "_src"."x" >= 0 THEN SQRT("_src"."x")', "x_sqrt"),
        ("sin", ("x",), 'SIN("_src"."x")', "x_sin"),
        ("cos", ("x",), 'COS("_src"."x")', "x_cos"),
        ("tan", ("x",), 'TAN("_src"."x")', "x_tan"),
        ("asin", ("x",), 'ASIN("_src"."x")', "x_asin"),
        ("acos", ("x",), 'ACOS("_src"."x")', "x_acos"),
        ("atan", ("x",), 'ATAN("_src"."x")', "x_atan"),
        ("atan2", ("y", "x"), 'ATAN2("_src"."y", "_src"."x")', "y_atan2_x"),
        (
            "weighted_sum",
            ("x", "y", 2, 3),
            '(("_src"."x" * 2) + ("_src"."y" * 3)) / NULLIF((2 + 3), 0)',
            "x_wavg_y",
        ),
        (
            "percentage_change",
            ("x", "y"),
            "((1.0 * \"_src\".\"y\" - 1.0 * \"_src\".\"x\") / "
            "NULLIF(ABS(1.0 * \"_src\".\"x\"), 0)) * 100",
            "y_pctch_x",
        ),
        (
            "normalize_range",
            ("x",),
            'MIN("_src"."x") OVER ()',
            "x_norm",
        ),
    ],
)
def test_arithmetic_expression_shape(method, args, fragment, target):
    ctx = FakeContextManager()
    sql = getattr(ctx, method)(*args)
    assert fragment in sql
    assert f'AS "{target}"' in sql


def test_postgres_dialect_functions_and_casts():
    pg = FakeContextManager(
        dialect="postgres",
        column_types={"x": "DOUBLE PRECISION", "code": "TEXT"},
    )
    assert 'ROUND(CAST("_src"."x" AS NUMERIC), 2)' in pg.round("x", 2)
    assert 'TRUNC(CAST("_src"."x" AS NUMERIC), 2)' in pg.truncate("x", 2)
    assert 'THEN LOG("_src"."x")' in pg.log10("x")
    cast_sql = pg.add("code", 1)
    assert "CAST(CASE WHEN TRIM((\"_src\".\"code\")::TEXT) ~" in cast_sql
    assert "AS DOUBLE PRECISION)" in cast_sql


def test_clickhouse_dialect_functions_and_casts():
    ch = FakeContextManager(
        dialect="clickhouse",
        column_types={"x": "Float64", "code": "String"},
    )
    assert "modulo(`_src`.`x`, `_src`.`x`)" in ch.mod("x", "x")
    assert "pow(`_src`.`x`, (2))" in ch.pow("x", 2)
    assert "log(`_src`.`x`)" in ch.log("x")
    assert "truncate(`_src`.`x`, 2)" in ch.truncate("x", 2)
    cast_sql = ch.add("code", 1)
    assert "toFloat64OrNull(TRIM(`_src`.`code`))" in cast_sql


def test_arithmetic_validation_errors():
    ctx = FakeContextManager()
    with pytest.raises(OperationError, match="scalar-scalar"):
        ctx.add(1, 2)
    with pytest.raises(OperationError, match="not found"):
        ctx.mul("missing", 2)
    with pytest.raises(OperationError, match="reserved"):
        ctx.abs("_mf_idx")
    with pytest.raises(OperationError, match="digits"):
        ctx.round("x", "2")
    with pytest.raises(OperationError, match="weight1"):
        ctx.weighted_sum("x", "y", "bad", 1)
    with pytest.raises(OperationError, match="finite"):
        ctx.weighted_sum("x", "y", float("nan"), 1)
    with pytest.raises(OperationError, match="Unsupported operand"):
        ctx.abs(None)


def test_arithmetic_uses_metadata_only_and_never_executes():
    ctx = FakeContextManager()
    ctx.add("x", 2)
    ctx.normalize_range("x")
    ctx.weighted_sum("x", "y", 1, 1)
    assert ctx._adapter.calls == [
        ("get_column_types", "sales", "main"),
        ("get_column_types", "sales", "main"),
        ("get_column_types", "sales", "main"),
    ]
