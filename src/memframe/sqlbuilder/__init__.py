"""Compile-only SQL builder support for memFrame analytics operations."""

from .dispatch import (
    CompileOptions,
    CompileState,
    acompile_operation,
    acompile_operation_with_options,
    acompile_relation,
    acompile_state,
    compile_operation,
    compile_operation_with_options,
    is_passthrough,
    is_registered,
    make_builder_callable,
    make_operation_callable,
    register_operation,
    registered_operations,
)

__all__ = [
    "CompileOptions",
    "CompileState",
    "acompile_operation",
    "acompile_operation_with_options",
    "acompile_relation",
    "acompile_state",
    "compile_operation",
    "compile_operation_with_options",
    "is_passthrough",
    "is_registered",
    "make_builder_callable",
    "make_operation_callable",
    "register_operation",
    "registered_operations",
]

# Import compiler modules for their registration side effects.
from . import filter as _filter_compiler  # noqa: F401,E402
from . import inspection as _inspection_compiler  # noqa: F401,E402
from . import merging as _merging_compiler  # noqa: F401,E402
from . cleaning import categorical as _cleaning_categorical_compiler  # noqa: F401,E402
from . cleaning import datetime as _cleaning_datetime_compiler  # noqa: F401,E402
from . cleaning import numeric as _cleaning_numeric_compiler  # noqa: F401,E402
from . cleaning import rows as _cleaning_rows_compiler  # noqa: F401,E402
from . groupby import cumulative as _groupby_cumulative_compiler  # noqa: F401,E402
from . groupby import fillna as _groupby_fillna_compiler  # noqa: F401,E402
from . groupby import stats as _groupby_stats_compiler  # noqa: F401,E402
from . groupby import window as _groupby_window_compiler  # noqa: F401,E402
from . import arithmetic as _arithmetic_compiler  # noqa: F401,E402
from . import comparison as _comparison_compiler  # noqa: F401,E402
from . import cumulative as _cumulative_compiler  # noqa: F401,E402
from . import datetime as _datetime_compiler  # noqa: F401,E402
from . import stats as _stats_compiler  # noqa: F401,E402
from . import window as _window_compiler  # noqa: F401,E402
from . transform import binning as _transform_binning_compiler  # noqa: F401,E402
from . transform import encoding as _transform_encoding_compiler  # noqa: F401,E402
from . transform import composition as _transform_composition_compiler  # noqa: F401,E402
from . transform import scaling as _transform_scaling_compiler  # noqa: F401,E402
from . import reshape as _reshape_compiler  # noqa: F401,E402
from . import schema as _schema_compiler  # noqa: F401,E402
from . import selection as _selection_compiler  # noqa: F401,E402
from . import sorting as _sorting_compiler  # noqa: F401,E402
