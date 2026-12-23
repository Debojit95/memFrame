"""Compile-only SQL builder support for memFrame analytics operations."""

from .dispatch import (
    acompile_operation,
    compile_operation,
    is_passthrough,
    is_registered,
    make_operation_callable,
    register_operation,
    registered_operations,
)

__all__ = [
    "acompile_operation",
    "compile_operation",
    "is_passthrough",
    "is_registered",
    "make_operation_callable",
    "register_operation",
    "registered_operations",
]
