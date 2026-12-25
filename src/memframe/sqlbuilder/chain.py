"""Compile lazy ChainGraph paths into one CTE-based SELECT statement."""

from __future__ import annotations

from typing import Any

from memframe.exceptions import OperationError
from memframe.sqlbuilder import dispatch
from memframe.sqlbuilder.context import CompilerContext
from memframe.sqlbuilder.query import (
    CTEBuilder,
    Relation,
    from_table,
    render_relation,
    select_expressions,
)
from memframe.sqlbuilder.render import quote_identifier


def _canonical_name(namespace: str, operation: str) -> str:
    if dispatch.is_registered(operation, namespace=namespace):
        return operation
    if (
        operation.startswith("a")
        and len(operation) > 1
        and dispatch.is_registered(operation[1:], namespace=namespace)
    ):
        return operation[1:]
    return operation


def _rename_column(relation: Relation, old: str, new: str) -> Relation:
    if old == new:
        return relation
    alias = quote_identifier("_src", relation.dialect)
    q = lambda name: quote_identifier(name, relation.dialect)  # noqa: E731
    items = []
    output = []
    for column in relation.columns:
        if str(column) == old:
            items.append(f"{alias}.{q(column)} AS {q(new)}")
            output.append(new)
        else:
            items.append(f"{alias}.{q(column)}")
            output.append(str(column))
    return select_expressions(relation, items, columns=output)


def _reject_nested_chains(value: Any) -> None:
    # Nested chains are resolved by the normal executor; in compile-only mode
    # they need explicit relation subqueries, tracked for a later phase.
    from memframe.chaining.chain import Chain

    if isinstance(value, Chain):
        raise OperationError(
            "Nested chain arguments are not supported in sql_builder mode yet"
        )
    if isinstance(value, (list, tuple)):
        for item in value:
            _reject_nested_chains(item)
    elif isinstance(value, dict):
        for item in value.values():
            _reject_nested_chains(item)


def _node_state(state: dispatch.CompileState, node: Any) -> dispatch.CompileState:
    meta = node.meta or {}
    namespace = meta.get("namespace")
    if namespace == "dt":
        return dispatch.CompileState(
            state.context,
            state.relation,
            namespace="dt",
        )
    if namespace == "groupby":
        return dispatch.CompileState(
            state.context,
            state.relation,
            namespace="groupby",
            group_cols=tuple(meta.get("group_cols", ())),
            window=meta.get("window"),
        )
    return dispatch.CompileState(
        state.context,
        state.relation,
        namespace="context",
    )


async def _compile_node(state: dispatch.CompileState, node: Any) -> Relation:
    meta = node.meta or {}
    if meta.get("namespace") == "assign":
        for value in meta.get("args", ()):
            _reject_nested_chains(value)
        for value in meta.get("kwargs", {}).values():
            _reject_nested_chains(value)
        assign_state = dispatch.CompileState(
            state.context, state.relation, namespace="context"
        )
        before = set(state.relation.columns)
        result = await dispatch.acompile_relation(
            assign_state,
            str(meta.get("op")),
            *meta.get("args", ()),
            **dict(meta.get("kwargs", {})),
        )
        added = [column for column in result.columns if column not in before]
        generated = added[-1] if added else result.columns[-1]
        target = str(meta.get("target"))
        return _rename_column(result, generated, target)

    for value in node.args:
        _reject_nested_chains(value)
    for value in node.kwargs.values():
        _reject_nested_chains(value)
    node_state = _node_state(state, node)
    operation = _canonical_name(node_state.namespace, node.op)
    return await dispatch.acompile_relation(
        node_state, operation, *node.args, **dict(node.kwargs)
    )


async def compile_chain(graph: Any, node_id: str | None) -> str:
    """Compile a recorded chain path into one standalone SQL query."""
    path = graph.path(node_id)
    if not path:
        raise OperationError("Cannot compile an empty chain.")
    root = graph.root
    context = CompilerContext(root)
    await context.prepare()
    metadata = await context.source_metadata()
    relation = from_table(
        metadata.qualified_name,
        metadata.columns,
        context.dialect,
    )
    state = dispatch.CompileState(context, relation)
    builder = CTEBuilder(context.dialect)
    final_relation: Relation | None = None
    for index, node in enumerate(path):
        result = await _compile_node(state, node)
        if index == len(path) - 1:
            final_relation = result
        else:
            cte_relation = builder.add(result)
            state = dispatch.CompileState(context, cte_relation)
    assert final_relation is not None
    return builder.render(render_relation(final_relation))
