"""The ontology's own toolsets: the graph, its records, and SQL.

- :class:`GraphToolset` answers from the loaded graph, with no call to the
  service: ``describe_object``, ``find_path``, ``neighbourhood``.
- :class:`RecordToolset` reads records with SQL built by code
  (:mod:`.core.statements`): ``explore_record``, ``walk_link``. The model names
  an object, a key and a link; names come from the graph and values are bound.
- :class:`SqlToolset` is ``main``'s ``execute_sql`` unchanged, for what the
  others cannot answer: its guard (one statement, via sqlparse) and its executor
  (the runtime's refusal returned for a retry) are shared by both ontology tools.

A request the ontology cannot answer as asked comes back as an ``error`` the
model can act on, never raised.
"""

from typing import Any, Callable, Sequence

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from ..datafabric_tool.ontology.ontology_service_client import OntologyServiceClient
from ..datafabric_tool.ontology.ontology_service_sql import (
    create_service_execute_sql_tool,
)
from .core import (
    OntologyGraph,
    OntologyToolError,
    describe_object,
    render_join_tree,
    render_paths,
)
from .core.statements import (
    DEFAULT_ROWS,
    MAX_ROWS,
    KeyValue,
    link_statement,
    record_statement,
)
from .toolset import OntologyToolset, ToolContext

#: The tool names, part of the contract with prompts and evals: never renamed.
DESCRIBE_OBJECT = "describe_object"
FIND_PATH = "find_path"
PLAN_JOINS = "plan_joins"
NEIGHBOURHOOD = "neighbourhood"
EXPLORE_RECORD = "explore_record"
WALK_LINK = "walk_link"
EXECUTE_SQL = "execute_sql"

#: Links followed out from an object when the model names no depth, and the most.
DEFAULT_DEPTH, MAX_DEPTH = 1, 3

_KEY_DESCRIPTION = (
    "The record's key: one value, or an object with a value for each key property "
    "when the object is keyed by several."
)


class DescribeObjectInput(BaseModel):
    object_name: str = Field(
        description="The object to describe, as the ontology names it."
    )


class FindPathInput(BaseModel):
    from_object: str = Field(description="The object to start from.")
    to_object: str = Field(description="The object to reach.")


class PlanJoinsInput(BaseModel):
    objects: list[str] = Field(
        min_length=1,
        description=(
            "Every object the statement reads, the one it is about first, as the "
            "ontology names them."
        ),
    )


class NeighbourhoodInput(BaseModel):
    object_name: str = Field(description="The object at the centre.")
    depth: int = Field(
        default=DEFAULT_DEPTH, ge=1, le=MAX_DEPTH, description="How many links out."
    )


class ExploreRecordInput(BaseModel):
    object_name: str = Field(description="The object the record belongs to.")
    key: KeyValue = Field(description=_KEY_DESCRIPTION)


class WalkLinkInput(BaseModel):
    object_name: str = Field(description="The object the record belongs to.")
    key: KeyValue = Field(description=_KEY_DESCRIPTION)
    link: str = Field(
        description=(
            "The link to follow, as the ontology names it (from either end); "
            "Source.link when two objects point here by links of one name."
        )
    )
    limit: int = Field(
        default=DEFAULT_ROWS,
        ge=1,
        le=MAX_ROWS,
        description="The most records to return.",
    )


class GraphToolset:
    """Questions about the ontology itself, answered from the graph in memory."""

    def tools(self, context: ToolContext) -> Sequence[BaseTool]:
        graph = context.graph
        return [
            ontology_tool(
                DESCRIBE_OBJECT,
                "Describe one object: what it is, each property with its business "
                "definition, and its links.",
                DescribeObjectInput,
                func=lambda object_name: describe_object(graph, object_name),
            ),
            ontology_tool(
                FIND_PATH,
                "Find how two objects join: the shortest chains of links between "
                "them, each with the FROM … JOIN … ON clause that walks it. When two "
                "chains are offered, pick the one whose links mean what is asked.",
                FindPathInput,
                func=lambda from_object, to_object: render_paths(
                    graph.paths(from_object, to_object)
                ),
            ),
            ontology_tool(
                PLAN_JOINS,
                "Plan the joins of one statement: the FROM … JOIN … ON clause that "
                "joins every object it reads, built from the ontology's links. Copy "
                "it, then write SELECT, WHERE and GROUP BY around it.",
                PlanJoinsInput,
                func=lambda objects: _plan_joins(graph, objects),
            ),
            ontology_tool(
                NEIGHBOURHOOD,
                "List the objects within a few links of one object, and the links "
                "among them.",
                NeighbourhoodInput,
                func=lambda object_name, depth=DEFAULT_DEPTH: _neighbourhood(
                    graph, object_name, depth
                ),
            ),
        ]

    def guidance(self) -> str:
        return (
            f"- {DESCRIBE_OBJECT}: an object's properties with their definitions, "
            "and its links. Read it for any object the overview lists by name only, "
            "and whenever a property's definition decides the answer.\n"
            f"- {FIND_PATH}: how two objects join, with the JOIN clause to copy. Use "
            "it before writing a join you are not sure of.\n"
            f"- {PLAN_JOINS}: the whole FROM … JOIN clause for a statement that "
            "reads three or more objects, or two you are not sure how to join. "
            "Copy it rather than writing joins yourself; when the walk it chose is "
            f"not the one the question means, check {FIND_PATH} for the others.\n"
            f"- {NEIGHBOURHOOD}: what lies within a few links of one object.\n"
            "These answer from the ontology and cost nothing; use them freely."
        )


class RecordToolset:
    """Questions about given records, read with statements built from the graph."""

    def tools(self, context: ToolContext) -> Sequence[BaseTool]:
        graph, executor = context.graph, context.executor

        async def explore_record(object_name: str, key: KeyValue) -> dict[str, Any]:
            statement = record_statement(graph, object_name, key)
            return await executor(statement.text, statement.parameters)

        async def walk_link(
            object_name: str, key: KeyValue, link: str, limit: int = DEFAULT_ROWS
        ) -> dict[str, Any]:
            statement = link_statement(graph, object_name, key, link, limit)
            return await executor(statement.text, statement.parameters)

        return [
            ontology_tool(
                EXPLORE_RECORD,
                "Read one record of an object by its key, with every property.",
                ExploreRecordInput,
                coroutine=explore_record,
            ),
            ontology_tool(
                WALK_LINK,
                "Follow one link from one record and read the records at the other "
                "end, with every property.",
                WalkLinkInput,
                coroutine=walk_link,
            ),
        ]

    def guidance(self) -> str:
        return (
            f"- {EXPLORE_RECORD}: one record by its key. {WALK_LINK}: the records one "
            "link reaches from a record. Use these when the question names a record."
        )


class SqlToolset:
    """Anything else: one SELECT the model writes, run by ``main``'s ``execute_sql``."""

    def tools(self, context: ToolContext) -> Sequence[BaseTool]:
        return [
            create_service_execute_sql_tool(
                context.client, context.ontology_id, context.label
            )
        ]

    def guidance(self) -> str:
        return (
            f"- {EXECUTE_SQL}: one SELECT you write, to look up a value or to "
            "answer: totals, rankings, filters across many records. Call it as "
            "often as the answer needs."
        )


def default_toolsets() -> list[OntologyToolset]:
    """The ontology's own toolsets, in the order a model should reach for them."""
    return [GraphToolset(), RecordToolset(), SqlToolset()]


def create_ontology_tools(
    graph: OntologyGraph,
    client: OntologyServiceClient,
    ontology_id: str,
    label: str,
    toolsets: Sequence[OntologyToolset] | None = None,
) -> list[BaseTool]:
    """Every tool of ``toolsets`` (by default :func:`default_toolsets`) for one ontology."""
    context = ToolContext(graph, client, ontology_id, label)
    return [
        tool
        for toolset in (default_toolsets() if toolsets is None else toolsets)
        for tool in toolset.tools(context)
    ]


def ontology_tool(
    name: str,
    description: str,
    args_schema: type[BaseModel],
    *,
    func: Callable[..., Any] | None = None,
    coroutine: Callable[..., Any] | None = None,
) -> StructuredTool:
    """A tool whose ontology refusals come back as an ``error`` the model can act on.

    Public so a toolset outside this module builds its tools the same way.
    """

    def guarded(*args: Any, **kwargs: Any) -> Any:
        assert func is not None
        try:
            return func(*args, **kwargs)
        except OntologyToolError as error:
            return {"error": str(error)}

    async def guarded_async(*args: Any, **kwargs: Any) -> Any:
        try:
            if coroutine is not None:
                return await coroutine(*args, **kwargs)
            assert func is not None
            return func(*args, **kwargs)
        except OntologyToolError as error:
            return {"error": str(error)}

    return StructuredTool(
        name=name,
        description=description,
        args_schema=args_schema,
        func=guarded if func is not None else None,
        coroutine=guarded_async,
        metadata={"tool_type": "ontology"},
    )


def _neighbourhood(graph: OntologyGraph, object_name: str, depth: int) -> str:
    centre = graph.object(object_name).name
    near = graph.neighbourhood([centre], depth)
    links = [k for k in graph.links if k.source in near and k.target in near]
    lines = [f"Objects within {depth} link(s) of {centre}: {', '.join(near)}"]
    if links:
        lines += ["", "Links among them:"]
        lines += [
            f"- {k.source}.{k.name} → {k.target} ON {k.join_condition(k.source, k.target)}"
            for k in links
        ]
    return "\n".join(lines)


def _plan_joins(graph: OntologyGraph, objects: Sequence[str]) -> str:
    start = graph.object(objects[0]).name
    return render_join_tree(start, graph.join_tree(objects))
