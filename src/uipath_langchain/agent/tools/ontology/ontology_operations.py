"""An ontology's operations as agent tools: one tool per operation.

The operations are read when the agent starts, so the model always sees their current
inputs. The agent file can hold the operations its builder agreed to, each with its
kind. The agent does not start when one of them is gone or changed kind: a READ that
became a WRITE would change data nobody agreed to change, and a WRITE that became a
READ would report a change that never happened. An operation of any other kind never
becomes a tool, because nobody knows what it would do.
"""

import logging
from collections.abc import Sequence
from typing import Any

from langchain_core.tools import BaseTool
from uipath.agent.models.agent import AgentContextResourceConfig
from uipath.eval.mocks import mockable
from uipath.platform.errors import EnrichedException
from uipath.platform.ontology import (
    OntologyOperation,
    OntologyOperationItem,
    OntologyOperationOutcomeUnknownError,
    OntologyService,
)
from uipath.runtime.errors import UiPathErrorCategory

from ...exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    AgentStartupError,
    AgentStartupErrorCode,
)
from ..base_uipath_structured_tool import BaseUiPathStructuredTool
from ..utils import qualified_tool_name, sanitize_tool_name
from .ontology_service_client import validate_ontology_id

logger = logging.getLogger(__name__)

_KINDS = ("READ", "WRITE")


async def create_ontology_operation_tools(
    resource: AgentContextResourceConfig,
) -> list[BaseTool]:
    """Create one tool per operation of the context's ontology.

    Args:
        resource: The ontology context. When its ontology has an ``operations`` list,
            only those become tools; without a list, every READ and WRITE does.

    Returns:
        The tools, in the order the service lists the operations.

    Raises:
        AgentStartupError: If the operations cannot be read, or one in the list is
            gone or changed kind.
    """
    from uipath.platform import UiPath

    # One node holds one ontology, as for the query tool.
    item = next(iter(resource.ontology_set or []), None)
    ontology_id = validate_ontology_id(item.id if item else None)
    label = item.name if item else resource.name
    client = UiPath().ontology

    try:
        operations = await client.list_operations_async(ontology_id)
    except EnrichedException as e:
        raise AgentStartupError(
            code=AgentStartupErrorCode.HTTP_ERROR,
            title=f"Could not read the operations of ontology '{label}'",
            detail=f"The Ontology service answered: {_server_message(e)}",
            category=UiPathErrorCategory.DEPLOYMENT,
            status=e.status_code,
        ) from e

    if item is not None and item.operations is not None:
        operations = _agreed_operations(item.operations, operations, label)
    else:
        operations = _known_operations(operations, label)

    logger.info(
        "Ontology '%s' operations as tools: %s",
        label,
        [f"{operation.name} ({operation.kind})" for operation in operations],
    )
    return [_operation_tool(client, ontology_id, resource.name, o) for o in operations]


def operation_tool_name(resource_name: str, operation: str) -> str:
    """The model's name for an operation, such as ``tasks-createTask``.

    Two ontologies can both have a ``createTask``, and the model gets one flat list of
    tools, so the context that holds the operation comes first. An operation name has no
    hyphen, so the last hyphen always parts the two.
    """
    resource = sanitize_tool_name(resource_name)
    if not resource[:1].isalpha():
        # Not every provider accepts a name that starts with something else.
        resource = f"ontology-{resource}".rstrip("-")
    return qualified_tool_name(
        "",
        resource,
        "-",
        sanitize_tool_name(operation),
        identity=(resource_name, operation),
    )


def _known_operations(
    current: Sequence[OntologyOperation], label: str
) -> list[OntologyOperation]:
    """The READ and WRITE operations; the builder chose none, so others are left out."""
    skipped = [f"{o.name} ({o.kind})" for o in current if o.kind not in _KINDS]
    if skipped:
        logger.warning(
            "Ontology '%s' operations left out, neither READ nor WRITE: %s",
            label,
            skipped,
        )
    return [operation for operation in current if operation.kind in _KINDS]


def _agreed_operations(
    agreed: Sequence[OntologyOperationItem],
    current: Sequence[OntologyOperation],
    label: str,
) -> list[OntologyOperation]:
    """The current operations the builder agreed to; refuse if any no longer matches."""
    kinds = {operation.name: operation.kind for operation in current}
    problems = []
    for item in agreed:
        kind = kinds.get(item.name)
        if kind is None:
            problems.append(f"'{item.name}' no longer exists.")
        elif kind != item.kind:
            problems.append(
                f"'{item.name}' was {item.kind} when this agent was built. "
                f"It is now {kind}."
            )
    if problems:
        raise AgentStartupError(
            code=AgentStartupErrorCode.INVALID_TOOL_CONFIG,
            title=f"Operations of ontology '{label}' changed",
            detail=" ".join(problems) + " Review the change, then update the agent.",
            category=UiPathErrorCategory.DEPLOYMENT,
        )
    names = {item.name for item in agreed}
    return [operation for operation in current if operation.name in names]


def _operation_tool(
    client: OntologyService,
    ontology_id: str,
    resource_name: str,
    operation: OntologyOperation,
) -> BaseTool:
    # A WRITE is sent again only when the service says that nothing ran.
    read_only = operation.kind == "READ"
    description = operation.description or operation.label or operation.name
    if not read_only:
        description = f"{description}\n\nThis operation changes data."
    input_schema = _model_schema(operation.input_schema)

    # Evaluations can simulate the call, so that they do not write real data.
    @mockable(
        name=operation.name,
        description=description,
        input_schema=input_schema,
        output_schema={"type": "object", "properties": {}},
    )
    async def invoke(**kwargs: Any) -> dict[str, Any]:
        try:
            return await client.invoke_operation_async(
                ontology_id, operation.name, kwargs, read_only=read_only
            )
        except OntologyOperationOutcomeUnknownError as e:
            cause = e.__cause__
            answer = (
                f"The Ontology service answered: {_server_message(cause)}"
                if isinstance(cause, EnrichedException)
                else f"No usable answer came back ({e.reason})."
            )
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.ONTOLOGY_OPERATION_OUTCOME_UNKNOWN,
                title=f"The outcome of operation '{operation.name}' is unknown",
                detail=(
                    "It is not safe to retry: the change may already be saved. "
                    f"Check the data first. {answer}"
                ),
                category=UiPathErrorCategory.SYSTEM,
                should_wrap=False,
            ) from e
        except EnrichedException as e:
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.HTTP_ERROR,
                title=f"Operation '{operation.name}' failed",
                detail=_server_message(e),
                category=(
                    UiPathErrorCategory.USER
                    if e.status_code < 500
                    else UiPathErrorCategory.SYSTEM
                ),
                status=e.status_code,
                should_wrap=False,
            ) from e

    return BaseUiPathStructuredTool(
        name=operation_tool_name(resource_name, operation.name),
        description=description,
        args_schema=input_schema,
        coroutine=invoke,
        metadata={
            "tool_type": "ontology_operation",
            # A guardrail names the operation as its author wrote it.
            "display_name": operation.name,
            "resource_name": resource_name,
        },
    )


def _model_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """The input schema without ``boundProperties``, which is not JSON Schema."""
    properties = {
        name: {k: v for k, v in node.items() if k != "boundProperties"}
        for name, node in (schema.get("properties") or {}).items()
    }
    return {**schema, "type": "object", "properties": properties}


def _server_message(error: EnrichedException) -> str:
    info = error.error_info
    return (info.message if info else None) or f"HTTP {error.status_code}"
