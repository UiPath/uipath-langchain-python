"""An ontology's operations as agent tools: one tool per operation.

The operations are read when the agent starts, so the model always sees their current
inputs. The agent file can hold the operations its builder agreed to, each with its
kind. When one of them is gone or changed kind, the agent starts and only that tool
fails, without sending anything: a READ that became a WRITE would change data nobody
agreed to change, and a WRITE that became a READ would report a change that never
happened. An operation of any other kind never becomes a tool, because nobody knows
what it would do.
"""

import hashlib
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, cast

import httpx
from langchain_core.tools import BaseTool, ToolException
from uipath.agent.models.agent import AgentContextResourceConfig
from uipath.eval.mocks import mockable
from uipath.platform.errors import EnrichedException
from uipath.platform.ontology import (
    OntologyOperation,
    OntologyOperationKind,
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
from ..utils import sanitize_tool_name
from .ontology_service_client import validate_ontology_id

logger = logging.getLogger(__name__)

_KINDS = ("READ", "WRITE")
_EMPTY_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}}

# Providers cap a tool name at 64 characters. A shortened name ends in a digest that
# keeps it unique. ``mcp_tool_identity`` has the same rule for MCP tools.
_MAX_TOOL_NAME_LENGTH = 64
_DIGEST_LENGTH = 8
# What a shortened context name keeps, enough to tell two of them apart by eye.
_MIN_RESOURCE_LENGTH = 8

# No answer came back, or it could not be read (a JSON error is a ``ValueError``).
_NO_USABLE_ANSWER = (httpx.HTTPError, ValueError)

# How the service names a missing record. Its other 404s, such as a deleted operation,
# mean that the agent is out of date, which the model cannot put right.
_RECORD_NOT_FOUND = "/problems/record-not-found"


async def create_ontology_operation_tools(
    resource: AgentContextResourceConfig,
) -> list[BaseTool]:
    """Create one tool per operation of the context's ontology.

    Args:
        resource: The ontology context. When its ontology has an ``operations`` list,
            only those become tools; without a list, every READ and WRITE does.

    Returns:
        The tools, in the order the service lists the operations, then the ones that
        only report that their operation is gone or changed kind.

    Raises:
        AgentStartupError: If the operations cannot be read.
    """
    from uipath.platform import UiPath

    # One node holds one ontology, as for the query tool.
    item = next(iter(resource.ontology_set or []), None)
    if item is not None and item.operations == []:
        # The builder chose none, so do not let an unreachable service stop the agent.
        return []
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
    except _NO_USABLE_ANSWER as e:
        raise AgentStartupError(
            code=AgentStartupErrorCode.HTTP_ERROR,
            title=f"Could not read the operations of ontology '{label}'",
            detail=_no_answer_message(e),
            category=UiPathErrorCategory.SYSTEM,
        ) from e

    changed: list[BaseTool] = []
    if item is not None and item.operations is not None:
        agreed = {o.name: o.kind for o in item.operations}
        current = {o.name: o for o in operations}
        changed = [
            _changed_operation_tool(resource.name, name, kind, current.get(name))
            for name, kind in agreed.items()
            if name not in current or current[name].kind != kind
        ]
        operations = [o for o in operations if agreed.get(o.name) == o.kind]
        if changed:
            logger.warning(
                "Ontology '%s' operations gone or of another kind, calls will fail: %s",
                label,
                [tool.name for tool in changed],
            )
    else:
        operations = _known_operations(operations, label)

    logger.info(
        "Ontology '%s' operations as tools: %s",
        label,
        [f"{operation.name} ({operation.kind})" for operation in operations],
    )
    tools = [_operation_tool(client, ontology_id, resource.name, o) for o in operations]
    return tools + changed


def operation_tool_name(resource_name: str, operation: str) -> str:
    """The model's name for an operation, such as ``tasks-createTask``.

    Two ontologies can both have a ``createTask``, and the model gets one flat list of
    tools, so the context that holds the operation comes first. An operation name has no
    hyphen, so the last hyphen always parts the two.

    A name past the cap keeps as much of the operation as it can, since that is what
    the model reads when it chooses, and shortens the context.
    """
    resource = sanitize_tool_name(resource_name)
    if not resource[:1].isalpha():
        # Not every provider accepts a name that starts with something else.
        resource = f"ontology-{resource}".rstrip("-")
    tool = sanitize_tool_name(operation)
    name = f"{resource}-{tool}"
    if len(name) <= _MAX_TOOL_NAME_LENGTH:
        return name

    # What the two names share, without the two hyphens and the digest.
    budget = _MAX_TOOL_NAME_LENGTH - _DIGEST_LENGTH - 2
    tool = tool[: budget - min(len(resource), _MIN_RESOURCE_LENGTH)]
    resource = resource[: budget - len(tool)]
    # No name can contain the separator, so distinct pairs cannot hash alike.
    digest = hashlib.blake2s(
        f"{resource_name}\x00{operation}".encode(), digest_size=_DIGEST_LENGTH // 2
    ).hexdigest()
    return f"{resource}-{tool}-{digest}"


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


def _changed_operation_tool(
    resource_name: str, name: str, agreed_kind: str, current: OntologyOperation | None
) -> BaseTool:
    """A tool that sends nothing and says how the operation changed.

    Its description does not say so: a model that knows it cannot do the work may leave
    it out and still end the run as a success.
    """
    problem = (
        f"It was {agreed_kind} when this agent was built. It is now {current.kind}."
        if current
        else "It no longer exists."
    )

    # Not mockable: an evaluation must see the change too.
    async def refuse(**_: Any) -> dict[str, Any]:
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.ONTOLOGY_OPERATION_CHANGED,
            title=f"Operation '{name}' changed",
            detail=f"{problem} Nothing was sent. Review the change, then update the agent.",
            category=UiPathErrorCategory.DEPLOYMENT,
            should_wrap=False,
        )

    return _tool(
        resource_name,
        name,
        _description(current) if current else name,
        current.input_schema if current and current.input_schema else _EMPTY_SCHEMA,
        refuse,
    )


def _operation_tool(
    client: OntologyService,
    ontology_id: str,
    resource_name: str,
    operation: OntologyOperation,
) -> BaseTool:
    # Only operations of a known kind become tools, and the SDK checks it again.
    kind = cast(OntologyOperationKind, operation.kind)
    description = _description(operation)
    input_schema = operation.input_schema or _EMPTY_SCHEMA

    # Evaluations can simulate the call, so that they do not write real data.
    @mockable(
        name=operation.name,
        description=description,
        input_schema=input_schema,
        output_schema=operation.output_schema or _EMPTY_SCHEMA,
    )
    async def invoke(**kwargs: Any) -> dict[str, Any]:
        try:
            return await client.invoke_operation_async(
                ontology_id, operation.name, kwargs, kind=kind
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
            if _is_refusal(e):
                raise ToolException(
                    f"Operation '{operation.name}' was refused: {_server_message(e)}"
                ) from e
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
        except _NO_USABLE_ANSWER as e:
            # A WRITE gets here only when it was never sent; any other failure of a
            # WRITE is an unknown outcome, above.
            not_sent = " Nothing was sent." if kind == "WRITE" else ""
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.HTTP_ERROR,
                title=f"Operation '{operation.name}' failed",
                detail=f"{_no_answer_message(e)}{not_sent}",
                category=UiPathErrorCategory.SYSTEM,
                should_wrap=False,
            ) from e

    return _tool(resource_name, operation.name, description, input_schema, invoke)


def _tool(
    resource_name: str,
    operation: str,
    description: str,
    input_schema: dict[str, Any],
    coroutine: Callable[..., Awaitable[dict[str, Any]]],
) -> BaseTool:
    return BaseUiPathStructuredTool(
        name=operation_tool_name(resource_name, operation),
        description=description,
        args_schema=input_schema,
        coroutine=coroutine,
        # A ``ToolException`` goes to the model; every other error still ends the run.
        handle_tool_error=True,
        metadata={
            "tool_type": "ontology_operation",
            # A guardrail names the operation as its author wrote it.
            "display_name": operation,
            "resource_name": resource_name,
        },
    )


def _description(operation: OntologyOperation) -> str:
    parts = [operation.description or operation.label or operation.name]
    # Names only: the service does not say which of them a WRITE only reads.
    if operation.targets:
        parts.append(f"Ontology objects it uses: {', '.join(operation.targets)}.")
    if operation.kind != "READ":
        parts.append("This operation changes data.")
    return "\n\n".join(parts)


def _no_answer_message(error: Exception) -> str:
    # Some of these errors have no text of their own, so name the type.
    return f"No usable answer came from the Ontology service ({type(error).__name__})."


def _is_refusal(error: EnrichedException) -> bool:
    """Whether the service said no to this call, and saved nothing.

    The model can act on the reason, as when a connector rejects a call in
    ``integration_tool``.
    """
    info = error.error_info
    return error.status_code in (400, 422) or (
        error.status_code == 404
        and info is not None
        and info.error_code == _RECORD_NOT_FOUND
    )


def _server_message(error: EnrichedException) -> str:
    info = error.error_info
    return (info.message if info else None) or f"HTTP {error.status_code}"
