"""Validation gate for the agent's output, run just before termination.

TERMINATE validates the ``end_execution`` arguments against the output schema
and faults the run when they do not satisfy it. Many violations are ones a model
corrects at once when told about them: a string a few characters over its
``maxLength``, an array one item over its ``maxItems``, a missing required field.
A model cannot count characters reliably, so faulting the whole run on the
first such miss throws away an otherwise correct answer.

This node validates the pending ``end_execution`` arguments first. A failure
answers the tool call with the validation errors (field, constraint, what the
model sent) and hands control back to the agent, which calls ``end_execution``
again. Only once the corrections allowed are spent, or the run has no turn left
to make one, does the run fault, with the same error TERMINATE raises.
"""

from typing import Any, Literal

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command
from pydantic import BaseModel, ValidationError
from pydantic_core import ErrorDetails
from uipath.agent.react import END_EXECUTION_TOOL
from uipath.runtime.errors import UiPathErrorCategory

from ..exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from .terminate_node import output_validation_error
from .types import AgentGraphNode, AgentGraphState
from .utils import find_pending_end_execution

DEFAULT_MAX_OUTPUT_VALIDATION_RETRIES = 2
"""How many times the model may correct an output that fails the schema."""


def _location(loc: tuple[int | str, ...]) -> str:
    """A field path as the model wrote it, e.g. ``checks[3].verdict``."""
    path = ""
    for part in loc:
        if isinstance(part, int):
            path += f"[{part}]"
        else:
            path += f".{part}" if path else str(part)
    return path or "(output)"


def _describe(error: ErrorDetails) -> str:
    """One validation error as a line the model can act on."""
    line = f"- {_location(error['loc'])}: {error['msg']}"
    value = error.get("input")
    if error["type"] == "string_too_long" and isinstance(value, str):
        line += f" (yours has {len(value)})"
    elif error["type"] == "too_long" and isinstance(value, (list, tuple, dict)):
        line += f" (yours has {len(value)})"
    return line


def correction_message(error: ValidationError) -> str:
    """The tool result asking the model to correct an output that failed the schema.

    Args:
        error: Why the output does not satisfy the output schema.

    Returns:
        The message listing every violation by field.
    """
    problems = "\n".join(
        _describe(e) for e in error.errors(include_url=False, include_context=False)
    )
    # Concatenated, not formatted: the name is a str enum, which an f-string
    # renders as its member name rather than as the tool name.
    return (
        "The output was not accepted because it does not satisfy the output "
        "schema, so the run has not ended. Call `"
        + END_EXECUTION_TOOL.name
        + "` again with the complete output, fixing these fields and keeping "
        f"the rest as they were:\n{problems}"
    )


def _turns_taken(state: AgentGraphState) -> int:
    """The agent's model turns so far, counted the way the LLM node counts them."""
    initial_count = state.inner_state.initial_message_count or 0
    return sum(
        1 for msg in state.messages[initial_count:] if isinstance(msg, AIMessage)
    )


def create_output_validation_node(
    response_schema: type[BaseModel] | None,
    max_retries: int,
    llm_messages_limit: int,
):
    """Create the node that gates termination on the output schema.

    Args:
        response_schema: The agent's output schema; without one, the
            ``end_execution`` tool's own schema, as TERMINATE uses.
        max_retries: How many times the model may correct its output.
        llm_messages_limit: The run's model-turn budget. A correction needs a
            turn, so with none left the run faults on the validation error
            rather than on the iteration limit, which would hide it.

    Returns:
        The node function.
    """
    output_schema = response_schema or END_EXECUTION_TOOL.args_schema

    def output_validation_node(
        state: AgentGraphState,
    ) -> Command[Literal[AgentGraphNode.TERMINATE, AgentGraphNode.AGENT]]:
        pending = find_pending_end_execution(state.messages)
        if pending is None:
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.ROUTING_ERROR,
                title="Output validation reached without an end_execution call.",
                detail=(
                    "This node only runs on an end_execution tool call, and the "
                    "router is the only route into it. Passing the output through "
                    "unchecked would skip validation silently."
                ),
                category=UiPathErrorCategory.SYSTEM,
            )

        message, index = pending
        tool_call = message.tool_calls[index]
        args: dict[str, Any] = tool_call["args"]
        try:
            output_schema.model_validate(args)
        except ValidationError as e:
            retries = state.inner_state.output_validation_retries
            if retries >= max_retries or _turns_taken(state) >= llm_messages_limit:
                raise output_validation_error(e, retries) from e

            # A turn can carry more than one end_execution call. Every call must
            # be answered before the model is called again, or the provider
            # rejects the request; only the first one's output was judged.
            skipped = [
                ToolMessage(
                    content=(
                        "Not accepted: only the first "
                        + END_EXECUTION_TOOL.name
                        + " call of a turn is considered."
                    ),
                    tool_call_id=later["id"],
                    name=later["name"],
                    status="error",
                )
                for later in message.tool_calls[index + 1 :]
            ]
            return Command(
                goto=AgentGraphNode.AGENT,
                update={
                    "messages": [
                        ToolMessage(
                            content=correction_message(e),
                            tool_call_id=tool_call["id"],
                            name=END_EXECUTION_TOOL.name,
                            status="error",
                        ),
                        *skipped,
                    ],
                    "inner_state": {"output_validation_retries": retries + 1},
                },
            )

        return Command(goto=AgentGraphNode.TERMINATE)

    return output_validation_node
