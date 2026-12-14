"""ReAct Agent loop utilities."""

from typing import Any, Sequence, TypeVar, cast

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    InvalidToolCall,
    ToolMessage,
)
from pydantic import BaseModel
from pydantic import create_model as pydantic_create_model
from uipath.agent.react import END_EXECUTION_TOOL
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)
from uipath_langchain.agent.react.constants import (
    UIPATH_CONVERSATIONAL_AGENT_RESPONSE_MESSAGES_FIELD,
)
from uipath_langchain.agent.react.jsonschema_pydantic_converter import create_model
from uipath_langchain.agent.react.types import (
    AgentGraphState,
    AgentGuardrailsGraphState,
)


def resolve_input_model(
    input_schema: dict[str, Any] | None,
) -> type[BaseModel]:
    """Resolve the input model from the input schema."""
    if input_schema:
        return create_model(input_schema)

    return BaseModel


def resolve_output_model(
    output_schema: dict[str, Any] | None,
) -> type[BaseModel]:
    """Fallback to default end_execution tool schema when no agent output schema is provided."""
    if output_schema:
        return create_model(output_schema)

    return END_EXECUTION_TOOL.args_schema


def has_custom_conversational_output_fields(
    output_schema: type[BaseModel] | None,
) -> bool:
    """Return True iff the schema declares fields beyond `uipath__agent_response_messages`.

    Used to decide whether a conversational agent needs the
    `GENERATE_CONVERSATIONAL_OUTPUT` node inserted between AGENT and TERMINATE.
    """
    if output_schema is None:
        return False
    return any(
        name != UIPATH_CONVERSATIONAL_AGENT_RESPONSE_MESSAGES_FIELD
        for name in output_schema.model_fields
    )


def build_conversational_output_args_schema(
    schema: type[BaseModel],
) -> type[BaseModel]:
    """Strip `uipath__agent_response_messages` from the schema.

    That field is populated from message history at termination — not by the
    LLM. Stripping it produces the args schema the LLM should actually fill
    via `set_conversational_output`.
    """
    custom_fields: dict[str, Any] = {
        name: (field.annotation, field)
        for name, field in schema.model_fields.items()
        if name != UIPATH_CONVERSATIONAL_AGENT_RESPONSE_MESSAGES_FIELD
    }
    return pydantic_create_model(
        f"{schema.__name__}SetConversationalOutputArgs",
        __base__=BaseModel,
        **custom_fields,
    )


def extract_input_data_from_state(
    state: BaseModel | dict[str, Any],
    input_model: type[BaseModel],
) -> dict[str, Any]:
    """Extract only input schema fields from graph state, filtering out internal fields.

    This prevents internal LangGraph state fields (messages, termination, agent_outcome, etc.)
    from leaking into template interpolation.

    Args:
        state: The combined agent graph state (InnerAgentGraphState = AgentGraphState + input_schema).
               At runtime, this is a dynamically created class that inherits from both.
        input_model: The input schema model defining allowed fields

    Returns:
        Dictionary containing only graph input arguments defined in the agent's input_schema
    """
    if isinstance(state, BaseModel):
        graph_state = state.model_dump()
    else:
        graph_state = state
    internal_fields = set(AgentGraphState.model_fields.keys())
    filtered_state = {k: v for k, v in graph_state.items() if k not in internal_fields}
    return input_model.model_validate(filtered_state, from_attributes=True).model_dump()


def count_consecutive_tool_less_turns(messages: Sequence[BaseMessage]) -> int:
    """Count trailing AI turns that produced content but called no tool.

    This is the stall counter: consecutive AIMessages at the end of the history with
    content and no tool_calls, i.e. the model answered without making progress via a tool.
    """
    if not messages:
        return 0

    count = 0
    for message in reversed(messages):
        if not isinstance(message, AIMessage):
            break

        if message.tool_calls:
            break

        if not message.content:
            break

        count += 1

    return count


InputT = TypeVar("InputT", bound=BaseModel)
GraphStateT = TypeVar("GraphStateT", bound=BaseModel)


def _create_state_model_with_input(
    state_model: type[GraphStateT],
    input_schema: type[InputT] | None,
    model_name: str = "CompleteStateModel",
) -> type[GraphStateT]:
    if input_schema is None:
        return state_model

    CompleteStateModel = type(
        model_name,
        (state_model, input_schema),
        {},
    )

    cast(type[GraphStateT], CompleteStateModel).model_rebuild()
    return CompleteStateModel


def create_state_with_input(input_schema: type[InputT] | None) -> type[AgentGraphState]:
    return _create_state_model_with_input(
        AgentGraphState, input_schema, model_name="CompleteAgentGraphState"
    )


def create_guardrails_state_with_input(
    input_schema: type[InputT] | None,
) -> type[AgentGuardrailsGraphState]:
    return _create_state_model_with_input(
        AgentGuardrailsGraphState,
        input_schema,
        model_name="CompleteAgentGuardrailsGraphState",
    )


def find_latest_ai_message(messages: list[AnyMessage]) -> AIMessage | None:
    """Find and return the latest AIMessage from a list of messages.

    Args:
        messages: List of messages to search through

    Returns:
        The latest AIMessage found, or None if no AIMessage exists
    """
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            return message
    return None


def pending_invalid_tool_calls(
    messages: Sequence[BaseMessage],
) -> list[InvalidToolCall]:
    """Invalid tool calls of the latest AIMessage that no ToolMessage answers yet.

    A tool call whose arguments the provider integration could not parse (for
    OpenAI, arguments that fail ``json.loads``) lands in ``invalid_tool_calls``
    instead of ``tool_calls``. The integrations still replay it on the next request
    (OpenAI as a ``function_call`` item, Anthropic as a ``tool_use`` block), and the
    provider rejects a call that has no result, so each one must be answered.

    Args:
        messages: The message history.

    Returns:
        The latest AIMessage's invalid tool calls that carry an id and have no
        ToolMessage after it; empty when there is none or no AIMessage.
    """
    answered: set[str] = set()
    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            answered.add(message.tool_call_id)
        elif isinstance(message, AIMessage):
            return [
                call
                for call in message.invalid_tool_calls
                if call.get("id") and call["id"] not in answered
            ]
    return []


def extract_current_tool_call_index(
    messages: list[AnyMessage], tool_name: str | None = None
) -> int | None:
    """Extract the current tool_call_index from messages list.

    Iterates messages in reverse to find tool calls that already received responses,
    then looks at the last AIMessage to determine the next tool call index.

    Args:
        messages: List of messages to analyze
        tool_name: If provided, only consider tool calls for this specific tool

    Returns:
        int: The index of the next tool call to execute (0-based)
        None: If all tool calls have been completed
    """
    completed_tool_call_ids = set()

    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            completed_tool_call_ids.add(message.tool_call_id)
        elif isinstance(message, AIMessage):
            if not message.tool_calls:
                raise AgentRuntimeError(
                    code=AgentRuntimeErrorCode.STATE_ERROR,
                    title="No tool calls found in latest AIMessage.",
                    detail="Cannot extract tool call index from an AIMessage that has no tool calls.",
                    category=UiPathErrorCategory.SYSTEM,
                )

            # find the first tool call that hasn't been completed
            for i, tool_call in enumerate(message.tool_calls):
                if tool_name is None or tool_call["name"] == tool_name:
                    if tool_call["id"] not in completed_tool_call_ids:
                        return i

            # all tool calls completed
            return None
        else:
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.STATE_ERROR,
                title=f"Unexpected message type {type(message).__name__} encountered.",
                detail="Expected AIMessage or ToolMessage while extracting tool call index.",
                category=UiPathErrorCategory.SYSTEM,
            )

    raise AgentRuntimeError(
        code=AgentRuntimeErrorCode.STATE_ERROR,
        title="No AIMessage found in messages.",
        detail="Cannot extract current tool call index without an AIMessage in the message history.",
        category=UiPathErrorCategory.SYSTEM,
    )
