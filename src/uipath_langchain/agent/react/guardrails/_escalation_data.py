from __future__ import annotations

import ast
import json
import logging
from typing import Any, Dict, Literal, cast

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    ToolMessage,
)
from langgraph.types import Command
from uipath._utils import UiPathUrl
from uipath.platform.common import UiPathConfig
from uipath.platform.guardrails import (
    GuardrailScope,
)
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.attachments.escalation_files import (
    FILES_KEY,
    INPUT_KEY,
    OUTPUT_KEY,
    files_wrapped,
)
from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.agent.messages.guardrail_payloads import (
    NO_TEXT_PLACEHOLDER,
    Payload,
    answer_payload,
    apply_answer_edit,
    apply_input_edit,
    input_payload,
    message_text,
)
from uipath_langchain.agent.messages.message_utils import replace_tool_calls
from uipath_langchain.agent.react.types import AgentGuardrailsGraphState
from uipath_langchain.agent.react.utils import (
    extract_current_tool_call_index,
    find_latest_ai_message,
)

from ._execution_stage import ExecutionStage
from ._payloads import current_tool_call_args, get_message_content, llm_payload

logger = logging.getLogger("uipath_langchain.agent.guardrails.actions.escalate_action")


def _parse_reviewed_data(value: Any) -> Any:
    if not value:
        return value

    if isinstance(value, str):
        try:
            # Try to parse as JSON first (handles JSON strings like "abcd")
            parsed = json.loads(value)
            return parsed
        except json.JSONDecodeError:
            # If not valid JSON, return as-is (plain string)
            return value

    # Already parsed (dict/list), return as-is
    return value


def _validate_message_count(
    state: AgentGuardrailsGraphState,
    execution_stage: ExecutionStage,
) -> None:
    """Validate that state has the required number of messages for the execution stage.

    Args:
        state: The current agent graph state.
        execution_stage: The execution stage (PRE_EXECUTION or POST_EXECUTION).

    Raises:
        AgentRuntimeError: If the state doesn't have enough messages.
    """
    required_messages = 1 if execution_stage == ExecutionStage.PRE_EXECUTION else 2
    actual_messages = len(state.messages)

    if actual_messages < required_messages:
        stage_name = (
            "PRE_EXECUTION"
            if execution_stage == ExecutionStage.PRE_EXECUTION
            else "POST_EXECUTION"
        )
        detail = f"{stage_name} requires at least {required_messages} message{'s' if required_messages > 1 else ''} in state, but found {actual_messages}."
        if execution_stage == ExecutionStage.POST_EXECUTION:
            detail += " Cannot extract Inputs from previous message."

        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.TERMINATION_ESCALATION_ERROR,
            title=f"Invalid state for {stage_name}",
            detail=detail,
            category=UiPathErrorCategory.SYSTEM,
        )


def _process_escalation_response(
    state: AgentGuardrailsGraphState,
    escalation_result: Dict[str, Any],
    scope: GuardrailScope,
    execution_stage: ExecutionStage,
    guarded_node_name: str,
) -> Dict[str, Any] | Command[Any]:
    """Process escalation response and route to appropriate handler based on scope.

    Args:
        state: The current agent graph state.
        escalation_result: The result from the escalation interrupt containing reviewed inputs/outputs.
        scope: The guardrail scope (LLM/AGENT/TOOL).
        execution_stage: The execution stage (PRE_EXECUTION or POST_EXECUTION).

    Returns:
        Command updates for the state (e.g., updating messages / tool calls / agent_result),
        or an empty dict if no update is needed.
    """
    match scope:
        case GuardrailScope.LLM:
            return _process_llm_escalation_response(
                state, escalation_result, execution_stage
            )
        case GuardrailScope.TOOL:
            return _process_tool_escalation_response(
                state, escalation_result, execution_stage, guarded_node_name
            )
        case GuardrailScope.AGENT:
            return _process_agent_escalation_response(
                state, escalation_result, execution_stage
            )


def _process_agent_escalation_response(
    state: AgentGuardrailsGraphState,
    escalation_result: Dict[str, Any],
    execution_stage: ExecutionStage,
) -> Dict[str, Any] | Command[Any]:
    """Process escalation response for AGENT scope guardrails.

    For AGENT scope:
    - PRE_EXECUTION: updates the last message content using `ReviewedInputs`
    - POST_EXECUTION: updates `agent_result` using `ReviewedOutputs`

    Args:
        state: The current agent graph state.
        escalation_result: The result from the escalation interrupt containing reviewed inputs/outputs.
        execution_stage: The execution stage (PRE_EXECUTION or POST_EXECUTION).

    Returns:
        Command to update state, or empty dict if no updates are needed.

    Raises:
        AgentRuntimeError: If escalation response processing fails.
    """
    try:
        reviewed_field = get_reviewed_field_name(execution_stage)
        if reviewed_field not in escalation_result:
            return {}

        reviewed_value = escalation_result.get(reviewed_field)
        if not reviewed_value:
            return {}

        try:
            parsed = json.loads(reviewed_value)
        except json.JSONDecodeError:
            parsed = reviewed_value

        if execution_stage == ExecutionStage.PRE_EXECUTION:
            msgs = state.messages.copy()
            if not msgs:
                return {}
            msgs[-1].content = parsed
            return Command(update={"messages": msgs})

        # POST_EXECUTION: update agent_result
        return Command(update={"inner_state": {"agent_result": parsed}})
    except Exception as e:
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.TERMINATION_ESCALATION_REJECTED,
            title="Escalation rejected",
            detail=str(e),
            category=UiPathErrorCategory.SYSTEM,
        ) from e


def get_reviewed_field_name(execution_stage):
    return (
        "ReviewedInputs"
        if execution_stage == ExecutionStage.PRE_EXECUTION
        else "ReviewedOutputs"
    )


def _process_llm_escalation_response(
    state: AgentGuardrailsGraphState,
    escalation_result: Dict[str, Any],
    execution_stage: ExecutionStage,
) -> Dict[str, Any] | Command[Any]:
    """Process escalation response for LLM scope guardrails.

    Writes the reviewer's edit back onto what the check read: an edit of the input
    by line onto the messages new since the model's last answer, an edit of the
    answer onto its text and its tool calls, matched by name in order.

    Args:
        state: The current agent graph state.
        escalation_result: The result from the escalation interrupt containing reviewed inputs/outputs.
        execution_stage: The execution stage (PRE_EXECUTION or POST_EXECUTION).

    Returns:
        Command to update messages with reviewed inputs/outputs, or empty dict if no updates needed.

    Raises:
        AgentRuntimeError: If the edit can't be written back, or the response
            can't be processed.
    """
    try:
        reviewed_field = get_reviewed_field_name(execution_stage)

        msgs = state.messages.copy()
        reviewed_json = escalation_result.get(reviewed_field)
        if not msgs or not reviewed_json:
            return {}
        try:
            reviewed = json.loads(reviewed_json)
        except (TypeError, json.JSONDecodeError):
            reviewed = None
        if reviewed is not None and reviewed == _shown(
            escalation_result, execution_stage
        ):
            return {}  # approved as the task showed it

        if execution_stage == ExecutionStage.PRE_EXECUTION:
            if not _apply_reviewed_input(msgs, reviewed):
                raise _unapplied_edit("model's input")
            return Command(update={"messages": msgs})

        position = _answer_position(msgs)
        reviewed_answer = (
            None
            if position is None
            else apply_answer_edit(cast(AIMessage, msgs[position]), reviewed)
        )
        if reviewed_answer is None or position is None:
            raise _unapplied_edit("model's answer")
        if not reviewed_answer.tool_calls and not message_text(reviewed_answer):
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.TERMINATION_ESCALATION_ERROR,
                title="The guardrail's edit could not be applied",
                detail="The reviewer's edit leaves the model's answer empty, so "
                "the run stops.",
                category=UiPathErrorCategory.USER,
            )
        msgs[position] = reviewed_answer
        return Command(update={"messages": msgs})
    except AgentRuntimeError:
        raise
    except Exception as e:
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.TERMINATION_ESCALATION_REJECTED,
            title="Escalation rejected",
            detail=str(e),
            category=UiPathErrorCategory.SYSTEM,
        ) from e


def _shown(escalation_result: Dict[str, Any], execution_stage: ExecutionStage) -> Any:
    """What the task showed the reviewer for the stage, decoded; None if it can't be."""
    shown_field = (
        "Inputs" if execution_stage == ExecutionStage.PRE_EXECUTION else "Outputs"
    )
    payload_key = (
        INPUT_KEY if execution_stage == ExecutionStage.PRE_EXECUTION else OUTPUT_KEY
    )
    try:
        shown = json.loads(escalation_result[shown_field])
    except (KeyError, TypeError, json.JSONDecodeError):
        return None
    if files_wrapped(shown, payload_key):
        return shown[payload_key]
    return shown


def _unapplied_edit(what: str) -> AgentRuntimeError:
    """The run's end when a reviewer's edit can't be written back to what was checked."""
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.TERMINATION_ESCALATION_ERROR,
        title="The guardrail's edit could not be applied",
        detail=f"The reviewer's edit of the {what} doesn't map back onto what "
        "was checked, so the run stops rather than go on with the unedited content.",
        category=UiPathErrorCategory.USER,
    )


def _answer_position(messages: list[AnyMessage]) -> int | None:
    """The index of the model's latest answer."""
    return next(
        (
            index
            for index in range(len(messages) - 1, -1, -1)
            if isinstance(messages[index], AIMessage)
        ),
        None,
    )


def _apply_reviewed_input(messages: list[AnyMessage], reviewed: Any) -> bool:
    """Write an edit of the checked LLM input back into copies of the new messages.

    False when it can't be mapped back (see ``apply_input_edit``).
    """
    if reviewed == llm_payload(messages, ExecutionStage.PRE_EXECUTION):
        return True
    position = _answer_position(messages)
    start = 0 if position is None else position + 1
    messages[start:] = [message.model_copy(deep=True) for message in messages[start:]]
    return apply_input_edit(messages, reviewed)


def _process_tool_escalation_response(
    state: AgentGuardrailsGraphState,
    escalation_result: Dict[str, Any],
    execution_stage: ExecutionStage,
    tool_name: str,
) -> Dict[str, Any] | Command[Any]:
    """Process escalation response for TOOL scope guardrails.

    Updates the tool call arguments (PreExecution) or tool message content (PostExecution)
    for the specific tool matching the tool_name. For PreExecution, finds the tool call
    with the matching name and updates only that tool call's args with the reviewed dict.
    For PostExecution, updates the tool message content.

    Args:
        state: The current agent graph state.
        escalation_result: The result from the escalation interrupt containing reviewed inputs/outputs.
        execution_stage: The execution stage (PRE_EXECUTION or POST_EXECUTION).
        tool_name: Name of the tool to update. Only the tool call matching this name will be updated.

    Returns:
        Command to update messages with reviewed tool call args or content, or empty dict if no updates needed.

    Raises:
        AgentRuntimeError: If escalation response processing fails.
    """
    try:
        reviewed_field = get_reviewed_field_name(execution_stage)

        msgs = state.messages.copy()
        if not msgs or reviewed_field not in escalation_result:
            return {}

        if execution_stage == ExecutionStage.PRE_EXECUTION:
            # Find the latest AI message instead of assuming last message is AI
            ai_message = find_latest_ai_message(msgs)
            if ai_message is None:
                return {}

            # Get reviewed tool calls args from escalation result
            reviewed_inputs_json = escalation_result[reviewed_field]
            if not reviewed_inputs_json:
                return {}

            reviewed_tool_calls_args = json.loads(reviewed_inputs_json)
            if not isinstance(reviewed_tool_calls_args, dict):
                return {}

            # Find the current tool call index for the specific tool
            if ai_message.tool_calls:
                tool_calls = list(ai_message.tool_calls)
                current_index = extract_current_tool_call_index(msgs, tool_name)

                # If we found the current index and it's valid
                if current_index is not None and current_index < len(tool_calls):
                    tool_call = tool_calls[current_index]
                    call_name = (
                        tool_call.get("name")
                        if isinstance(tool_call, dict)
                        else getattr(tool_call, "name", None)
                    )

                    # Verify this is the correct tool by name
                    if call_name == tool_name:
                        # Update args for the specific tool call at current index
                        if isinstance(reviewed_tool_calls_args, dict):
                            if isinstance(tool_call, dict):
                                tool_call["args"] = reviewed_tool_calls_args
                            else:
                                tool_call.args = reviewed_tool_calls_args

                        ai_message = replace_tool_calls(ai_message, tool_calls)
                        return Command(update={"messages": [ai_message]})
                    else:
                        raise AgentRuntimeError(
                            code=AgentRuntimeErrorCode.STATE_ERROR,
                            title=f"Tool call name [{call_name}] does not match expected tool name [{tool_name}].",
                            detail=f"Expected tool call for '{tool_name}' but found '{call_name}' at the current index.",
                            category=UiPathErrorCategory.SYSTEM,
                        )
                else:
                    return {}

        else:
            # POST_EXECUTION: last message should be ToolMessage for tool escalation
            last_message = msgs[-1]
            if not isinstance(last_message, ToolMessage):
                return {}

            # PostExecution: update tool message content
            reviewed_outputs_json = escalation_result[reviewed_field]
            if reviewed_outputs_json:
                last_message.content = reviewed_outputs_json

        return Command(update={"messages": msgs})
    except Exception as e:
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.TERMINATION_ESCALATION_REJECTED,
            title="Escalation rejected",
            detail=str(e),
            category=UiPathErrorCategory.SYSTEM,
        ) from e


def _extract_escalation_inputs(
    state: AgentGuardrailsGraphState,
    scope: GuardrailScope,
    execution_stage: ExecutionStage,
    guarded_node_name: str,
) -> str | list[str | Dict[str, Any]]:
    """Extract the guarded component's input for the escalation task.

    At TOOL scope this is the call the guardrail evaluated, which is not always
    in the last messages: one AI message can carry several tool calls. At LLM scope
    it is the text the input check read: everything new since the model's last
    answer, which with an output review is the input before that answer.
    """
    if scope == GuardrailScope.TOOL:
        args = current_tool_call_args(
            state.messages, guarded_node_name, execution_stage
        )
        return json.dumps(args) if args else ""

    if scope == GuardrailScope.LLM:
        if execution_stage == ExecutionStage.PRE_EXECUTION:
            checked = llm_payload(state.messages, execution_stage)
            return json.dumps(_as_checked(checked, state))
        position = _answer_position(state.messages)
        return json.dumps(input_payload(state.messages[:position]))

    if execution_stage == ExecutionStage.PRE_EXECUTION:
        input_message = state.messages[-1]
    else:
        input_message = state.messages[1]
    return _extract_escalation_content(
        input_message,
        state,
        scope,
        ExecutionStage.PRE_EXECUTION,
        guarded_node_name,
    )


def _extract_escalation_content(
    message: BaseMessage,
    state: AgentGuardrailsGraphState,
    scope: GuardrailScope,
    execution_stage: ExecutionStage,
    guarded_node_name: str,
) -> str | list[str | Dict[str, Any]]:
    """Extract escalation content from a message based on guardrail scope and execution stage.

    Args:
        message: The message to extract content from.
        scope: The guardrail scope (LLM/AGENT/TOOL).
        execution_stage: The execution stage (PRE_EXECUTION or POST_EXECUTION).
        guarded_node_name: Name of the guarded component.

    Returns:
        str or list[str | Dict[str, Any]]: For LLM scope, returns JSON string or list with message/tool call content.
        For AGENT scope, returns empty string. For TOOL scope, returns JSON string or list with tool-specific content.
    """
    match scope:
        case GuardrailScope.LLM:
            return _extract_llm_escalation_content(message, state)
        case GuardrailScope.AGENT:
            return _extract_agent_escalation_content(message, state, execution_stage)
        case GuardrailScope.TOOL:
            return _extract_tool_escalation_content(message)


def _extract_agent_escalation_content(
    message: BaseMessage,
    state: AgentGuardrailsGraphState,
    execution_stage: ExecutionStage,
) -> str | list[str | Dict[str, Any]]:
    """Extract escalation content for AGENT scope guardrails.

    Args:
        message: The message used to extract the agent input content.
        state: The current agent guardrails graph state. Used to read `agent_result` for POST_EXECUTION.
        execution_stage: PRE_EXECUTION or POST_EXECUTION.

    Returns:
        - PRE_EXECUTION: the agent input string (from message content).
        - POST_EXECUTION: a JSON-serialized representation of `state.agent_result`.
    """
    if execution_stage == ExecutionStage.PRE_EXECUTION:
        return json.dumps(get_message_content(cast(AnyMessage, message)))

    output_content = state.inner_state.agent_result or ""
    return json.dumps(output_content)


def _as_checked(payload: Payload, state: AgentGuardrailsGraphState) -> Payload:
    """The payload as the check evaluated it: with files and no text, the placeholder."""
    if payload or not state.inner_state.guardrail_attachments:
        return payload
    return NO_TEXT_PLACEHOLDER


def _extract_llm_escalation_content(
    message: BaseMessage, state: AgentGuardrailsGraphState
) -> str:
    """Extract the answer an LLM output check reviews, as the check read it.

    The input is extracted by `_extract_escalation_inputs`.

    Args:
        message: The model's answer.
        state: The graph state, which says whether the check had files.

    Returns:
        The JSON of the answer's payload: an object of its text and its calls'
        arguments, or the answer's text.
    """
    if isinstance(message, AIMessage):
        payload = answer_payload(message)
    else:
        payload = message_text(message)
    return json.dumps(_as_checked(payload, state))


def _extract_tool_escalation_content(
    message: BaseMessage,
) -> str | list[str | Dict[str, Any]]:
    """Extract the tool result for TOOL scope escalations.

    The tool call's input is extracted by `_extract_escalation_inputs`.

    Args:
        message: The message holding the tool result.

    Returns:
        str or list[str | Dict[str, Any]]: The tool message content, or empty string
        if the message is not a ToolMessage.
    """
    if not isinstance(message, ToolMessage):
        return ""
    content = message.content

    # If content is already dict/list, serialize to JSON
    if isinstance(content, (dict, list)):
        return json.dumps(content)

    # If content is a string that looks like a Python literal, convert to JSON
    if isinstance(content, str):
        try:
            # Try to parse as Python literal and convert to JSON
            parsed_content = ast.literal_eval(content)
            return json.dumps(parsed_content)
        except (ValueError, SyntaxError):
            # If parsing fails, return as-is
            pass

    return content


def _build_component_name(scope: GuardrailScope, guarded_component_name: str) -> str:
    """Build component name based on guardrail scope and guarded component name.

    Args:
        scope: The guardrail scope (LLM/AGENT/TOOL).
        guarded_component_name: Name of the guarded component.

    Returns:
        "Agent" for AGENT scope, "LLM call" for LLM scope, or guarded_component_name for TOOL scope.
    """
    match scope:
        case GuardrailScope.AGENT:
            return "Agent"
        case GuardrailScope.LLM:
            return "LLM call"
        case GuardrailScope.TOOL:
            return guarded_component_name


def _execution_stage_to_string(
    execution_stage: ExecutionStage,
) -> Literal["PreExecution", "PostExecution"]:
    """Convert ExecutionStage enum to string literal.

    Args:
        execution_stage: The execution stage enum.

    Returns:
        "PreExecution" for PRE_EXECUTION, "PostExecution" for POST_EXECUTION.
    """
    if execution_stage == ExecutionStage.PRE_EXECUTION:
        return "PreExecution"
    return "PostExecution"


def _unwrap_reviewed(
    data: dict[str, Any] | None,
    scope: GuardrailScope,
    execution_stage: ExecutionStage,
    wrapped: bool,
) -> dict[str, Any] | None:
    """Undo `with_files` on the reviewed field the stage consumes; the returned Files are ignored.

    A Tool result is assigned to the tool message as is, so its text stays unquoted.
    """
    field = get_reviewed_field_name(execution_stage)
    payload_key = (
        INPUT_KEY if execution_stage == ExecutionStage.PRE_EXECUTION else OUTPUT_KEY
    )
    if not (wrapped and data and data.get(field)):
        return data
    try:
        parsed = json.loads(data[field])
    except (json.JSONDecodeError, TypeError):
        parsed = None
    if not files_wrapped(parsed, payload_key):
        logger.warning(
            "%s does not have the expected %s/%s shape; using it as is",
            field,
            FILES_KEY,
            payload_key,
        )
        return data
    reviewed = parsed[payload_key]
    if (
        isinstance(reviewed, str)
        and scope == GuardrailScope.TOOL
        and execution_stage == ExecutionStage.POST_EXECUTION
    ):
        return {**data, field: reviewed}
    return {**data, field: json.dumps(reviewed)}


def _get_agent_execution_viewer_url(cloud_base_url: str) -> str:
    """Generate the agent execution viewer URL based on execution context.

    Constructs the appropriate URL for viewing agent execution traces. The URL format
    depends on whether the agent is running in a studio project (development) or
    deployed (production) context.

    Args:
        cloud_base_url: The UiPath cloud base URL to use for constructing the viewer URL.

    Returns:
        str: The constructed agent execution viewer URL.
    """
    uiPath_Url = UiPathUrl(cloud_base_url)
    organization_id = UiPathConfig.organization_id
    project_id = UiPathConfig.project_id

    # Route to appropriate URL based on source
    if UiPathConfig.is_studio_project:
        solutionId = UiPathConfig.studio_solution_id
        return f"{uiPath_Url.base_url}/{organization_id}/studio_/designer/{project_id}?solutionId={solutionId}"
    else:
        execution_folder_id = UiPathConfig.folder_key
        process_uuid = UiPathConfig.process_uuid
        trace_id = UiPathConfig.trace_id
        package_version = UiPathConfig.process_version
        project_key = UiPathConfig.project_key

        return f"{uiPath_Url.base_url}/{organization_id}/agents_/deployed/{execution_folder_id}/{process_uuid}/{project_key}/{package_version}/traces/{trace_id}"
