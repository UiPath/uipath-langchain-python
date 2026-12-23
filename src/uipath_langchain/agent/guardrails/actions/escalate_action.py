from __future__ import annotations

import ast
import json
import logging
import re
from typing import Any, Dict, Literal, cast

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langgraph.types import Command, interrupt
from uipath._utils import UiPathUrl
from uipath.agent.models.agent import (
    AgentEscalationRecipient,
    AssetRecipient,
    CustomAssigneesRecipient,
    RoundRobinRecipient,
    StandardRecipient,
    WorkloadRecipient,
)
from uipath.platform import UiPath
from uipath.platform.action_center.tasks import Task, TaskRecipient
from uipath.platform.common import UiPathConfig, WaitEscalation
from uipath.platform.guardrails import (
    BaseGuardrail,
    GuardrailScope,
)
from uipath.runtime.errors import UiPathErrorCategory

from ...attachments.escalation_files import (
    FILES_KEY,
    INPUT_KEY,
    OUTPUT_KEY,
    files_wrapped,
    with_files,
)
from ...exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from ...messages.guardrail_payloads import (
    NO_TEXT_PLACEHOLDER,
    Payload,
    agent_input,
    agent_input_payload,
    answer_payload,
    apply_agent_input_edit,
    apply_answer_edit,
    apply_input_edit,
    input_payload,
    message_text,
)
from ...messages.message_utils import replace_tool_calls, review_values_equal
from ...react.types import AgentGuardrailsGraphState
from ...react.utils import extract_current_tool_call_index, find_latest_ai_message
from ...tools.escalation_recipient import resolve_recipient_value
from ...tools.utils import SOLUTION_LOCAL_FOLDER_PLACEHOLDERS
from ..types import ExecutionStage
from ..utils import current_tool_call_args, get_message_content, llm_payload
from .base_action import GuardrailAction, GuardrailActionNodes, files_let_through

logger = logging.getLogger(__name__)


class EscalateAction(GuardrailAction):
    """Node-producing action that inserts a HITL interruption node into the graph.

    The returned node creates a human-in-the-loop interruption that suspends execution
    and waits for human review. When execution resumes, if the escalation was approved,
    the flow continues with the reviewed content; otherwise, an error is raised.
    """

    def __init__(
        self,
        app_name: str,
        app_folder_path: str | None,
        version: int,
        recipient: AgentEscalationRecipient,
    ):
        """Initialize EscalateAction with escalation app configuration.

        Args:
            app_name: Name of the escalation app.
            app_folder_path: Folder path where the escalation app is located. A
                solution-local placeholder is stored as None, so the app is
                resolved just-in-time instead of in a folder that does not exist.
            version: Version of the escalation app.
            recipient: Recipient object (StandardRecipient or AssetRecipient).
        """
        self.app_name = app_name
        self.app_folder_path = (
            None
            if app_folder_path in SOLUTION_LOCAL_FOLDER_PLACEHOLDERS
            else app_folder_path
        )
        self.version = version
        self.recipient = recipient

    @property
    def action_type(self) -> str:
        return "Escalate"

    def action_node(
        self,
        *,
        guardrail: BaseGuardrail,
        scope: GuardrailScope,
        execution_stage: ExecutionStage,
        guarded_component_name: str,
    ) -> GuardrailActionNodes:
        """Create two HITL escalation nodes for the guardrail.

        Returns an ordered pair of nodes that the subgraph builder will chain:

        1. **create-task node** – creates the Action Center task and persists
           the task id in ``inner_state.hitl_task_info`` so it survives across
           graph super-steps.  Because this node completes normally its state
           update *is* committed to the checkpoint.
        2. **interrupt node** – calls ``interrupt(WaitEscalation(…))`` to pause
           execution. On resume, it reads the stored task data from state
           (skipping re-creation) and processes the escalation response.
        """
        base_name = _get_node_name(execution_stage, guardrail, scope)
        create_task_node_name = f"{base_name}_create_task"
        interrupt_node_name = base_name

        metadata: Dict[str, Any] = {
            "guardrail": guardrail,
            "scope": scope,
            "execution_stage": execution_stage,
            "escalation_data": {
                "recipient_type": self.recipient.type.value
                if self.recipient and self.recipient.type
                else None,
            },
        }

        # Node 1: create the escalation task
        async def _create_task_node(
            state: AgentGuardrailsGraphState,
        ) -> Dict[str, Any]:
            # If the task was already created (e.g. subgraph replayed this
            # node on resume), skip creation and return as-is.
            hitl_info = state.inner_state.hitl_task_info
            existing_task = hitl_info.get(create_task_node_name) if hitl_info else None
            if existing_task is not None:
                return {}

            # Lazy imports to avoid circular dependencies within the agent package
            from ...react.types import AgentGraphState
            from ...tools.utils import sanitize_dict_for_serialization

            internal_fields = set(AgentGraphState.model_fields.keys())
            state_dict = sanitize_dict_for_serialization(dict(state))
            input_args = {
                k: v for k, v in state_dict.items() if k not in internal_fields
            }

            # Resolve recipient value (handles StandardRecipient, AssetRecipient, and argument-based recipients)
            task_recipient = await resolve_recipient_value(
                self.recipient, input_args=input_args
            )

            if isinstance(self.recipient, StandardRecipient):
                metadata["escalation_data"]["assigned_to"] = (
                    self.recipient.display_name
                    if self.recipient.display_name
                    else self.recipient.value
                )
            elif isinstance(self.recipient, AssetRecipient):
                metadata["escalation_data"]["assigned_to"] = (
                    task_recipient.value if task_recipient else None
                )
            elif isinstance(self.recipient, (WorkloadRecipient, RoundRobinRecipient)):
                metadata["escalation_data"]["assigned_to"] = self.recipient.display_name
            elif isinstance(self.recipient, CustomAssigneesRecipient):
                metadata["escalation_data"]["assigned_to"] = (
                    self.recipient.display_name or self.recipient.value
                )

            # Validate message count based on execution stage
            _validate_message_count(state, execution_stage)

            # Build base data dictionary with common fields
            data: Dict[str, Any] = {
                "GuardrailName": guardrail.name,
                "GuardrailDescription": guardrail.description,
                "Component": _build_component_name(scope, guarded_component_name),
                # send Tool for backwards compatibility for agents that use old HITL app
                "Tool": _build_component_name(scope, guarded_component_name),
                "TenantName": UiPathConfig.tenant_name,
                "ExecutionStage": _execution_stage_to_string(execution_stage),
                "GuardrailResult": state.inner_state.guardrail_validation_details,
            }

            # Add tenant and trace URL if base_url is configured
            cloud_base_url = UiPathConfig.base_url
            if cloud_base_url is not None:
                data["AgentTrace"] = _get_agent_execution_viewer_url(cloud_base_url)

            # Add stage-specific fields
            input_content = _extract_escalation_inputs(
                state, scope, execution_stage, guarded_component_name
            )
            if execution_stage == ExecutionStage.PRE_EXECUTION:
                data["Inputs"] = data["ToolInputs"] = with_files(
                    input_content, state.inner_state.guardrail_attachments, INPUT_KEY
                )
                files_listed = data["Inputs"] is not input_content
            else:  # POST_EXECUTION
                # Extract Outputs from last message using POST_EXECUTION logic
                position = (
                    _answer_position(state.messages)
                    if scope == GuardrailScope.LLM
                    else None
                )
                output_content = _extract_escalation_content(
                    state.messages[-1 if position is None else position],
                    state,
                    scope,
                    execution_stage,
                    guarded_component_name,
                )

                # ToolInputs and ToolOutputs are sent for backwards compatibility with the old HITL app
                data["Inputs"] = data["ToolInputs"] = input_content
                data["Outputs"] = data["ToolOutputs"] = with_files(
                    output_content, state.inner_state.guardrail_attachments, OUTPUT_KEY
                )
                files_listed = data["Outputs"] is not output_content

            # Create the escalation task via API
            client = UiPath()
            created_task = await client.tasks.create_async(
                title="Agents Guardrail Task",
                data=data,
                app_name=self.app_name,
                app_folder_path=self.app_folder_path,
                recipient=task_recipient,
            )

            # Store task URL in metadata for observability — before interrupt
            task_id = created_task.id
            task_url = f"{UiPathConfig.base_url}/actions_/tasks/{task_id}"
            metadata["escalation_data"]["task_url"] = task_url
            metadata["node_type"] = "create_hitl_task"

            # Persist task info in state so the interrupt node can read it,
            # and so that on resume this node can detect it already ran.
            return {
                "inner_state": {
                    "hitl_task_info": {
                        create_task_node_name: created_task.model_dump(mode="json")
                    },
                    "escalation_files_listed": files_listed,
                }
            }

        _create_task_node.__metadata__ = metadata  # type: ignore[attr-defined]

        # ── Node 2: interrupt and wait for escalation result ─────────────
        async def _interrupt_node(
            state: AgentGuardrailsGraphState,
        ) -> Dict[str, Any] | Command[Any]:
            hitl_info = state.inner_state.hitl_task_info
            task_info = hitl_info.get(create_task_node_name) if hitl_info else None
            if task_info is None:
                raise AgentRuntimeError(
                    code=AgentRuntimeErrorCode.TERMINATION_ESCALATION_ERROR,
                    title="Escalation task not found",
                    detail="The escalation task was not found in state. "
                    "The create-task node must run before the interrupt node.",
                    category=UiPathErrorCategory.SYSTEM,
                )

            created_task = Task.model_validate(task_info)
            task_recipient = (
                TaskRecipient.model_validate(task_info["recipient"])
                if task_info.get("recipient")
                else None
            )

            escalation_result = interrupt(
                WaitEscalation(
                    action=created_task,
                    app_name=self.app_name,
                    app_folder_path=self.app_folder_path,
                    recipient=task_recipient,
                )
            )

            files_listed = state.inner_state.escalation_files_listed
            if files_listed is None:
                # Tasks created before the marker existed listed files on the inputs only.
                files_listed = execution_stage == ExecutionStage.PRE_EXECUTION and bool(
                    state.inner_state.guardrail_attachments
                )
            escalation_data = _with_shown(
                _unwrap_reviewed(
                    escalation_result.data, scope, execution_stage, files_listed
                )
                or {},
                task_info.get("data"),
                execution_stage,
                files_listed,
            )

            # Build review data for observability (passed via state, not metadata,
            # because metadata dicts get shallow-copied by the LangGraph config
            # pipeline and mutations from the node body are not visible to callbacks).
            review_data: Dict[str, Any] = {}
            if escalation_data:
                reviewed_inputs = escalation_data.get("ReviewedInputs")
                reviewed_outputs = escalation_data.get("ReviewedOutputs")
                reason = escalation_data.get("Reason")
                if reviewed_inputs:
                    review_data["reviewed_inputs"] = _parse_reviewed_data(
                        reviewed_inputs
                    )
                if reviewed_outputs:
                    review_data["reviewed_outputs"] = _parse_reviewed_data(
                        reviewed_outputs
                    )
                if reason:
                    review_data["reason"] = reason

            completed_by_user = getattr(escalation_result, "completed_by_user", None)
            if completed_by_user:
                reviewed_by = completed_by_user.get(
                    "displayName"
                ) or completed_by_user.get("emailAddress")
                if reviewed_by:
                    review_data["reviewed_by"] = reviewed_by

            # Clear the stored task data and publish review data for observability
            cleanup_update: Dict[str, Any] = {
                "inner_state": {
                    "hitl_task_info": {create_task_node_name: None},
                    "escalation_files_listed": None,
                    "escalation_review_data": review_data if review_data else None,
                },
            }

            if escalation_result.action == "Approve":
                _deep_merge(cleanup_update, files_let_through(state))
                result = _process_escalation_response(
                    state,
                    escalation_data,
                    scope,
                    execution_stage,
                    guarded_component_name,
                )
                # Merge the cleanup into the response
                if isinstance(result, Command) and result.update:
                    _deep_merge(result.update, cleanup_update)
                elif isinstance(result, dict):
                    _deep_merge(result, cleanup_update)
                else:
                    result = cleanup_update
                return result

            err = AgentRuntimeError(
                code=AgentRuntimeErrorCode.TERMINATION_ESCALATION_REJECTED,
                title="Escalation rejected",
                detail=f"Action was rejected after reviewing the task created by guardrail [{guardrail.name}], with reason: {escalation_data.get('Reason', None)}",
                category=UiPathErrorCategory.USER,
            )
            err.escalation_review_data = review_data  # type: ignore[attr-defined]
            raise err

        _interrupt_node.__metadata__ = metadata  # type: ignore[attr-defined]

        return [
            (create_task_node_name, _create_task_node),
            (interrupt_node_name, _interrupt_node),
        ]


def _deep_merge(target: Dict[str, Any], source: Dict[str, Any]) -> None:
    """Recursively merge *source* into *target* in place (dict values are merged, others overwritten)."""
    for key, value in source.items():
        if key in target and isinstance(target[key], dict) and isinstance(value, dict):
            _deep_merge(target[key], value)
        else:
            target[key] = value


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


def _get_node_name(
    execution_stage: ExecutionStage, guardrail: BaseGuardrail, scope: GuardrailScope
) -> str:
    raw_node_name = f"{scope.name}_{execution_stage.name}_{guardrail.name}_hitl"
    node_name = re.sub(r"\W+", "_", raw_node_name.lower()).strip("_")
    return node_name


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
    - PRE_EXECUTION: writes `ReviewedInputs` back onto what the check read, the
      system prompt and the agent's input, each node onto its message
    - POST_EXECUTION: updates `agent_result` using `ReviewedOutputs`

    Args:
        state: The current agent graph state.
        escalation_result: The result from the escalation interrupt containing reviewed inputs/outputs.
        execution_stage: The execution stage (PRE_EXECUTION or POST_EXECUTION).

    Returns:
        Command to update state, or empty dict if no updates are needed.

    Raises:
        AgentRuntimeError: If the edit of the input can't be written back, or the
            response can't be processed.
    """
    try:
        reviewed_field = get_reviewed_field_name(execution_stage)
        if reviewed_field not in escalation_result:
            return {}

        reviewed_value = escalation_result.get(reviewed_field)
        if not reviewed_value:
            return {}

        parsed = _parse_reviewed_data(reviewed_value)

        if execution_stage == ExecutionStage.PRE_EXECUTION:
            msgs = state.messages.copy()
            if not msgs:
                return {}
            shown = _shown(escalation_result, execution_stage)
            if shown is _UNREADABLE:
                # Neither the result nor the stored task says what the task
                # showed: take what the check reads now.
                shown = _as_checked(agent_input_payload(msgs), state)
            if parsed == shown:
                return {}  # approved as the task showed it
            if isinstance(shown, str) and shown != NO_TEXT_PLACEHOLDER:
                # A task from before the check read the system prompt showed
                # the last message's text alone. Text that reads as JSON is
                # still the reviewer's text.
                text = parsed if isinstance(parsed, str) else reviewed_value
                if not isinstance(text, str):
                    raise _unapplied_edit("agent's input")
                msgs[-1] = msgs[-1].model_copy(update={"content": text})
                return Command(update={"messages": msgs})
            if not _apply_reviewed_agent_input(msgs, parsed):
                raise _unapplied_edit("agent's input")
            return Command(update={"messages": msgs})

        # POST_EXECUTION: update agent_result
        return Command(update={"inner_state": {"agent_result": parsed}})
    except AgentRuntimeError:
        raise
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
        if reviewed is not None and _approved_as_shown(
            msgs, reviewed, escalation_result, execution_stage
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


def _approved_as_shown(
    messages: list[AnyMessage],
    reviewed: Any,
    escalation_result: Dict[str, Any],
    execution_stage: ExecutionStage,
) -> bool:
    """Compare a review with the input or answer shown in the task."""
    shown = _shown(escalation_result, execution_stage)
    if shown is _UNREADABLE:
        return False
    answer = (
        find_latest_ai_message(messages)
        if execution_stage == ExecutionStage.POST_EXECUTION
        else None
    )
    return review_values_equal(answer, reviewed, shown)


_UNREADABLE = object()


def _shown(escalation_result: Dict[str, Any], execution_stage: ExecutionStage) -> Any:
    """The input or answer the task showed, as ``_with_shown`` left it.

    ``_UNREADABLE`` when the result doesn't carry it.
    """
    try:
        return json.loads(
            escalation_result[_execution_stage_to_escalation_field(execution_stage)]
        )
    except (KeyError, TypeError, json.JSONDecodeError):
        return _UNREADABLE


def _with_shown(
    data: Dict[str, Any],
    task_data: Any,
    execution_stage: ExecutionStage,
    wrapped: bool,
) -> Dict[str, Any]:
    """The result with the input or answer the task showed, without its files.

    A result that doesn't return what was shown gets it from the stored task.
    The files are removed only from a task that listed them (``wrapped``): an
    answer whose tool calls are named like the listing keeps its nodes.
    """
    field = _execution_stage_to_escalation_field(execution_stage)
    payload_key = (
        INPUT_KEY if execution_stage == ExecutionStage.PRE_EXECUTION else OUTPUT_KEY
    )
    shown = data.get(field)
    if shown is None and isinstance(task_data, dict):
        shown = task_data.get(field)
    if shown is None:
        return data
    if wrapped:
        try:
            parsed = json.loads(shown)
        except (TypeError, json.JSONDecodeError):
            parsed = None
        if files_wrapped(parsed, payload_key):
            shown = json.dumps(parsed[payload_key])
    return {**data, field: shown}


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


def _apply_reviewed_agent_input(messages: list[AnyMessage], reviewed: Any) -> bool:
    """Write an edit of the checked agent input back into copies of its messages.

    False when it can't be mapped back (see ``apply_agent_input_edit``).
    """
    checked = {id(message) for message in agent_input(messages)}
    messages[:] = [
        message.model_copy(deep=True) if id(message) in checked else message
        for message in messages
    ]
    return apply_agent_input_edit(messages, reviewed)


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
                                tool_calls[current_index] = {
                                    **tool_call,
                                    "args": reviewed_tool_calls_args,
                                }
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
    answer, which with an output review is the input before that answer. At AGENT
    scope it is what the input check read, the system prompt and the agent's
    input; with an output review it is the latest user prompt, which in a
    conversation is the one the result answers.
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
        checked = agent_input_payload(state.messages)
        return json.dumps(_as_checked(checked, state))
    user_prompt = next(
        (m for m in reversed(state.messages) if isinstance(m, HumanMessage)),
        state.messages[1],
    )
    return _extract_escalation_content(
        user_prompt,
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


def _execution_stage_to_escalation_field(
    execution_stage: ExecutionStage,
) -> str:
    """Convert execution stage to escalation data field name.

    Args:
        execution_stage: The execution stage enum.

    Returns:
        "Inputs" for PRE_EXECUTION, "Outputs" for POST_EXECUTION.
    """
    return "Inputs" if execution_stage == ExecutionStage.PRE_EXECUTION else "Outputs"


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
