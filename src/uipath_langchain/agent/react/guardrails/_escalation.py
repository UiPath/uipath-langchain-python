"""The low-code Escalate action on the guard nodes.

A create node makes the Action Center task with the old low-code content and
saves it in the verdict; a wait node runs the shared action dispatch, whose
action waits for the review and applies the old outcome and edit rules.
"""

from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from langgraph.types import Command, interrupt
from uipath.agent.models.agent import (
    AgentEscalationRecipient,
    AgentGuardrailEscalateAction,
    AssetRecipient,
    CustomAssigneesRecipient,
    RoundRobinRecipient,
    StandardRecipient,
    WorkloadRecipient,
)
from uipath.core.guardrails import (
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform import UiPath
from uipath.platform.action_center.tasks import Task, TaskRecipient
from uipath.platform.common import UiPathConfig, WaitEscalation
from uipath.platform.guardrails import GuardrailScope
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.attachments.escalation_files import (
    INPUT_KEY,
    OUTPUT_KEY,
    with_files,
)
from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.agent.guardrails.actions.base_action import files_let_through
from uipath_langchain.agent.guardrails.actions.escalate_action import (
    _answer_position,
    _build_component_name,
    _execution_stage_to_string,
    _extract_escalation_content,
    _extract_escalation_inputs,
    _get_agent_execution_viewer_url,
    _parse_reviewed_data,
    _process_escalation_response,
    _unwrap_reviewed,
    _validate_message_count,
)
from uipath_langchain.agent.guardrails.guardrail_nodes import _failure_details
from uipath_langchain.agent.guardrails.types import ExecutionStage
from uipath_langchain.agent.react.types import (
    AgentGraphState,
    AgentGuardrailsGraphState,
)
from uipath_langchain.agent.tools.escalation_recipient import resolve_recipient_value
from uipath_langchain.agent.tools.utils import (
    SOLUTION_LOCAL_FOLDER_PLACEHOLDERS,
    sanitize_dict_for_serialization,
)
from uipath_langchain.guardrails._action_context import current_action_context
from uipath_langchain.guardrails._reviews import (
    GuardrailReviewOutcome,
    note_review_outcome,
)
from uipath_langchain.guardrails.escalate_action import (
    EscalateAction,
    _completed_at,
)
from uipath_langchain.guardrails.middlewares._grouping import GUARDRAIL_STATE_KEY
from uipath_langchain.guardrails.middlewares._verdicts import acting_verdict

from ._actions import (
    SHARED_STAGES,
    Guard,
    GuardNode,
    LowCodeAction,
    merged_updates,
    node_name,
    saved_verdict,
)

TASK_KEY = "task"
"""The verdict key of the created task, as plain JSON."""

FILES_LISTED_KEY = "files_listed"
"""The verdict key saying whether the task lists the checked files."""

ASSIGNED_TO_KEY = "assigned_to"
"""The verdict key of who the task went to, as the old node named them."""

TASK_URL_KEY = "task_url"
"""The verdict key of the task's link."""


def _legacy_state(
    state: AgentGuardrailsGraphState, verdict: Mapping[str, Any]
) -> AgentGuardrailsGraphState:
    """``state`` as the old Escalate nodes received it after a failed check."""
    result = GuardrailValidationResult.model_validate(verdict["result"])
    inner = state.inner_state.model_copy(
        update={
            "guardrail_validation_details": _failure_details(result),
            "guardrail_attachments": verdict.get("attachments") or None,
        }
    )
    return AgentGuardrailsGraphState.model_construct(
        messages=state.messages, inner_state=inner
    )


def _assigned_to(
    recipient: AgentEscalationRecipient, task_recipient: TaskRecipient | None
) -> str | None:
    """Who the old create node said the task went to."""
    if isinstance(recipient, StandardRecipient):
        return recipient.display_name if recipient.display_name else recipient.value
    if isinstance(recipient, AssetRecipient):
        return task_recipient.value if task_recipient else None
    if isinstance(recipient, (WorkloadRecipient, RoundRobinRecipient)):
        return recipient.display_name
    if isinstance(recipient, CustomAssigneesRecipient):
        return recipient.display_name or recipient.value
    return None


def _task_data(
    state: AgentGuardrailsGraphState, guard: Guard, guardrail_description: str | None
) -> tuple[dict[str, Any], bool]:
    """The old task data and whether it lists the checked files."""
    component = _build_component_name(guard.scope, guard.guarded_node)
    data: dict[str, Any] = {
        "GuardrailName": guard.guardrail_name,
        "GuardrailDescription": guardrail_description,
        "Component": component,
        "Tool": component,
        "TenantName": UiPathConfig.tenant_name,
        "ExecutionStage": _execution_stage_to_string(guard.stage),
        "GuardrailResult": state.inner_state.guardrail_validation_details,
    }
    cloud_base_url = UiPathConfig.base_url
    if cloud_base_url is not None:
        data["AgentTrace"] = _get_agent_execution_viewer_url(cloud_base_url)
    attachments = state.inner_state.guardrail_attachments
    input_content = _extract_escalation_inputs(
        state, guard.scope, guard.stage, guard.guarded_node
    )
    if guard.stage == ExecutionStage.PRE_EXECUTION:
        data["Inputs"] = data["ToolInputs"] = with_files(
            input_content, attachments, INPUT_KEY
        )
        return data, data["Inputs"] is not input_content
    position = (
        _answer_position(state.messages) if guard.scope == GuardrailScope.LLM else None
    )
    output_content = _extract_escalation_content(
        state.messages[-1 if position is None else position],
        state,
        guard.scope,
        guard.stage,
        guard.guarded_node,
    )
    data["Inputs"] = data["ToolInputs"] = input_content
    data["Outputs"] = data["ToolOutputs"] = with_files(
        output_content, attachments, OUTPUT_KEY
    )
    return data, data["Outputs"] is not output_content


def _review_data(result: Any, escalation_data: Mapping[str, Any]) -> dict[str, Any]:
    """The old review data: the reviewed fields, the reason and the reviewer."""
    review_data: dict[str, Any] = {}
    if escalation_data:
        reviewed_inputs = escalation_data.get("ReviewedInputs")
        reviewed_outputs = escalation_data.get("ReviewedOutputs")
        reason = escalation_data.get("Reason")
        if reviewed_inputs:
            review_data["reviewed_inputs"] = _parse_reviewed_data(reviewed_inputs)
        if reviewed_outputs:
            review_data["reviewed_outputs"] = _parse_reviewed_data(reviewed_outputs)
        if reason:
            review_data["reason"] = reason
    completed_by_user = getattr(result, "completed_by_user", None)
    if completed_by_user:
        reviewed_by = completed_by_user.get("displayName") or completed_by_user.get(
            "emailAddress"
        )
        if reviewed_by:
            review_data["reviewed_by"] = reviewed_by
    return review_data


def _task_not_found() -> AgentRuntimeError:
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.TERMINATION_ESCALATION_ERROR,
        title="Escalation task not found",
        detail="The escalation task was not found in state. "
        "The create-task node must run before the interrupt node.",
        category=UiPathErrorCategory.SYSTEM,
    )


@dataclass
class _Waiting:
    """The state a wait node reviews, and the edit the review's answer makes of it."""

    state: AgentGuardrailsGraphState
    guard: Guard
    response: dict[str, Any] | Command[Any] | None = None


_waiting: ContextVar[_Waiting | None] = ContextVar(
    "uipath_low_code_escalation_waiting", default=None
)


def _applied_edit(escalation_data: dict[str, Any]) -> bool:
    """Apply an approved answer to the waiting state, as the old node does.

    Returns:
        Whether the answer changes the state: the old node records the review's
        edits only then; an edit it can't use is ignored.

    Raises:
        Exception: The edit can't be applied; the old node treats the review as
            rejected with this error.
    """
    waiting = _waiting.get()
    if waiting is None:
        return True
    guard = waiting.guard
    waiting.response = _process_escalation_response(
        waiting.state, escalation_data, guard.scope, guard.stage, guard.guarded_node
    )
    return isinstance(waiting.response, Command) and bool(waiting.response.update)


class LowCodeEscalateAction(LowCodeAction, EscalateAction):
    """Escalate as low-code agents do: create the task, then wait for its review.

    Args:
        app_name: The escalation app's name.
        app_folder_path: The app's folder; a solution-local placeholder is
            stored as ``None``, so the app is resolved just-in-time.
        version: The app's version.
        recipient: Who the task goes to, as ``agent.json`` names them.
    """

    node_suffix = "hitl"

    def __init__(
        self,
        app_name: str,
        app_folder_path: str | None,
        version: int,
        recipient: AgentEscalationRecipient,
    ) -> None:
        """Keep the app and the recipient the old action is built from."""
        self.app_name = app_name
        self.app_folder_path = (
            None
            if app_folder_path in SOLUTION_LOCAL_FOLDER_PLACEHOLDERS
            else app_folder_path
        )
        self.version = version
        self.agent_recipient = recipient

    def nodes(self, guard: Guard) -> Sequence[tuple[str, GuardNode]]:
        """The create node and the wait node, with the old nodes' names."""
        wait_name = node_name(
            guard.scope, guard.stage, guard.guardrail_name, self.node_suffix
        )
        return [
            (f"{wait_name}_create_task", self._create_node(guard)),
            (wait_name, self._wait_node(guard)),
        ]

    def review_details(self, verdict: Mapping[str, Any]) -> Mapping[str, Any]:
        """The task the create node saved: its id, its link and its assignee."""
        task = verdict.get(TASK_KEY) or {}
        return {
            "task_id": task.get("id"),
            "task_url": verdict.get(TASK_URL_KEY),
            "assigned_to": verdict.get(ASSIGNED_TO_KEY),
        }

    def _create_node(self, guard: Guard) -> GuardNode:
        async def create(state: AgentGuardrailsGraphState) -> dict[str, Any]:
            verdict = saved_verdict(state, guard)
            if verdict.get(TASK_KEY) is not None:
                return {}
            with guard.stages.acting(
                verdict,
                scope=guard.scope,
                stage=guard.shared_stage,
                component=guard.tool_name,
            ):
                legacy = _legacy_state(state, verdict)
                internal_fields = set(AgentGraphState.model_fields.keys())
                input_args = {
                    k: v
                    for k, v in sanitize_dict_for_serialization(dict(legacy)).items()
                    if k not in internal_fields
                }
                task_recipient = await resolve_recipient_value(
                    self.agent_recipient, input_args=input_args
                )
                assigned_to = _assigned_to(self.agent_recipient, task_recipient)
                _validate_message_count(legacy, guard.stage)
                data, files_listed = _task_data(
                    legacy,
                    guard,
                    getattr(guard.stages.guardrail._guardrail, "description", None),
                )
                created_task = await UiPath().tasks.create_async(
                    title="Agents Guardrail Task",
                    data=data,
                    app_name=self.app_name,
                    app_folder_path=self.app_folder_path,
                    recipient=task_recipient,
                )
            return {
                GUARDRAIL_STATE_KEY: {
                    guard.check_node: {
                        **verdict,
                        TASK_KEY: created_task.model_dump(mode="json"),
                        FILES_LISTED_KEY: files_listed,
                        ASSIGNED_TO_KEY: assigned_to,
                        TASK_URL_KEY: (
                            f"{UiPathConfig.base_url}/actions_/tasks/{created_task.id}"
                        ),
                    }
                }
            }

        return create

    def _wait_node(self, guard: Guard) -> GuardNode:
        async def wait(state: AgentGuardrailsGraphState) -> dict[str, Any]:
            verdict = saved_verdict(state, guard)
            waiting = _Waiting(state, guard)
            token = _waiting.set(waiting)
            try:
                reviewed = guard.stages.act(
                    verdict,
                    self.data(state, guard, verdict),
                    scope=guard.scope,
                    stage=guard.shared_stage,
                    component=guard.tool_name,
                )
            finally:
                _waiting.reset(token)
            response = waiting.response
            if response is None:
                response = _process_escalation_response(
                    state,
                    reviewed if isinstance(reviewed, dict) else {},
                    guard.scope,
                    guard.stage,
                    guard.guarded_node,
                )
            update = response.update if isinstance(response, Command) else response
            return merged_updates(
                update or {},
                files_let_through(state),
                {GUARDRAIL_STATE_KEY: {guard.check_node: None}},
            )

        return wait

    def handle_validation_result(
        self,
        result: GuardrailValidationResult,
        data: str | dict[str, Any],
        guardrail_name: str,
    ) -> str | dict[str, Any] | None:
        """Wait for the review of the saved task and apply the old outcome rules.

        Returns:
            On approval, the reviewer's answer with the files listing undone.

        Raises:
            AgentRuntimeError: The task is missing, or the review did not approve.
        """
        if result.result != GuardrailValidationResultType.VALIDATION_FAILED:
            return None
        verdict = acting_verdict() or {}
        task_info = verdict.get(TASK_KEY)
        if task_info is None:
            raise _task_not_found()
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
        scope, stage = _scope_and_stage()
        escalation_data = (
            _unwrap_reviewed(
                escalation_result.data,
                scope,
                stage,
                bool(verdict.get(FILES_LISTED_KEY)),
            )
            or {}
        )
        review_data = _review_data(escalation_result, escalation_data)
        approved = escalation_result.action == "Approve"
        task_id = getattr(escalation_result, "id", None) or created_task.id
        edited = True
        if approved:
            try:
                edited = _applied_edit(escalation_data)
            except Exception:
                note_review_outcome(
                    GuardrailReviewOutcome(approved=False, task_id=task_id)
                )
                raise
        note_review_outcome(
            GuardrailReviewOutcome(
                approved=approved,
                reviewed_by=review_data.get("reviewed_by"),
                reason=escalation_data.get("Reason") or None,
                reviewed_inputs=escalation_data.get("ReviewedInputs")
                if edited
                else None,
                reviewed_outputs=(
                    escalation_data.get("ReviewedOutputs") if edited else None
                ),
                task_id=task_id,
                completed_at=_completed_at(escalation_result),
            )
        )
        if approved:
            return escalation_data
        err = AgentRuntimeError(
            code=AgentRuntimeErrorCode.TERMINATION_ESCALATION_REJECTED,
            title="Escalation rejected",
            detail=f"Action was rejected after reviewing the task created by guardrail [{guardrail_name}], with reason: {escalation_data.get('Reason', None)}",
            category=UiPathErrorCategory.USER,
        )
        err.escalation_review_data = review_data  # type: ignore[attr-defined]
        raise err


def _scope_and_stage() -> tuple[GuardrailScope, ExecutionStage]:
    """The running action's scope and stage, as the old helpers name them."""
    context = current_action_context()
    if context is None or context.scope is None or context.execution_stage is None:
        raise _task_not_found()
    stages = {shared: stage for stage, shared in SHARED_STAGES.items()}
    return GuardrailScope(context.scope), stages[context.execution_stage]


def escalate_action(
    guardrail_name: str, action: AgentGuardrailEscalateAction
) -> LowCodeAction:
    """The low-code Escalate action of an ``agent.json`` guardrail.

    It creates the Action Center task in one node and waits for the review in
    the next, with the old low-code task content and reviewer-edit rules.

    Args:
        guardrail_name: The guardrail's name.
        action: The ``agent.json`` Escalate action.

    Returns:
        The action the guard nodes run on a violation.
    """
    return LowCodeEscalateAction(
        app_name=action.app.name,
        app_folder_path=action.app.folder_name,
        version=action.app.version,
        recipient=action.recipient,
    )
