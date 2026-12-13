"""The low-code actions the guard nodes run on a saved verdict.

A failed check saves its verdict under its node's name. An action's nodes read
it, run the shared action dispatch through ``GuardrailStages.act`` and remove it.
An action says which nodes it needs, what it receives and how an edit is written
back, so a new action needs no change to the host.
"""

import logging
import re
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol

from uipath.core.guardrails import (
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.guardrails import GuardrailBlockException, GuardrailScope
from uipath.platform.guardrails.decorators import (
    GuardrailAction,
    GuardrailExecutionStage,
)
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.advanced.guardrails._block import AgentJsonBlockAction
from uipath_langchain.agent.advanced.guardrails._log import AgentJsonLogAction
from uipath_langchain.agent.attachments.escalation_files import printable_file_name
from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.agent.guardrails.actions.base_action import files_let_through
from uipath_langchain.agent.guardrails.guardrail_nodes import _failure_details
from uipath_langchain.agent.guardrails.types import ExecutionStage
from uipath_langchain.agent.react.types import AgentGuardrailsGraphState
from uipath_langchain.guardrails._action_context import current_action_context
from uipath_langchain.guardrails.middlewares._grouping import GUARDRAIL_STATE_KEY
from uipath_langchain.guardrails.middlewares._stages import GuardrailStages


class GuardNode(Protocol):
    """An action node of a guard subgraph."""

    def __call__(self, state: AgentGuardrailsGraphState) -> Awaitable[dict[str, Any]]:
        """Act on the saved verdict; return the state update."""
        ...


SHARED_STAGES: Mapping[ExecutionStage, GuardrailExecutionStage] = {
    ExecutionStage.PRE_EXECUTION: GuardrailExecutionStage.PRE,
    ExecutionStage.POST_EXECUTION: GuardrailExecutionStage.POST,
}

_STAGE_NAMES = {shared: stage.name for stage, shared in SHARED_STAGES.items()}

_log_action_logger = logging.getLogger(
    "uipath_langchain.agent.guardrails.actions.log_action"
)


def node_name(
    scope: GuardrailScope, stage: ExecutionStage, guardrail_name: str, *suffix: str
) -> str:
    """A guard node's name, by the old nodes' rule."""
    raw = "_".join([scope.name, stage.name, guardrail_name, *suffix])
    return re.sub(r"\W+", "_", raw.lower()).strip("_")


@dataclass(frozen=True)
class Guard:
    """One guardrail at one stage of one guarded node.

    Attributes:
        stages: The guardrail's shared check and action.
        scope: Agent, LLM or Tool.
        stage: Before or after the guarded node.
        guarded_node: The guarded inner node's name.
        check_node: The check node's name, the key of its saved verdict.
        tool_name: The guarded tool's name, on Tool scope.
    """

    stages: GuardrailStages
    scope: GuardrailScope
    stage: ExecutionStage
    guarded_node: str
    check_node: str
    tool_name: str | None = None

    @property
    def guardrail_name(self) -> str:
        """The guardrail's name."""
        return self.stages.name

    @property
    def shared_stage(self) -> GuardrailExecutionStage:
        """The stage as the shared logic names it."""
        return SHARED_STAGES[self.stage]


def saved_verdict(state: AgentGuardrailsGraphState, guard: Guard) -> dict[str, Any]:
    """The verdict ``guard``'s check saved; the run ends without one.

    Raises:
        AgentRuntimeError: The check saved no verdict.
    """
    verdicts: Mapping[str, Any] = getattr(state, GUARDRAIL_STATE_KEY, None) or {}
    verdict = verdicts.get(guard.check_node)
    if verdict is None:
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR,
            title="Guardrail verdict is missing",
            detail=(
                f"Guardrail '{guard.guardrail_name}' has no saved verdict from "
                f"node '{guard.check_node}' to act on."
            ),
            category=UiPathErrorCategory.SYSTEM,
        )
    return verdict


def merged_updates(*updates: Mapping[str, Any]) -> dict[str, Any]:
    """``updates`` as one state update; their ``inner_state`` parts are combined."""
    merged: dict[str, Any] = {}
    for update in updates:
        for key, value in update.items():
            if key == "inner_state" and key in merged:
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value
    return merged


class LowCodeAction(GuardrailAction):
    """A shared action with what low-code adds: its nodes, its data and its edits."""

    node_suffix: ClassVar[str]

    def nodes(self, guard: Guard) -> Sequence[tuple[str, GuardNode]]:
        """The action's nodes, in order: a failed check goes to the first.

        Args:
            guard: The guardrail and stage they act for.

        Returns:
            ``(name, node)`` pairs; by default one node named after the check.
        """
        name = node_name(
            guard.scope, guard.stage, guard.guardrail_name, self.node_suffix
        )
        return [(name, self._act_node(guard))]

    def data(
        self,
        state: AgentGuardrailsGraphState,
        guard: Guard,
        verdict: Mapping[str, Any],
    ) -> str | dict[str, Any]:
        """The flagged content the action receives: the payload the check sent."""
        return verdict["payload"]

    def update(
        self,
        state: AgentGuardrailsGraphState,
        guard: Guard,
        edited: str | dict[str, Any] | None,
    ) -> dict[str, Any]:
        """The state update writing back the action's edit; none by default."""
        return {}

    def _act_node(self, guard: Guard) -> GuardNode:
        async def act(state: AgentGuardrailsGraphState) -> dict[str, Any]:
            verdict = saved_verdict(state, guard)
            edited = guard.stages.act(
                verdict,
                self.data(state, guard, verdict),
                scope=guard.scope,
                stage=guard.shared_stage,
                component=guard.tool_name,
            )
            return merged_updates(
                self.update(state, guard, edited),
                files_let_through(state),
                {GUARDRAIL_STATE_KEY: {guard.check_node: None}},
            )

        return act


def _flagged_files_note(result: GuardrailValidationResult) -> str:
    context = current_action_context()
    flagged = {i.lower() for i in result.flagged_attachment_ids or []}
    names = [
        printable
        for attachment in (context.attachments if context else ())
        if attachment.id.lower() in flagged
        and (printable := printable_file_name(attachment.file_name))
    ]
    return f"\nFlagged files: {', '.join(names)}" if names else ""


@dataclass
class LowCodeBlockAction(LowCodeAction, AgentJsonBlockAction):
    """End the run with the low-code Block error, naming the files flagged."""

    node_suffix: ClassVar[str] = "block"

    def handle_validation_result(
        self,
        result: GuardrailValidationResult,
        data: str | dict[str, Any],
        guardrail_name: str,
    ) -> str | dict[str, Any] | None:
        """Raise the violation of a failed ``result``."""
        if result.result != GuardrailValidationResultType.VALIDATION_FAILED:
            return None
        raise GuardrailBlockException(
            title="Guardrail violation",
            detail=(
                f"Execution was blocked by guardrail [{guardrail_name}], with "
                f"reason: {self.configured_reason}{_flagged_files_note(result)}"
            ),
        )


@dataclass
class LowCodeLogAction(LowCodeAction, AgentJsonLogAction):
    """Log a violation as the low-code Log action does, and go on."""

    node_suffix: ClassVar[str] = "log"

    def handle_validation_result(
        self,
        result: GuardrailValidationResult,
        data: str | dict[str, Any],
        guardrail_name: str,
    ) -> str | dict[str, Any] | None:
        """Log a failed ``result``; never change the content."""
        if result.result != GuardrailValidationResultType.VALIDATION_FAILED:
            return None
        context = current_action_context()
        scope = context.scope.name if context and context.scope else None
        stage = (
            _STAGE_NAMES.get(context.execution_stage)
            if context and context.execution_stage
            else None
        )
        message = (
            self.message
            or f"Guardrail [{guardrail_name}] validation failed for [{scope}] [{stage}] with the following reason: {_failure_details(result)}"
        )
        _log_action_logger.log(self.severity_level, message)
        return None
