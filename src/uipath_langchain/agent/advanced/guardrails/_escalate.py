"""The ``agent.json`` Escalate action, mapped onto the middleware ``EscalateAction``."""

import asyncio
import dataclasses
import logging
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, NotRequired, cast

from langchain.agents.middleware import AgentMiddleware, AgentState
from uipath.agent.models.agent import (
    AgentGuardrailEscalateAction,
    ArgumentEmailRecipient,
    ArgumentGroupNameRecipient,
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
from uipath.platform.action_center.tasks import TaskRecipient
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)
from uipath_langchain.agent.tools.escalation_recipient import resolve_recipient_value
from uipath_langchain.agent.tools.utils import (
    SOLUTION_LOCAL_FOLDER_PLACEHOLDERS,
)
from uipath_langchain.guardrails.escalate_action import EscalateAction
from uipath_langchain.guardrails.middlewares._spans import ConfiguredReason

logger = logging.getLogger(__name__)


_ESCALATION_TITLE = "Agents Guardrail Task"

_RESOLVED_UP_FRONT = (
    StandardRecipient,
    WorkloadRecipient,
    RoundRobinRecipient,
    CustomAssigneesRecipient,
)

_RESOLVED_AT_RUN_TIME = (
    AssetRecipient,
    ArgumentEmailRecipient,
    ArgumentGroupNameRecipient,
)

# Not private, so deepagents passes it to subagents.
AGENT_INPUT_STATE_KEY = "uipath_guardrail_agent_input"


class _AgentInputState(AgentState[Any]):
    uipath_guardrail_agent_input: NotRequired[dict[str, Any]]


class AgentInputStateMiddleware(AgentMiddleware[Any, Any]):
    """Declare the state key holding the run's input, for argument recipients."""

    state_schema = _AgentInputState


_agent_input: ContextVar[Mapping[str, Any] | None] = ContextVar(
    "uipath_guardrail_agent_input", default=None
)


def _publish_agent_input(state: Mapping[str, Any] | None) -> None:
    """Make the run's input visible to the escalate action."""
    if state is not None:
        _agent_input.set(state.get(AGENT_INPUT_STATE_KEY))


@dataclass
class AgentJsonEscalateAction(EscalateAction, ConfiguredReason):
    """``EscalateAction`` that resolves asset and argument recipients when it fires."""

    agent_recipient: Any = None

    def handle_validation_result(
        self,
        result: GuardrailValidationResult,
        data: str | dict[str, Any],
        guardrail_name: str,
    ) -> str | dict[str, Any] | None:
        """Resolve an asset or argument recipient, then escalate."""
        if result.result != GuardrailValidationResultType.VALIDATION_FAILED:
            return None
        action: EscalateAction = self
        if self.recipient is None and isinstance(
            self.agent_recipient, _RESOLVED_AT_RUN_TIME
        ):
            try:
                recipient = (
                    _run_to_completion(resolve_recipient_value(self.agent_recipient))
                    if isinstance(self.agent_recipient, AssetRecipient)
                    else _resolve_without_io(
                        self.agent_recipient, dict(_agent_input.get() or {})
                    )
                )
            except Exception as exc:
                raise AgentRuntimeError(
                    code=AgentRuntimeErrorCode.TERMINATION_ESCALATION_ERROR,
                    title=f"Guardrail [{guardrail_name}] escalation could not be created",
                    detail=f"The escalation recipient could not be resolved: {exc}",
                    category=UiPathErrorCategory.SYSTEM,
                ) from exc
            action = dataclasses.replace(self, recipient=recipient)
        return EscalateAction.handle_validation_result(
            action, result, data, guardrail_name
        )


# Spans name actions after their class.
AgentJsonEscalateAction.__name__ = EscalateAction.__name__
AgentJsonEscalateAction.__qualname__ = EscalateAction.__qualname__


def _convert_escalate_action(
    guardrail_name: str, action: AgentGuardrailEscalateAction
) -> AgentJsonEscalateAction:
    folder = action.app.folder_name
    recipient: TaskRecipient | None = None
    if isinstance(action.recipient, _RESOLVED_UP_FRONT):
        recipient = _resolve_without_io(action.recipient)
    elif not isinstance(action.recipient, _RESOLVED_AT_RUN_TIME):
        logger.info(
            "Guardrail '%s' escalates to a %s recipient; its escalations are "
            "created unassigned.",
            guardrail_name,
            type(action.recipient).__name__,
        )
    return AgentJsonEscalateAction(
        app_name=action.app.name,
        app_folder_path=None
        if folder in SOLUTION_LOCAL_FOLDER_PLACEHOLDERS
        else folder,
        recipient=recipient,
        title=_ESCALATION_TITLE,
        agent_recipient=action.recipient,
    )


def _resolve_without_io(
    recipient: Any, input_args: dict[str, Any] | None = None
) -> TaskRecipient | None:
    """Run the recipient resolver for a type it maps without awaiting anything."""
    coroutine = resolve_recipient_value(recipient, input_args=input_args)
    try:
        coroutine.send(None)
    except StopIteration as done:
        return cast(TaskRecipient | None, done.value)
    coroutine.close()
    raise RuntimeError(f"{type(recipient).__name__} needs I/O to resolve")


def _run_to_completion(coroutine: Any) -> Any:
    """Run a coroutine from sync code inside the event loop, on its own thread."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coroutine).result()
