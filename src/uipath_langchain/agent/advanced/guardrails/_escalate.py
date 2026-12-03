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

logger = logging.getLogger(__name__)


# --- Escalate ---

# Title the standard path gives guardrail escalation tasks.
_ESCALATION_TITLE = "Agents Guardrail Task"

_RESOLVED_UP_FRONT = (
    StandardRecipient,
    WorkloadRecipient,
    RoundRobinRecipient,
    CustomAssigneesRecipient,
)

# Read when the escalation fires: an asset can change between runs, and an
# argument recipient comes from the run's input.
_RESOLVED_AT_RUN_TIME = (
    AssetRecipient,
    ArgumentEmailRecipient,
    ArgumentGroupNameRecipient,
)

# --- The agent's input, for argument recipients ---

AGENT_INPUT_STATE_KEY = "uipath_guardrail_agent_input"
"""State key holding the run's input arguments, for argument recipients.

Not private, so deepagents passes it on to every subagent.
"""


class _AgentInputState(AgentState[Any]):
    uipath_guardrail_agent_input: NotRequired[dict[str, Any]]


class AgentInputStateMiddleware(AgentMiddleware[Any, Any]):
    """Declare the state key that holds the run's input arguments.

    The advanced agent wrapper fills it when the agent's middleware includes this
    one, so the main agent and its subagents can resolve argument recipients.
    """

    state_schema = _AgentInputState


_agent_input: ContextVar[Mapping[str, Any] | None] = ContextVar(
    "uipath_guardrail_agent_input", default=None
)


def _publish_agent_input(state: Mapping[str, Any] | None) -> None:
    """Make the run's input arguments in ``state`` visible to the escalate action.

    Called by a guardrail hook before it checks. Each hook runs in its own
    LangGraph task, with its own copy of the context, so the value doesn't
    outlive the hook.
    """
    if state is not None:
        _agent_input.set(state.get(AGENT_INPUT_STATE_KEY))


@dataclass
class AgentJsonEscalateAction(EscalateAction):
    """The middleware ``EscalateAction``, for an ``agent.json`` recipient.

    An asset recipient is read each time an escalation fires: the action is shared
    by the main agent, the subagents and later runs, and the asset may change. An
    argument recipient is read from the run's input arguments, which the guardrail
    hooks publish from state (``AGENT_INPUT_STATE_KEY``).

    If the escalation can't be prepared (the asset can't be read, or the
    argument has no value),
    the run ends with ``TERMINATION_ESCALATION_ERROR`` instead of the content
    going through unreviewed. The middleware would otherwise log the error and
    carry on.
    """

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


# Spans and the enforcement contract name an action after its class ("Escalate"),
# so this subclass keeps the base class's name.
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
        # Tool-output recipients: unassigned, as on the standard path.
        logger.info(
            "Guardrail '%s' escalates to a %s recipient; its escalations are "
            "created unassigned.",
            guardrail_name,
            type(action.recipient).__name__,
        )
    return AgentJsonEscalateAction(
        app_name=action.app.name,
        # A solution-local placeholder means the app is resolved just in time.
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
