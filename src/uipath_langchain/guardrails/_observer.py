"""The checks and actions of guardrails, for a runtime that reports them.

A runtime that reports each guardrail check and action, as telemetry events,
registers an observer. It is told after every check what was checked and how it
ended, and after every action what the action did. Without one, nothing is built
and nothing is told. An observer that raises is logged and never stops a check.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from uipath.core.guardrails import DeterministicGuardrail, GuardrailScope
from uipath.platform.guardrails import BuiltInValidatorGuardrail
from uipath.platform.guardrails.decorators import GuardrailExecutionStage

logger = logging.getLogger(__name__)

CheckOutcome = Literal["passed", "failed", "not_evaluated", "errored"]
"""How a check ended.

``not_evaluated``: the check could not run and failed closed; its action runs.
``errored``: the evaluation raised; no action runs and the error ends the run.
"""

ActionOutcome = Literal["completed", "raised", "paused", "approved", "rejected"]
"""How an action ended.

``completed`` and ``raised``: it returned or raised without asking anyone, as a
Log or a Block does. ``paused``: it waits for a reviewer. ``approved`` and
``rejected``: the reviewer's decision, told once, when the run resumes.
"""


@dataclass(frozen=True)
class GuardrailCheckInfo:
    """Which guardrail ran, where, and with which action.

    Attributes:
        guardrail: The guardrail: a built-in validator, or a custom guardrail's rules.
        guardrail_name: Its name.
        guardrail_type: ``builtInValidator`` or ``custom``, as the guardrail says.
        validator_type: A built-in validator's type, such as ``pii_detection``.
        detection_scope: ``Text``, ``Files`` or ``Both`` for a built-in validator.
        enabled_for_evals: Whether the guardrail also runs in evaluations.
        guardrail_scopes: The scopes the guardrail is configured for.
        scope: The scope of this check.
        stage: Before or after the guarded step.
        tool_name: The guarded tool, on Tool scope.
        action: The action taken on a violation.
        action_type: ``Block``, ``Log``, ``Filter`` or ``Escalate``.
        severity_level: A Log action's level, such as ``Warning``.
        recipient_type: An Escalate action's recipient type, if it has one.
        files_sent: How many files were sent with the evaluation.
        files_flagged: How many of them the service flagged.
    """

    guardrail: BuiltInValidatorGuardrail | DeterministicGuardrail
    guardrail_name: str
    guardrail_type: str
    validator_type: str | None
    detection_scope: str | None
    enabled_for_evals: bool | None
    guardrail_scopes: tuple[GuardrailScope, ...]
    scope: GuardrailScope | None
    stage: GuardrailExecutionStage | None
    tool_name: str | None
    action: Any
    action_type: str | None
    severity_level: str | None
    recipient_type: str | None
    files_sent: int
    files_flagged: int


@dataclass(frozen=True)
class GuardrailCheckEvent:
    """One check, once it decided.

    Attributes:
        info: What was checked.
        outcome: Passed, failed, could not be evaluated, or raised.
        reason: The guardrail's reason, as the result gives it.
        error_type: Why the check could not be evaluated, when it could not.
        evaluation_span_id: The evaluation's span id, as a GUID, if known.
        error: What the evaluation raised, when it ``errored``. The observer is
            told while the check's stage container is still the running one.
    """

    info: GuardrailCheckInfo
    outcome: CheckOutcome
    reason: str | None
    error_type: str | None
    evaluation_span_id: str | None
    error: BaseException | None = None


@dataclass(frozen=True)
class GuardrailActionEvent:
    """One action taken on a failed check.

    Attributes:
        info: The check it acted on.
        outcome: How it ended.
        error: What it raised, when it raised or the review was rejected.
        reviewed_by: Who decided the review.
        data_modified_by_reviewer: Whether the reviewer changed the inputs or
            outputs; ``None`` outside a decision.
    """

    info: GuardrailCheckInfo
    outcome: ActionOutcome
    error: BaseException | None = None
    reviewed_by: str | None = None
    data_modified_by_reviewer: bool | None = None


class GuardrailObserver(Protocol):
    """Told about every guardrail check and action."""

    def checked(self, event: GuardrailCheckEvent) -> None:
        """A check decided."""
        ...

    def acted(self, event: GuardrailActionEvent) -> None:
        """An action ran on a failed check."""
        ...


_observer: GuardrailObserver | None = None


def register_guardrail_observer(observer: GuardrailObserver | None) -> None:
    """Let the runtime report the guardrail checks and actions."""
    global _observer
    _observer = observer


def guardrail_observer() -> GuardrailObserver | None:
    return _observer


def observe_check(event: Callable[[], GuardrailCheckEvent]) -> None:
    """Tell the observer about the check ``event`` builds; build it only for one."""
    observer = _observer
    if observer is None:
        return
    try:
        observer.checked(event())
    except Exception:
        logger.warning("The guardrail observer failed on a check", exc_info=True)


def observe_action(event: Callable[[], GuardrailActionEvent]) -> None:
    """Tell the observer about the action ``event`` builds; build it only for one."""
    observer = _observer
    if observer is None:
        return
    try:
        observer.acted(event())
    except Exception:
        logger.warning("The guardrail observer failed on an action", exc_info=True)
