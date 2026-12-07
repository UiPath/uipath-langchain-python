"""The reviews an escalation pauses the run for, for a runtime that traces them.

A runtime that shows a review while the run waits registers a tracker: it is told
when the review starts waiting and when it is decided. Without one, the action's
span records the review once it is decided.
"""

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from opentelemetry.trace import SpanContext
from uipath.core.guardrails import GuardrailScope
from uipath.platform.guardrails.decorators import GuardrailExecutionStage


@dataclass(frozen=True)
class GuardrailReview:
    """A review that a guardrail's action asked for."""

    guardrail_name: str
    scope: GuardrailScope | None
    stage: GuardrailExecutionStage | None
    evaluation_span_id: str | None
    parent: SpanContext | None
    attributes: Mapping[str, Any] = field(default_factory=dict)
    assigned_to: str | None = None
    checked_at: int | None = None


@dataclass(frozen=True)
class GuardrailReviewOutcome:
    """How a review was decided."""

    approved: bool
    reviewed_by: str | None = None
    reason: str | None = None
    reviewed_inputs: Any = None
    reviewed_outputs: Any = None
    task_id: Any = None
    error: BaseException | None = None


class GuardrailReviewTracker(Protocol):
    """Traces the reviews that pause a run."""

    def paused(self, review: GuardrailReview) -> None:
        """``review`` waits for a person, and the run pauses."""
        ...

    def decided(self, review: GuardrailReview, outcome: GuardrailReviewOutcome) -> None:
        """``review`` was decided, after the run resumed."""
        ...


_tracker: GuardrailReviewTracker | None = None


def register_guardrail_review_tracker(tracker: GuardrailReviewTracker | None) -> None:
    """Let the runtime trace the reviews that pause a run."""
    global _tracker
    _tracker = tracker


def review_tracker() -> GuardrailReviewTracker | None:
    return _tracker


_outcomes: ContextVar[list[GuardrailReviewOutcome] | None] = ContextVar(
    "uipath_guardrail_review_outcomes", default=None
)


def note_review_outcome(outcome: GuardrailReviewOutcome) -> None:
    """Called by an action once its review is decided."""
    outcomes = _outcomes.get()
    if outcomes is not None:
        outcomes.append(outcome)


@contextmanager
def noting_review_outcomes() -> Generator[list[GuardrailReviewOutcome]]:
    outcomes: list[GuardrailReviewOutcome] = []
    token = _outcomes.set(outcomes)
    try:
        yield outcomes
    finally:
        _outcomes.reset(token)


def review_outcome(
    outcomes: list[GuardrailReviewOutcome], error: BaseException | None
) -> GuardrailReviewOutcome:
    """The outcome the action noted, or one read from how it ended."""
    if outcomes:
        outcome = outcomes[-1]
        return (
            outcome if error is None else replace(outcome, approved=False, error=error)
        )
    return GuardrailReviewOutcome(approved=error is None, error=error)


def action_assignee(action: Any) -> str | None:
    """Who the action's task goes to, as the review names them."""
    for recipient in (
        getattr(action, "recipient", None),
        getattr(action, "agent_recipient", None),
    ):
        name = getattr(recipient, "display_name", None) or getattr(
            recipient, "value", None
        )
        if isinstance(name, str) and name:
            return name
    assignee = getattr(action, "assignee", None)
    return assignee if isinstance(assignee, str) and assignee else None
