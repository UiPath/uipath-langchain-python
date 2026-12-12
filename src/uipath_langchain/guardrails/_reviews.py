"""The reviews an escalation pauses the run for, for a runtime that traces them.

A runtime that shows a review while the run waits registers a tracker: it is told
when the review starts waiting and when it is decided. Without one, the review is
written as a "Review task" span by ``middlewares._review_spans``.
"""

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from langchain_core.runnables.config import var_child_runnable_config
from langgraph._internal._constants import (
    CONFIG_KEY_SCRATCHPAD,
    CONFIG_KEY_SEND,
    RESUME,
)
from opentelemetry.trace import SpanContext
from uipath.core.guardrails import GuardrailScope
from uipath.platform.guardrails.decorators import GuardrailExecutionStage


@dataclass(frozen=True)
class GuardrailReview:
    """A review that a guardrail's action asked for.

    ``task_id`` and ``task_url`` are set when the action created its task before
    the run paused and says so through ``review_details`` (see
    :func:`action_review_details`).
    """

    guardrail_name: str
    scope: GuardrailScope | None
    stage: GuardrailExecutionStage | None
    evaluation_span_id: str | None
    parent: SpanContext | None
    attributes: Mapping[str, Any] = field(default_factory=dict)
    assigned_to: str | None = None
    checked_at: int | None = None
    task_id: Any = None
    task_url: str | None = None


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
    completed_at: int | None = None
    """When the reviewer completed the task, in ns."""
    fresh: bool = True
    """The answer is new to this pass, not one an earlier pass read and replayed."""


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
    outcomes: list[GuardrailReviewOutcome],
    error: BaseException | None,
    *,
    fresh: bool = True,
) -> GuardrailReviewOutcome:
    """The outcome the action noted, or one read from how it ended."""
    if not outcomes:
        return GuardrailReviewOutcome(approved=error is None, error=error, fresh=fresh)
    if error is None:
        return replace(outcomes[-1], fresh=fresh)
    return replace(outcomes[-1], approved=False, error=error, fresh=fresh)


class _Answers:
    """The answers the running node's interrupts read, by their place in its list."""

    def __init__(self, scratchpad: Any) -> None:
        self._scratchpad = scratchpad
        self._before = len(self._resume_values())
        self.read: list[int] = []

    def _resume_values(self) -> list[Any]:
        return getattr(self._scratchpad, "resume", None) or []

    def fresh(self) -> bool:
        """Whether one of them is the answer this resume sent.

        An answer sent without an interrupt id joins the list when it is read;
        one sent by id is in the list before the node runs, as its last.
        """
        if self._scratchpad is None:
            return False
        answers = self._resume_values()
        if len(answers) > self._before:
            return True
        if self._scratchpad.get_null_resume(False) is not None:
            return False
        return bool(self.read) and max(self.read) == len(answers) - 1


@contextmanager
def reading_answers() -> Generator[_Answers]:
    """The answers an ``interrupt()`` inside reads.

    A node runs again from its first line on resume: LangGraph replays the
    answers its earlier passes read, in order, before the new one.
    ``interrupt()`` sends the list up to the answer it reads; the send is
    watched for the duration of the call.
    """
    config = var_child_runnable_config.get()
    configurable = (config or {}).get("configurable") or {}
    send = configurable.get(CONFIG_KEY_SEND)
    scratchpad = configurable.get(CONFIG_KEY_SCRATCHPAD)
    answers = _Answers(scratchpad)
    if config is None or send is None or scratchpad is None:
        yield answers
        return

    def watched(writes: Any) -> Any:
        for channel, value in writes:
            if channel == RESUME and isinstance(value, list):
                answers.read.append(len(value) - 1)
        return send(writes)

    token = var_child_runnable_config.set(
        {**config, "configurable": {**configurable, CONFIG_KEY_SEND: watched}}
    )
    try:
        yield answers
    finally:
        var_child_runnable_config.reset(token)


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


def action_review_details(action: Any, verdict: Mapping[str, Any]) -> Mapping[str, Any]:
    """What the action tells about its review: ``task_id``, ``task_url``, ``assigned_to``.

    Empty unless the action has a ``review_details(verdict)`` method, as an action
    that creates its task in an earlier node does.
    """
    review_details = getattr(action, "review_details", None)
    if not callable(review_details):
        return {}
    details = review_details(verdict)
    return details if isinstance(details, Mapping) else {}
