"""Verdicts, decisions and errors that guardrail check and action nodes share."""

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Annotated, Any, NotRequired
from uuid import uuid4

from langchain.agents.middleware import (
    AgentState,
    ExtendedModelResponse,
    ModelResponse,
)
from langchain.agents.middleware.types import PrivateStateAttr
from langchain_core.messages import AIMessage
from langgraph.config import get_config
from langgraph.errors import GraphBubbleUp
from langgraph.types import Command
from uipath.core.guardrails import (
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)

from ._grouping import (
    GUARDRAIL_STATE_KEY,
    checking_container,
    in_checked_container,
)

_OUTPUT_ACTIONS_KEY = GUARDRAIL_STATE_KEY


_VERDICTS = (
    GuardrailValidationResultType.PASSED,
    GuardrailValidationResultType.VALIDATION_FAILED,
)


def _evaluation_error(guardrail_name: str, error: Exception) -> AgentRuntimeError:
    """The error that ends the run when a guardrail could not be evaluated."""
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    cause = f"{type(error).__name__}: {error}" if str(error) else type(error).__name__
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR,
        title="Guardrail could not be evaluated",
        detail=f"Guardrail '{guardrail_name}' could not be evaluated: {cause}",
        category=UiPathErrorCategory.SYSTEM,
        status=status if isinstance(status, int) and status > 0 else None,
    )


def _saved_error(error: AgentRuntimeError) -> dict[str, Any]:
    """``error`` as checkpointable state, for a node after the model call to raise."""
    return error.error_info.model_dump(mode="json")


def _restored_error(saved: Mapping[str, Any]) -> AgentRuntimeError:
    """The error ``_saved_error`` saved."""
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode(saved["code"].removeprefix("AGENT_RUNTIME.")),
        title=saved["title"],
        detail=saved["detail"],
        category=UiPathErrorCategory(saved["category"]),
        status=saved.get("status"),
        should_wrap=False,
    )


def _require_verdict(result: GuardrailValidationResult) -> None:
    """End the run on a result that is neither a pass nor a failure.

    ``ENTITLEMENTS_MISSING`` and ``FEATURE_DISABLED`` end the run.
    """
    if result.result in _VERDICTS:
        return
    raise AgentRuntimeError(
        code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION,
        title="Guardrail validation error",
        detail=result.reason
        or f"Guardrail validation returned unexpected result: {result.result.value}",
        category=UiPathErrorCategory.DEPLOYMENT,
    )


def _merge_output_actions(
    current: dict[str, Any] | None, update: dict[str, Any] | None
) -> dict[str, Any]:
    """Merge pending output actions by hook name; a ``None`` entry removes one."""
    merged = {**(current or {}), **(update or {})}
    return {name: action for name, action in merged.items() if action is not None}


class _OutputActionState(AgentState[Any]):
    """Agent state with the actions waiting for their node, keyed by that node."""

    uipath_guardrail_output_actions: NotRequired[
        Annotated[dict[str, Any], PrivateStateAttr, _merge_output_actions]
    ]


@dataclass
class _Review:
    """How the checks of the current node run when an action may pause the run.

    A check node saves each failed verdict in ``saved`` and runs no action. The
    action's node runs the same check code with ``verdict``: nothing is evaluated
    again, so resuming the action's node can't change the verdict.
    """

    saved: list[dict[str, Any]] | None = None
    verdict: dict[str, Any] | None = None


_review: ContextVar[_Review | None] = ContextVar(
    "uipath_guardrail_review", default=None
)


@contextmanager
def _saving_verdicts() -> Generator[list[dict[str, Any]]]:
    """Save the failed verdicts of the checks inside; their actions don't run."""
    saved: list[dict[str, Any]] = []
    token = _review.set(_Review(saved=saved))
    try:
        yield saved
    finally:
        _review.reset(token)


@contextmanager
def _acting_on(verdict: Mapping[str, Any]) -> Generator[None]:
    """Run the checks inside on ``verdict`` instead of evaluating them.

    Their spans go in the container the check ran in, if it saved one.
    """
    token = _review.set(_Review(verdict=dict(verdict)))
    try:
        with in_checked_container(verdict.get("container")):
            yield
    finally:
        _review.reset(token)


def _with_container(verdict: dict[str, Any]) -> dict[str, Any]:
    """``verdict`` with the running check's container, if it runs in one."""
    container = checking_container()
    return {**verdict, "container": container} if container else verdict


_decisions: ContextVar[list[Callable[[], None]] | None] = ContextVar(
    "uipath_guardrail_decisions", default=None
)


@contextmanager
def _one_span_per_decision() -> Generator[None]:
    """Record the actions of a node pass only once the pass ends.

    A node that reviews several items runs again from its first line on each
    resume, so the items decided before replay their answer: recording them only
    when the pass ends (or fails) records each decision once.
    """
    decided: list[Callable[[], None]] = []
    token = _decisions.set(decided)
    try:
        yield
    except GraphBubbleUp:
        raise
    except BaseException:
        for record in decided:
            record()
        raise
    else:
        for record in decided:
            record()
    finally:
        _decisions.reset(token)


def _record_decision(record: Callable[[], None]) -> None:
    """Record now, or when the node pass ends if one is collecting."""
    decided = _decisions.get()
    if decided is None:
        record()
    else:
        decided.append(record)


_last_check = 0
_last_check_lock = threading.Lock()


def _checked_at() -> int:
    """The time of a check, in ns, later than every check before it.

    It also tells apart the reviews of one node: two checks can read the same
    clock value, as on Windows.
    """
    global _last_check
    with _last_check_lock:
        _last_check = max(time.time_ns(), _last_check + 1)
        return _last_check


def _pending(node: str, verdict: dict[str, Any] | None) -> dict[str, Any]:
    """The state update that leaves ``verdict`` for ``node``'s action, or clears it."""
    return {_OUTPUT_ACTIONS_KEY: {node: verdict}}


def _verdict_for_node(state: Mapping[str, Any], node: str) -> dict[str, Any] | None:
    return (state.get(_OUTPUT_ACTIONS_KEY) or {}).get(node)


class _PendingAnswers:
    """Message ids of answers with an action left for later: outer checks wait.

    By message id, which copies of the reply keep. Not a ContextVar: LangChain
    runs each hook in a copied context. Bounded, in case a node never runs.
    """

    def __init__(self, size: int = 1024) -> None:
        self._ids: OrderedDict[str, None] = OrderedDict()
        self._size = size
        self._lock = threading.Lock()

    def add(self, message_id: str) -> None:
        with self._lock:
            self._ids[message_id] = None
            self._ids.move_to_end(message_id)
            while len(self._ids) > self._size:
                self._ids.popitem(last=False)

    def discard(self, message_id: str) -> None:
        with self._lock:
            self._ids.pop(message_id, None)

    def __contains__(self, message_id: object) -> bool:
        with self._lock:
            return message_id in self._ids


_pending_answers = _PendingAnswers()


def _pending_key(message_id: str) -> str:
    """``message_id`` within the run's thread, so other runs don't share it."""
    try:
        thread = get_config().get("configurable", {}).get("thread_id")
    except RuntimeError:
        thread = None
    return f"{thread}:{message_id}"


def _with_output_action(
    response: Any, hook_name: str, action: dict[str, Any] | None
) -> ExtendedModelResponse[Any]:
    """``response`` with ``hook_name``'s pending output action set (``None`` clears)."""
    if not isinstance(response, ModelResponse):
        response = ModelResponse(result=[response])
    return ExtendedModelResponse(
        model_response=response,
        command=Command(update={_OUTPUT_ACTIONS_KEY: {hook_name: action}}),
    )


def _mark_pending(response: Any) -> None:
    """Let outer output checks wait: this answer is checked in a node after the model."""
    answer = _last_ai_message(response)
    if answer is None:
        return
    if answer.id is None:
        answer.id = str(uuid4())
    _pending_answers.add(_pending_key(answer.id))


def _last_ai_message(response: Any) -> AIMessage | None:
    """The model's answer in a ``wrap_model_call`` handler's response."""
    if isinstance(response, AIMessage):
        return response
    messages = getattr(response, "result", None) or []
    return next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
