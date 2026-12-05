"""Base class for built-in UiPath guardrail middlewares."""

import ast
import asyncio
import inspect
import json
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Generator, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from typing import Annotated, Any, Literal, NamedTuple, NotRequired, Sequence, cast
from uuid import uuid4

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ExtendedModelResponse,
    ModelRequest,
    ModelResponse,
    after_agent,
    before_agent,
    wrap_tool_call,
)
from langchain.agents.middleware.types import PrivateStateAttr
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
    convert_to_messages,
)
from langchain_core.tools import BaseTool
from langgraph.config import get_config
from langgraph.errors import GraphBubbleUp
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.runtime import Runtime
from langgraph.types import Command
from uipath.core.guardrails import (
    DeterministicGuardrail,
    DeterministicGuardrailsService,
    GuardrailScope,
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform import UiPath
from uipath.platform.errors import EnrichedException
from uipath.platform.guardrails import (
    DETECTION_SCOPE_PARAMETER_ID,
    BuiltInValidatorGuardrail,
    DetectionScope,
    GuardrailAttachment,
    detection_scope_includes_files,
)
from uipath.platform.guardrails.decorators import (
    GuardrailExecutionStage,
    LogAction,
)
from uipath.platform.guardrails.decorators._exceptions import GuardrailBlockException
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.attachments.job_attachments import (
    referenced_guardrail_attachments,
)
from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    centralized_guardrail_error,
)

from .._action_context import (
    GuardrailActionContext,
    _action_context,
    component_label,
)
from ..models import GuardrailAction
from ._attachments import (
    NO_TEXT_PLACEHOLDER,
    build_registry,
    output_references,
    registry_references,
    tool_result_references,
)
from ._enforcement import EnforcementContext
from ._grouping import (
    GUARDRAIL_STATE_KEY,
    checked_container_context,
    checking_container,
    guardrail_stage,
    guardrails_in_use,
    in_checked_container,
    register_guardrail_node,
)
from ._spans import (
    current_span_context,
    guardrail_action_span,
    guardrail_evaluation_span,
    record_guardrail_action_span,
    set_validation_result,
)
from ._utils import (
    convert_block_exception,
    create_modified_tool_request,
    create_modified_tool_result,
    extract_text_from_messages,
    sanitize_tool_name,
)

logger = logging.getLogger(__name__)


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

    ``ENTITLEMENTS_MISSING`` and ``FEATURE_DISABLED`` end it the way the
    low-code guardrail nodes do.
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


def _pending(node: str, verdict: dict[str, Any] | None) -> dict[str, Any]:
    """The state update that leaves ``verdict`` for ``node``'s action, or clears it."""
    return {_OUTPUT_ACTIONS_KEY: {node: verdict}}


def _verdict_for_node(state: Mapping[str, Any], node: str) -> dict[str, Any] | None:
    return (state.get(_OUTPUT_ACTIONS_KEY) or {}).get(node)


ModelHandler = Callable[[ModelRequest], Awaitable[Any]]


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


_HOOK_STAGES = {
    (True, True): "pre_and_post",
    (True, False): "pre",
    (False, True): "post",
}


StateHook = Callable[[Mapping[str, Any]], dict[str, Any] | None]


class _ModelGuardrailHook(AgentMiddleware):
    """One guardrail's checks around the model call."""

    def __init__(
        self,
        name: str,
        wrap: Callable[[ModelRequest, ModelHandler], Awaitable[Any]],
        before: StateHook | None = None,
        after: StateHook | None = None,
    ) -> None:
        super().__init__()
        self._hook_name = name
        self._wrap = wrap
        self._before = before
        self._after = after

    @property
    def name(self) -> str:
        """The hook's name, unique per guardrail and stage."""
        return self._hook_name

    async def awrap_model_call(self, request: ModelRequest, handler: Any) -> Any:
        """Check the model's input and output around ``handler``."""
        return await self._wrap(request, handler)


class _WithInputCheck(_ModelGuardrailHook):
    """An input check whose action may pause the run, in the node before the model."""

    async def abefore_model(
        self, state: AgentState[Any], runtime: Runtime
    ) -> dict[str, Any] | None:
        """Check the input; resuming a paused action re-runs only this node."""
        assert self._before is not None
        return self._before(state)


class _WithOutputAction(_ModelGuardrailHook):
    """Output actions that may pause the run, in the node after the model."""

    state_schema = _OutputActionState

    async def aafter_model(
        self, state: AgentState[Any], runtime: Runtime
    ) -> dict[str, Any] | None:
        """Run the action the output check left for this node, if any."""
        assert self._after is not None
        return self._after(state)


class _WithInputCheckAndOutputAction(_WithInputCheck, _WithOutputAction):
    """Both of the above."""


NodeUpdate = dict[str, Any] | Command[Any] | None
NodeHook = Callable[[Mapping[str, Any]], NodeUpdate | Awaitable[NodeUpdate]]


class _GuardrailNode(AgentMiddleware):
    """A check or an action in a node of its own, for actions that may pause."""

    state_schema = _OutputActionState

    def __init__(self, name: str, run: NodeHook) -> None:
        super().__init__()
        self._node_name = name
        self._hook = run

    async def _run(
        self, state: Mapping[str, Any], hook: NodeHook | None = None
    ) -> dict[str, Any] | None:
        with _one_span_per_decision():
            update = (hook or self._hook)(state)
            if inspect.isawaitable(update):
                update = await update
        # LangGraph applies a node's Command as it does a dict: a released tool
        # result replays the tool's own writes, which may share a key.
        return cast(dict[str, Any] | None, update)

    @property
    def name(self) -> str:
        """The node's name, unique per guardrail, stage and role."""
        return self._node_name


class _BeforeAgentNode(_GuardrailNode):
    async def abefore_agent(
        self, state: AgentState[Any], runtime: Runtime
    ) -> dict[str, Any] | None:
        """Run the check or action before the agent."""
        return await self._run(state)


class _AfterAgentNode(_GuardrailNode):
    async def aafter_agent(
        self, state: AgentState[Any], runtime: Runtime
    ) -> dict[str, Any] | None:
        """Run the check or action after the agent."""
        return await self._run(state)


class _BeforeModelNode(_GuardrailNode):
    async def abefore_model(
        self, state: AgentState[Any], runtime: Runtime
    ) -> dict[str, Any] | None:
        """Run the check or action before the model."""
        return await self._run(state)


class _AfterModelNode(_GuardrailNode):
    async def aafter_model(
        self, state: AgentState[Any], runtime: Runtime
    ) -> dict[str, Any] | None:
        """Run the check or action after the model."""
        return await self._run(state)


class _ToolOutputNode(_GuardrailNode):
    """A tool result step before the next model call, and one when the run ends.

    ``after_agent`` hooks run in reverse list order, so the instance that checks
    before the model acts when the run ends, and the other way round.
    """

    def __init__(
        self, name: str, before_model: NodeHook, after_agent: NodeHook
    ) -> None:
        super().__init__(name, before_model)
        self._at_end = after_agent

    async def abefore_model(
        self, state: AgentState[Any], runtime: Runtime
    ) -> dict[str, Any] | None:
        """Before the model reads the tool results."""
        return await self._run(state)

    async def aafter_agent(
        self, state: AgentState[Any], runtime: Runtime
    ) -> dict[str, Any] | None:
        """When the run ends without another model call."""
        return await self._run(state, self._at_end)


class _ToolOutputActionNode(_ToolOutputNode):
    """Also, when a run starts, remove the results an earlier run left unreviewed."""

    def __init__(
        self,
        name: str,
        before_model: NodeHook,
        after_agent: NodeHook,
        before_agent: NodeHook,
    ) -> None:
        super().__init__(name, before_model, after_agent)
        self._at_start = before_agent

    async def abefore_agent(
        self, state: AgentState[Any], runtime: Runtime
    ) -> dict[str, Any] | None:
        """A resume doesn't run this node: a review still held is unfinished."""
        return await self._run(state, self._at_start)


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


_REVIEW_PENDING = "This tool result is waiting for a guardrail review."
_REVIEW_UNFINISHED = (
    "This tool result was removed: its guardrail review did not finish."
)

# The guardrails that checked the result of one tool call in its task, by call id:
# action node -> version of the result it checked. Set by the outermost guardrail.
_tool_checks: ContextVar[dict[str, dict[str, int]] | None] = ContextVar(
    "uipath_guardrail_tool_checks", default=None
)


_HELD_PREFIX = "held:"


def _held_key(call_id: str) -> str:
    """Where a tool result waiting for review is kept, out of the messages."""
    return f"{_HELD_PREFIX}{call_id}"


def _held_in(result: ToolMessage | Command[Any], call_id: str) -> dict[str, Any] | None:
    """The held result a guardrail inside this one left in the tool's result."""
    if isinstance(result, Command) and isinstance(result.update, dict):
        return (result.update.get(_OUTPUT_ACTIONS_KEY) or {}).get(_held_key(call_id))
    return None


def _hold(
    result: ToolMessage | Command[Any],
    call_id: str,
    held: dict[str, Any],
    verdicts: Mapping[str, Any],
) -> Command[Any] | None:
    """``result`` held for review whole, with a placeholder message in its place.

    The content, the artifact, the other messages and the other state writes of
    the result wait in ``held`` until no review is left. ``None`` if the result
    can't be held: a ``Command`` whose update isn't a dict, that routes the run,
    or that carries no message for the call.
    """
    if isinstance(result, ToolMessage):
        messages: list[BaseMessage] = [result]
        writes: dict[str, Any] = {}
    elif (
        isinstance(result, Command)
        and isinstance(result.update, dict)
        and result.graph is None
        and not result.goto
        and result.resume is None
    ):
        writes = dict(result.update)
        messages = convert_to_messages(writes.pop("messages", None) or [])
    else:
        return None
    message = next(
        (
            m
            for m in messages
            if isinstance(m, ToolMessage) and m.tool_call_id == call_id
        ),
        None,
    )
    if message is None:
        return None
    actions = dict(writes.pop(_OUTPUT_ACTIONS_KEY, None) or {})
    if "writes" not in held:
        held = {
            **held,
            "artifact": message.artifact,
            "messages": [m for m in messages if m is not message],
            "writes": list(writes.items()),
        }
    placeholder = message.model_copy(
        update={"content": _REVIEW_PENDING, "artifact": None}
    )
    return Command(
        update={
            "messages": [placeholder],
            _OUTPUT_ACTIONS_KEY: {**actions, _held_key(call_id): held, **verdicts},
        }
    )


def _content_after(content: Any, modified: str | dict[str, Any], call_id: str) -> Any:
    """A tool result's content once an action changed it."""
    edited = create_modified_tool_result(
        ToolMessage(content=content, tool_call_id=call_id), modified
    )
    return edited.content if isinstance(edited, ToolMessage) else content


def _with_output_edit(
    tool_result: ToolMessage | Command[Any],
    call_id: str,
    held: dict[str, Any] | None,
    modified: str | dict[str, Any] | None,
) -> ToolMessage | Command[Any]:
    """``tool_result`` once an action that doesn't pause changed it, if it did.

    A held result gets the change in its held content, as a new version.
    """
    if modified is None:
        return tool_result
    if held is None:
        passed = (_tool_checks.get() or {}).get(call_id) or {}
        for node in passed:
            passed[node] = -1  # they checked the result before this change
        return create_modified_tool_result(tool_result, modified)
    edited = {
        **held,
        "content": _content_after(held["content"], modified, call_id),
        "version": held["version"] + 1,
    }
    return _hold(tool_result, call_id, edited, {}) or tool_result


def _tool_message(messages: Sequence[BaseMessage], call_id: str) -> ToolMessage | None:
    return next(
        (
            m
            for m in reversed(messages)
            if isinstance(m, ToolMessage) and m.tool_call_id == call_id
        ),
        None,
    )


def _review_waits(
    actions: Mapping[str, Any], call_id: str, held: Mapping[str, Any]
) -> bool:
    """Whether a review still waits for the held result of ``call_id``."""
    return any(
        name.endswith(f":{call_id}") and not name.startswith(_HELD_PREFIX) and verdict
        for name, verdict in actions.items()
    ) or any(
        version < held["version"] and node not in held["visited"]
        for node, version in held["seen"].items()
    )


def _released(
    state: Mapping[str, Any], actions: Mapping[str, Any], update: dict[str, Any]
) -> dict[str, Any] | Command[Any] | None:
    """``update``, with each held result no review waits for written as the tool
    returned it: its content into its message, then its other messages and writes.

    A review waits while a guardrail has a verdict on the result, or while one that
    checked an older version of it hasn't had its turn to check it again.
    """
    messages = state.get("messages", [])
    released: list[BaseMessage] = []
    writes: list[tuple[str, Any]] = []
    for key, held in actions.items():
        if not key.startswith(_HELD_PREFIX) or not held:
            continue
        call_id = key.removeprefix(_HELD_PREFIX)
        if _review_waits(actions, call_id, held):
            continue
        message = _tool_message(messages, call_id)
        update[key] = None
        if message is not None:
            released.append(
                message.model_copy(
                    update={
                        "content": held["content"],
                        "artifact": held.get("artifact"),
                    }
                )
            )
            released.extend(held.get("messages") or [])
            writes.extend((name, value) for name, value in held.get("writes") or [])
    if not update and not released:
        return None
    result: dict[str, Any] = {_OUTPUT_ACTIONS_KEY: update}
    if released:
        result["messages"] = released
    if writes:
        return Command(update=[*result.items(), *writes])
    return result


class _Viewed(NamedTuple):
    """A message as the model will read it once the held results are released."""

    message: BaseMessage
    held: bool = False


def _held_results(state: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """The tool results held for review, by call id."""
    actions = (state or {}).get(_OUTPUT_ACTIONS_KEY) or {}
    return {
        key.removeprefix(_HELD_PREFIX): held
        for key, held in actions.items()
        if key.startswith(_HELD_PREFIX) and held
    }


def _as_released(state: Mapping[str, Any] | None) -> list[_Viewed]:
    """The messages as the model will read them once the held results are released.

    A guardrail listed before the one reviewing a result checks the model's input
    before the release, so it checks this.
    """
    messages = list((state or {}).get("messages") or [])
    held = _held_results(state)
    if not held:
        return [_Viewed(message) for message in messages]
    viewed: list[_Viewed] = []
    extras: list[_Viewed] = []
    for message in messages:
        call_id = message.tool_call_id if isinstance(message, ToolMessage) else None
        record = held.get(call_id) if call_id is not None else None
        if call_id is None or record is None:
            viewed.append(_Viewed(message))
            continue
        content = {"content": record["content"], "artifact": record.get("artifact")}
        viewed.append(_Viewed(message.model_copy(update=content), held=True))
        extras.extend(
            _Viewed(extra, held=True) for extra in record.get("messages") or []
        )
    return [*viewed, *extras]


def _with_held_results(state: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    """``state`` with its messages as the model will read them."""
    if state is None or not _held_results(state):
        return state
    return {**state, "messages": [viewed.message for viewed in _as_released(state)]}


def _tool_input(tool_call: Mapping[str, Any]) -> str | dict[str, Any]:
    args = tool_call.get("args", {})
    return args if isinstance(args, dict) else str(args)


def _call_key(call: Mapping[str, Any], position: int) -> str:
    """Where a tool call's verdict and reviewed arguments are kept.

    Its id, or its position in the model's answer when it has none, so two calls
    without an id are reviewed apart.
    """
    call_id = call.get("id")
    return str(call_id) if call_id is not None else f"#{position}"


def _reviewed_args(
    args: Mapping[str, dict[str, Any]], call_id: Any
) -> dict[str, Any] | None:
    return args.get(str(call_id)) if call_id is not None else None


def _block_with_tool_args(block: Any, args: Mapping[str, dict[str, Any]]) -> Any:
    """A content block with the reviewed arguments of its tool call, if any."""
    if not isinstance(block, dict):
        return block
    if block.get("type") == "tool_use":
        edit = _reviewed_args(args, block.get("id"))
        return {**block, "input": edit} if edit is not None else block
    if block.get("type") == "function_call":
        edit = _reviewed_args(args, block.get("call_id") or block.get("id"))
        return {**block, "arguments": json.dumps(edit)} if edit is not None else block
    return block


def _raw_call_with_tool_args(raw: Any, args: Mapping[str, dict[str, Any]]) -> Any:
    """An OpenAI chat tool call with its reviewed arguments, if any."""
    if not isinstance(raw, dict):
        return raw
    edit = _reviewed_args(args, raw.get("id"))
    if edit is None or not isinstance(raw.get("function"), dict):
        return raw
    return {
        **raw,
        "function": {**raw.get("function", {}), "arguments": json.dumps(edit)},
    }


def _with_tool_args(answer: AIMessage, args: Mapping[str, dict[str, Any]]) -> AIMessage:
    """``answer`` with the reviewed arguments of its tool calls, under the same id.

    Also in the provider forms the next model call may be sent: Anthropic
    ``tool_use`` and OpenAI Responses ``function_call`` content blocks, and OpenAI
    chat ``tool_calls`` in ``additional_kwargs``.
    """
    tool_calls = [
        {**call, "args": args[_call_key(call, position)]}
        if _call_key(call, position) in args
        else call
        for position, call in enumerate(answer.tool_calls)
    ]
    content: Any = answer.content
    if isinstance(content, list):
        content = [_block_with_tool_args(block, args) for block in content]
    kwargs = dict(answer.additional_kwargs)
    raw_calls = kwargs.get("tool_calls")
    if isinstance(raw_calls, list):
        kwargs["tool_calls"] = [
            _raw_call_with_tool_args(raw, args) for raw in raw_calls
        ]
    return answer.model_copy(
        update={
            "tool_calls": tool_calls,
            "content": content,
            "additional_kwargs": kwargs,
        }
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


#: ``$guardrailType`` discriminator for built-in validator guardrails. Typed as
#: a ``Literal`` so it satisfies ``BuiltInValidatorGuardrail.guardrail_type``.
BUILT_IN_VALIDATOR_GUARDRAIL_TYPE: Literal["builtInValidator"] = "builtInValidator"

_DETECTION_SCOPE_VALUES = frozenset(member.value for member in DetectionScope)


def _declares_detection_scope(guardrail: BuiltInValidatorGuardrail) -> bool:
    try:
        return any(
            parameter.id.lower() == DETECTION_SCOPE_PARAMETER_ID.lower()
            and isinstance(parameter.value, str)
            and bool(parameter.value.strip())
            for parameter in guardrail.validator_parameters
        )
    except Exception:
        return False


def _get_tool_message_content(result: ToolMessage | Command[Any]) -> Any:
    """Return the raw content from a ToolMessage or the first ToolMessage in a Command."""
    if isinstance(result, ToolMessage):
        return result.content
    if isinstance(result, Command):
        update = result.update if hasattr(result, "update") else {}
        messages = update.get("messages", []) if isinstance(update, dict) else []
        tool_msg = next((m for m in messages if isinstance(m, ToolMessage)), None)
        return tool_msg.content if tool_msg is not None else None
    return None


def _dict_args(request: ToolCallRequest) -> dict[str, Any] | None:
    """The call's arguments, when they are an object."""
    args = request.tool_call.get("args")
    return args if isinstance(args, dict) else None


def _parse_str_content(content: str) -> dict[str, Any]:
    """Parse a string into a dict, trying JSON then ast.literal_eval."""
    try:
        parsed = json.loads(content)
        return parsed if isinstance(parsed, dict) else {"output": parsed}
    except json.JSONDecodeError:
        pass
    try:
        parsed = ast.literal_eval(content)
        return parsed if isinstance(parsed, dict) else {"output": parsed}
    except (ValueError, SyntaxError):
        return {"output": content}


def _apply_text_modification(
    messages: list[BaseMessage],
    original: str,
    modified: str | dict[str, Any] | None,
) -> None:
    """Substitute ``original`` with ``modified`` in the first matching message.

    No-op unless ``modified`` is a string that differs from ``original``.
    """
    if not isinstance(modified, str) or modified == original:
        return
    for msg in messages:
        if (
            isinstance(msg, (HumanMessage, AIMessage))
            and isinstance(msg.content, str)
            and original in msg.content
        ):
            msg.content = msg.content.replace(original, modified, 1)
            return


class BuiltInGuardrailMiddlewareMixin:
    """Mixin providing shared evaluation logic for built-in guardrail middlewares.

    Subclasses must set:
        _guardrail (BuiltInValidatorGuardrail | DeterministicGuardrail): The
            guardrail configuration. A ``DeterministicGuardrail`` is an
            ``agent.json`` custom guardrail: Tool scope only, its rules run locally.
        _name (str): The guardrail name used in log messages.
        action (GuardrailAction): The action to take on violation.
        _tool_names (list[str] | None): Tool names to intercept; None skips all tools.
        _tool_stage (GuardrailExecutionStage): PRE, POST, or PRE_AND_POST evaluation.

    Subclasses may set:
        detection_scope (DetectionScope | None): Which content the guardrail
            evaluates, set through ``_resolve_detection_scope``; None sends no
            ``detectionScope`` parameter.
    """

    _guardrail: BuiltInValidatorGuardrail | DeterministicGuardrail
    _name: str
    action: GuardrailAction
    scopes: Sequence[GuardrailScope]
    _tool_names: list[str] | None = None
    _tool_stage: GuardrailExecutionStage = GuardrailExecutionStage.PRE_AND_POST
    _uipath: UiPath | None = None
    detection_scope: DetectionScope | None = None

    @staticmethod
    def _resolve_detection_scope(
        value: DetectionScope | str | None,
    ) -> DetectionScope | None:
        """Validate a ``detection_scope`` constructor argument.

        Raises:
            ValueError: When ``value`` is neither None, a ``DetectionScope`` member nor
                one of its exact wire values.
        """
        if value is None or isinstance(value, DetectionScope):
            return value
        if isinstance(value, str) and value in _DETECTION_SCOPE_VALUES:
            return DetectionScope(value)
        raise ValueError(
            "detection_scope must be a DetectionScope member or one of 'Text', 'Files', 'Both'"
        )

    def _resolve_tool_names(
        self, tools: Sequence[str | BaseTool] | None
    ) -> list[str] | None:
        """Normalize a mix of tool names / ``BaseTool`` objects to sanitized names.

        Shared by the multi-scope built-in middlewares so their tool handling can't
        drift apart. Returns ``None`` when no tools are given.
        """
        if tools is None:
            return None
        names: list[str] = []
        for tool_or_name in tools:
            if isinstance(tool_or_name, BaseTool):
                names.append(sanitize_tool_name(tool_or_name.name))
            elif isinstance(tool_or_name, str):
                names.append(sanitize_tool_name(tool_or_name))
            else:
                raise ValueError(
                    f"tools must contain strings or BaseTool objects, got {type(tool_or_name)}"
                )
        return names

    def _require_tools_for_tool_scope(self, scopes: Sequence[GuardrailScope]) -> None:
        """Ensure a TOOL-scoped guardrail specifies at least one tool."""
        if GuardrailScope.TOOL in scopes and not self._tool_names:
            raise ValueError(
                "Tool scope is specified but tools is None or empty. "
                "Tool scope guardrails require at least one tool to be specified."
            )

    def _build_scope_instances(self, guardrail_name: str) -> list["AgentMiddleware"]:
        """Build hooks for each configured scope: AGENT/LLM message hooks + TOOL wrap.

        Shared by the multi-scope built-in middlewares (PII / harmful content /
        LLM-as-judge) so their scope wiring stays consistent.
        """
        if isinstance(self._guardrail, DeterministicGuardrail) and any(
            scope != GuardrailScope.TOOL for scope in self.scopes
        ):
            raise ValueError(
                f"Custom guardrail '{self._name}' can only be used with Tool scope."
            )
        instances: list[AgentMiddleware] = []
        if GuardrailScope.AGENT in self.scopes:
            instances.extend(
                self._build_message_hooks(
                    GuardrailScope.AGENT, self._tool_stage, guardrail_name
                )
            )
        if GuardrailScope.LLM in self.scopes:
            instances.extend(
                self._build_message_hooks(
                    GuardrailScope.LLM, self._tool_stage, guardrail_name
                )
            )
        if GuardrailScope.TOOL in self.scopes:
            first, rest = self._build_tool_hooks(guardrail_name)
            instances = [*first, *instances, *rest]
        return instances

    def _get_uipath(self) -> UiPath:
        """Get or create UiPath instance."""
        if self._uipath is None:
            self._uipath = UiPath()
        return self._uipath

    def _enforcement(
        self,
        scope: GuardrailScope | None,
        stage: GuardrailExecutionStage | None,
    ) -> EnforcementContext:
        """Where a check of this guardrail runs and what it does on a violation."""
        return EnforcementContext(
            scope=scope,
            stage=stage,
            action=self.action,
            guardrail_name=self._name,
            guardrail_type=(
                "custom"
                if isinstance(self._guardrail, DeterministicGuardrail)
                else self._guardrail.validator_type
            ),
        )

    @property
    def _pauses(self) -> bool:
        """Whether the action may pause the run, so it acts in a node of its own.

        An action that calls ``interrupt()`` declares ``pauses_run = True``, as
        ``EscalateAction`` does. On resume a node runs again from its first
        line, so its check must not run in the same node.
        """
        return getattr(self.action, "pauses_run", False) is True

    def _evaluated(
        self,
        payload: str | dict[str, Any],
        attachments: list[GuardrailAttachment] | None,
        scope: GuardrailScope | None,
        stage: GuardrailExecutionStage | None,
        tool_args: dict[str, Any] | None = None,
    ) -> GuardrailValidationResult:
        """The verdict on ``payload``: the saved one in an action's node, else a new one."""
        review = _review.get()
        if review is not None and review.verdict is not None:
            return GuardrailValidationResult.model_validate(review.verdict["result"])
        if scope == GuardrailScope.TOOL and stage is not None:
            return self._evaluate_tool_call(stage, payload, attachments, tool_args)
        return self._evaluate_guardrail(
            payload, attachments, enforcement=self._enforcement(scope, stage)
        )

    def _evaluate_guardrail(
        self,
        input_data: str | dict[str, Any],
        attachments: list[GuardrailAttachment] | None = None,
        *,
        enforcement: EnforcementContext | None = None,
    ) -> GuardrailValidationResult:
        """Evaluate the guardrail against input data via the UiPath API.

        ``attachments`` is sent when there is at least one and the scope includes
        files. An empty list, meaning files apply and there are none, is sent only
        when the guardrail asks for files (``Files`` or ``Both``); ``None`` says
        nothing about files, so a text-only evaluation sends the same request as
        before files were supported. When the service
        rejects the attachment references (HTTP 400), the input is evaluated again
        without them, so a file never disables the guardrail. A check the
        organization's AI Trust Layer policy blocked is not retried: it stops the run.
        ``enforcement`` adds the check's ``scope``, ``execution_stage`` and
        ``action_type`` to the request.

        A check that cannot run never lets the content through, as on low-code
        agents: any other error ends the run with ``TERMINATION_GUARDRAIL_ERROR``.
        """
        try:
            return self._verdict_for(input_data, attachments, enforcement=enforcement)
        except (AgentRuntimeError, GraphBubbleUp):
            raise
        except Exception as exc:
            raise _evaluation_error(self._name, exc) from exc

    def _verdict_for(
        self,
        input_data: str | dict[str, Any],
        attachments: list[GuardrailAttachment] | None = None,
        *,
        enforcement: EnforcementContext | None = None,
    ) -> GuardrailValidationResult:
        """Ask the guardrail service for a verdict; any failure raises."""
        guardrail = cast(BuiltInValidatorGuardrail, self._guardrail)
        evaluate = partial(
            self._send_for_evaluation,
            self._get_uipath(),
            input_data,
            enforcement.evaluation_options() if enforcement else {},
        )
        files_apply = detection_scope_includes_files(guardrail)
        files_requested = files_apply and (
            self.detection_scope in (DetectionScope.FILES, DetectionScope.BOTH)
            or _declares_detection_scope(guardrail)
        )
        if not files_apply or attachments is None:
            return evaluate()
        if not attachments:
            return evaluate(attachments=[]) if files_requested else evaluate()
        try:
            return evaluate(attachments=attachments)
        except EnrichedException as exc:
            if exc.status_code != 400:
                raise
            logger.warning(
                "Guardrail '%s' rejected the attachment references (HTTP 400); "
                "re-evaluating without attachments.",
                self._name,
            )
            return evaluate()

    def _send_for_evaluation(
        self,
        uipath: UiPath,
        input_data: str | dict[str, Any],
        options: dict[str, Any],
        **files: Any,
    ) -> GuardrailValidationResult:
        """Send one evaluation request; a centralized block raises its violation."""
        try:
            return uipath.guardrails.evaluate_guardrail(
                input_data,
                cast(BuiltInValidatorGuardrail, self._guardrail),
                **files,
                **options,
            )
        except EnrichedException as exc:
            if (blocked := centralized_guardrail_error(exc)) is not None:
                raise blocked from exc
            raise

    def _evaluate_rules(
        self,
        input_data: str | dict[str, Any],
        tool_args: dict[str, Any] | None,
        *,
        enforcement: EnforcementContext,
    ) -> GuardrailValidationResult:
        """Evaluate a custom guardrail's rules locally, as the standard path does.

        Before the tool runs ``input_data`` is the call's arguments. After it ran
        ``input_data`` is the tool's output and ``tool_args`` the arguments the
        tool received, so a rule can combine both. A rule engine that raises ends
        the run with ``TERMINATION_GUARDRAIL_ERROR``.
        """
        guardrail = cast(DeterministicGuardrail, self._guardrail)
        service = DeterministicGuardrailsService()
        data = input_data if isinstance(input_data, dict) else {"input": input_data}
        with guardrail_evaluation_span(self._name, guardrail.description) as span:
            try:
                if enforcement.stage == GuardrailExecutionStage.POST:
                    result = service.evaluate_post_deterministic_guardrail(
                        input_data=tool_args or {},
                        output_data=data,
                        guardrail=guardrail,
                    )
                else:
                    result = service.evaluate_pre_deterministic_guardrail(
                        input_data=data, guardrail=guardrail
                    )
            except Exception as exc:
                # The engine's message can quote the checked tool data, so only its
                # type is logged or raised, and the cause is not chained.
                error_type = type(exc).__name__
                logger.error(
                    "Guardrail '%s' could not be evaluated (%s)", self._name, error_type
                )
                raise AgentRuntimeError(
                    code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR,
                    title="Guardrail could not be evaluated",
                    detail=(
                        f"Guardrail '{self._name}' could not be evaluated "
                        f"({error_type})."
                    ),
                    category=UiPathErrorCategory.SYSTEM,
                ) from None
            set_validation_result(span, result, enforcement)
        return result

    def _evaluate_tool_call(
        self,
        stage: GuardrailExecutionStage,
        input_data: str | dict[str, Any],
        attachments: list[GuardrailAttachment] | None,
        tool_args: dict[str, Any] | None,
    ) -> GuardrailValidationResult:
        """Evaluate one Tool scope check: custom rules locally, others via the API."""
        enforcement = self._enforcement(GuardrailScope.TOOL, stage)
        if isinstance(self._guardrail, DeterministicGuardrail):
            return self._evaluate_rules(input_data, tool_args, enforcement=enforcement)
        return self._evaluate_guardrail(
            input_data, attachments, enforcement=enforcement
        )

    def _attachments_for(
        self,
        *,
        scope: GuardrailScope,
        stage: GuardrailExecutionStage,
        state: Mapping[str, Any] | None,
        tool_args: Any = None,
        tool_result: Any = None,
    ) -> list[GuardrailAttachment] | None:
        """Return the attachment references one evaluation forwards.

        An agent or LLM input check forwards every file the run holds; an output
        check only the held files the output names. A tool call forwards the held
        files its arguments name, and its result also the files the tool returned.
        ``None`` says nothing about files: the guardrail is scoped to text, by
        ``detection_scope`` or by a ``detectionScope`` validator parameter, or the
        state cannot be read, so the text is evaluated as before instead of failing.

        The files of a tool result held for review count, except at the start of
        a run, where an earlier run left it unreviewed and it is removed.
        """
        if (
            isinstance(self._guardrail, DeterministicGuardrail)
            or self.detection_scope is DetectionScope.TEXT
            or not detection_scope_includes_files(self._guardrail)
        ):
            return None
        try:
            run_starts = (
                scope == GuardrailScope.AGENT and stage == GuardrailExecutionStage.PRE
            )
            registry = build_registry(
                state if run_starts else _with_held_results(state)
            )
            if scope == GuardrailScope.TOOL:
                if stage == GuardrailExecutionStage.PRE:
                    return referenced_guardrail_attachments(tool_args, registry)
                return tool_result_references(tool_result, registry)
            if stage == GuardrailExecutionStage.PRE:
                return registry_references(registry)
            state = state or {}
            output = next(
                (
                    message
                    for message in reversed(state.get("messages") or [])
                    if isinstance(message, AIMessage)
                ),
                None,
            )
            if scope == GuardrailScope.AGENT:
                return output_references(
                    output,
                    registry,
                    structured_response=state.get("structured_response"),
                )
            return output_references(output, registry)
        except Exception:
            logger.debug(
                "Could not collect attachments for guardrail '%s'; evaluating "
                "without files.",
                self._name,
                exc_info=True,
            )
            return None

    def _handle_validation_result(
        self,
        result: GuardrailValidationResult,
        input_data: str | dict[str, Any],
        *,
        scope: GuardrailScope | None = None,
        stage: GuardrailExecutionStage | None = None,
        component: str | None = None,
        input_payload: str | None = None,
    ) -> str | dict[str, Any] | None:
        """Delegate to the action when a violation is detected.

        Publishes the guardrail context (scope / stage / component / the
        guardrail's description, plus the original ``input_payload`` on a POST
        output check) for the duration of the action call so context-aware
        actions (e.g. ``EscalateAction``) can read it instead of requiring it to
        be hardcoded. A result without a verdict ends the run.

        In a check node for an action that may pause the run, the failed verdict
        is saved for the action's node instead.
        """
        _require_verdict(result)
        if result.result != GuardrailValidationResultType.VALIDATION_FAILED:
            return None
        review = _review.get()
        if review is not None and review.saved is not None:
            review.saved.append(
                _with_container(
                    {
                        "result": result.model_dump(mode="json"),
                        "checked_at": time.time_ns(),
                    }
                )
            )
            return None
        token = _action_context.set(
            GuardrailActionContext(
                scope=scope,
                execution_stage=stage,
                component=component,
                description=getattr(self._guardrail, "description", None),
                input_payload=input_payload,
            )
        )
        try:
            if review is not None and review.verdict is not None:
                return self._act_once(result, input_data, scope, stage, review.verdict)
            with guardrail_action_span(
                self._name,
                self.action,
                result,
                enforcement=self._enforcement(scope, stage),
            ):
                return self.action.handle_validation_result(
                    result, input_data, self._name
                )
        finally:
            _action_context.reset(token)

    def _act_once(
        self,
        result: GuardrailValidationResult,
        input_data: str | dict[str, Any],
        scope: GuardrailScope | None,
        stage: GuardrailExecutionStage | None,
        verdict: Mapping[str, Any],
    ) -> str | dict[str, Any] | None:
        """Run the action in its own node; record its span once it decides.

        The node runs again from its first line on resume, so a span opened
        before a pause would be recorded twice. The span starts at the check.
        """
        record = partial(
            record_guardrail_action_span,
            self._name,
            self.action,
            result,
            self._enforcement(scope, stage),
            verdict.get("checked_at"),
            context=checked_container_context() or current_span_context(),
        )
        try:
            modified = self.action.handle_validation_result(
                result, input_data, self._name
            )
        except GraphBubbleUp:
            raise
        except Exception as error:
            _record_decision(partial(record, error, end_time=time.time_ns()))
            raise
        _record_decision(partial(record, end_time=time.time_ns()))
        return modified

    def _extract_tool_output_data(
        self, result: ToolMessage | Command[Any]
    ) -> dict[str, Any]:
        """Extract tool output data from handler result for POST-stage evaluation."""
        content = _get_tool_message_content(result)
        if content is None:
            return {}
        if isinstance(content, dict):
            return content
        if isinstance(content, str):
            return _parse_str_content(content)
        return {"output": content}

    def _extract_tool_input_data(
        self, request: ToolCallRequest
    ) -> str | dict[str, Any]:
        """Extract tool input data from ToolCallRequest for guardrail evaluation."""
        tool_call = request.tool_call
        args = tool_call.get("args", {})
        if isinstance(args, dict):
            return args
        return str(args)

    async def _check_tool_input(
        self,
        tool_call: Mapping[str, Any],
        input_data: str | dict[str, Any],
        state: Mapping[str, Any] | None,
        *,
        beside_node: bool = False,
    ) -> str | dict[str, Any] | None:
        """Check a tool call's arguments; the arguments the action changed, if any."""
        tool_name = tool_call.get("name", "")
        attachments = self._attachments_for(
            scope=GuardrailScope.TOOL,
            stage=GuardrailExecutionStage.PRE,
            state=state,
            tool_args=input_data,
        )
        with (
            self._guardrail_errors(),
            guardrail_stage(
                GuardrailScope.TOOL,
                GuardrailExecutionStage.PRE,
                beside_node=beside_node,
                component=tool_name,
                call_id=tool_call.get("id"),
            ),
        ):
            result = await asyncio.to_thread(
                self._evaluated,
                input_data,
                attachments,
                GuardrailScope.TOOL,
                GuardrailExecutionStage.PRE,
            )
            return self._handle_validation_result(
                result,
                input_data,
                scope=GuardrailScope.TOOL,
                stage=GuardrailExecutionStage.PRE,
                component=tool_name,
            )

    async def _check_tool_output(
        self,
        tool_name: str,
        call_id: str | None,
        output_data: dict[str, Any],
        input_payload: str | None,
        state: Mapping[str, Any] | None,
        *,
        beside_node: bool = False,
        call_args: dict[str, Any] | None = None,
    ) -> str | dict[str, Any] | None:
        """Check a tool's result; the result the action changed, if any.

        ``call_args`` are the tool call's arguments, for rules that read them.
        """
        attachments = self._attachments_for(
            scope=GuardrailScope.TOOL,
            stage=GuardrailExecutionStage.POST,
            state=state,
            tool_result=output_data,
        )
        with (
            self._guardrail_errors(),
            guardrail_stage(
                GuardrailScope.TOOL,
                GuardrailExecutionStage.POST,
                beside_node=beside_node,
                component=tool_name,
                call_id=call_id,
            ),
        ):
            result = await asyncio.to_thread(
                self._evaluated,
                output_data,
                attachments,
                GuardrailScope.TOOL,
                GuardrailExecutionStage.POST,
                call_args,
            )
            return self._handle_validation_result(
                result,
                output_data,
                scope=GuardrailScope.TOOL,
                stage=GuardrailExecutionStage.POST,
                component=tool_name,
                input_payload=input_payload,
            )

    def _checks_tool(self, tool_name: str) -> bool:
        return (
            self._tool_names is not None
            and sanitize_tool_name(tool_name) in self._tool_names
        )

    def _checks_tool_stage(self, stage: GuardrailExecutionStage) -> bool:
        return self._tool_stage in (stage, GuardrailExecutionStage.PRE_AND_POST)

    async def _run_tool_guardrail(
        self, request: ToolCallRequest, handler: Any
    ) -> ToolMessage | Command[Any]:
        """Execute PRE guardrail check, run tool handler, then POST guardrail check.

        For an action that may pause the run, the arguments were already checked
        after the model, and a failed result is held out of the messages for a
        later node, so the tool's task never pauses and the tool runs once.
        """
        tool_call = request.tool_call
        tool_name = tool_call.get("name", "")
        if not self._checks_tool(tool_name):
            return await handler(request)
        token = _tool_checks.set({}) if _tool_checks.get() is None else None
        try:
            return await self._guard_tool_call(request, handler)
        finally:
            if token is not None:
                _tool_checks.reset(token)

    async def _guard_tool_call(
        self, request: ToolCallRequest, handler: Any
    ) -> ToolMessage | Command[Any]:
        tool_call = request.tool_call
        tool_name = tool_call.get("name", "")
        call_id = str(tool_call.get("id"))
        state = getattr(request, "state", None)

        if self._checks_tool_stage(GuardrailExecutionStage.PRE) and not self._pauses:
            modified_input = await self._check_tool_input(
                tool_call, self._extract_tool_input_data(request), state
            )
            if modified_input is not None:
                request = create_modified_tool_request(request, modified_input)

        tool_result = await handler(request)

        if not self._checks_tool_stage(GuardrailExecutionStage.POST):
            return tool_result
        held = _held_in(tool_result, call_id)
        checked = (
            ToolMessage(content=held["content"], tool_call_id=call_id)
            if held is not None
            else tool_result
        )
        output_data = self._extract_tool_output_data(checked)
        if not output_data:
            return tool_result
        call_args = _tool_input(request.tool_call)
        input_payload = json.dumps(call_args, default=str)
        args = call_args if isinstance(call_args, dict) else None
        if not self._pauses:
            modified_output = await self._check_tool_output(
                tool_name, call_id, output_data, input_payload, state, call_args=args
            )
            return _with_output_edit(tool_result, call_id, held, modified_output)
        with _saving_verdicts() as saved:
            await self._check_tool_output(
                tool_name, call_id, output_data, input_payload, state, call_args=args
            )
        return self._held_for_review(
            tool_result, call_id, held, saved, tool_name, input_payload, args
        )

    def _held_for_review(
        self,
        tool_result: ToolMessage | Command[Any],
        call_id: str,
        held: dict[str, Any] | None,
        saved: list[dict[str, Any]],
        tool_name: str,
        input_payload: str,
        call_args: dict[str, Any] | None,
    ) -> ToolMessage | Command[Any]:
        """``tool_result`` held with this guardrail's failed verdict, if any.

        A result passes as it is unless the check failed or a guardrail inside
        this one held it.
        """
        action_name = self._tool_output_action_name()
        checks = _tool_checks.get()
        if held is None and not saved:
            if checks is not None:
                checks.setdefault(call_id, {})[action_name] = 0
            return tool_result
        if held is None:
            held = {
                "content": _get_tool_message_content(tool_result),
                "version": 0,
                "seen": {**((checks or {}).get(call_id) or {})},
                "visited": [],
                "tool_name": tool_name,
                "input_payload": input_payload,
                "call_args": call_args,
            }
        held = {**held, "seen": {**held["seen"], action_name: held["version"]}}
        verdicts = (
            {f"{action_name}:{call_id}": {**saved[0], "tool_name": tool_name}}
            if saved
            else {}
        )
        holding = _hold(tool_result, call_id, held, verdicts)
        if holding is not None or not saved:
            return holding or tool_result
        # Reviewed in this task, a resume would run the tool and its check again,
        # and a check that passed then would skip the reviewer's Reject.
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION,
            title="Guardrail violation could not be reviewed",
            detail=(
                f"Guardrail '{self._name}' flagged the result of tool '{tool_name}', "
                "which can't be held for review: a Command that routes the run, "
                "whose update isn't a dict, or that has no message for the call."
            ),
            category=UiPathErrorCategory.USER,
        )

    def _create_tool_wrap_hook(self, guardrail_name: str) -> AgentMiddleware:
        """Create a wrap_tool_call hook that delegates to _run_tool_guardrail."""
        guardrails_in_use()
        middleware_instance = self
        self._tool_hook_prefix = guardrail_name

        async def _wrap_tool_call_func(
            request: ToolCallRequest,
            handler: Any,
        ) -> ToolMessage | Command[Any]:
            return await middleware_instance._run_tool_guardrail(request, handler)

        _wrap_tool_call_func.__name__ = f"{guardrail_name}_wrap_tool_call"
        return wrap_tool_call(_wrap_tool_call_func)

    _tool_hook_prefix: str = ""

    def _tool_output_action_name(self) -> str:
        return f"{self._tool_hook_prefix}_tool_output_action"

    def _build_tool_hooks(
        self, guardrail_name: str
    ) -> tuple[list[AgentMiddleware], list[AgentMiddleware]]:
        """The Tool scope hooks: those to list first, and the rest.

        An action that may pause the run gets nodes of its own, listed first:

        - A result is checked in the tool's task. Before the next model call, or
          when the run ends, it is checked again if an earlier guardrail's
          reviewer edited it, then acted on; so before this guardrail's LLM input
          check reads it.
        - The arguments are checked, then acted on, after the model, before the
          tool runs; after_model hooks run in reverse list order, so after this
          guardrail's LLM output review.
        """
        wrap = self._create_tool_wrap_hook(guardrail_name)
        if not self._pauses:
            return [], [wrap]
        first: list[AgentMiddleware] = []
        tool, pre, post = (
            GuardrailScope.TOOL,
            GuardrailExecutionStage.PRE,
            GuardrailExecutionStage.POST,
        )
        if self._checks_tool_stage(post):
            action_name = self._tool_output_action_name()
            check_name = f"{guardrail_name}_tool_output_check"
            act = partial(self._act_on_tool_output, action_name)
            recheck = partial(self._recheck_tool_outputs, action_name)
            for node in (check_name, action_name):
                register_guardrail_node(f"{node}.before_model", tool, post)
                register_guardrail_node(f"{node}.after_agent", tool, post)
            register_guardrail_node(f"{action_name}.before_agent", tool, post)
            first.append(_ToolOutputNode(check_name, recheck, act))
            first.append(
                _ToolOutputActionNode(
                    action_name, act, recheck, self._drop_unfinished_reviews
                )
            )
        if self._checks_tool_stage(pre):
            action_name = f"{guardrail_name}_tool_input_action"
            check_name = f"{guardrail_name}_tool_input_check"
            register_guardrail_node(f"{action_name}.after_model", tool, pre)
            register_guardrail_node(f"{check_name}.after_model", tool, pre)
            # after_model hooks run in reverse list order: the check, then the action.
            first.append(
                _AfterModelNode(
                    action_name, partial(self._act_on_tool_input, action_name)
                )
            )
            first.append(
                _AfterModelNode(
                    check_name, partial(self._check_tool_calls, action_name)
                )
            )
        return first, [wrap]

    def _tool_calls_to_check(
        self, state: Mapping[str, Any]
    ) -> tuple[AIMessage | None, list[tuple[str, Mapping[str, Any]]]]:
        """The model's last answer, and its calls this guardrail checks, by key."""
        answer = next(
            (
                m
                for m in reversed(state.get("messages", []))
                if isinstance(m, AIMessage)
            ),
            None,
        )
        if answer is None:
            return None, []
        return answer, [
            (_call_key(call, position), call)
            for position, call in enumerate(answer.tool_calls)
            if self._checks_tool(call.get("name", ""))
        ]

    async def _check_tool_calls(
        self, action_name: str, state: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Check the arguments of the model's tool calls; save the failed verdicts."""
        answer, calls = self._tool_calls_to_check(state)

        async def check(call: Mapping[str, Any]) -> list[dict[str, Any]]:
            with _saving_verdicts() as saved:
                await self._check_tool_input(
                    call, _tool_input(call), state, beside_node=True
                )
            return saved

        verdicts = await asyncio.gather(*(check(call) for _, call in calls))
        failed = {
            key: saved[0]
            for (key, _), saved in zip(calls, verdicts, strict=True)
            if saved
        }
        if answer is None or not failed:
            return _pending(action_name, None)
        return _pending(action_name, {"message_id": answer.id, "calls": failed})

    async def _act_on_tool_input(
        self, action_name: str, state: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        """Act on the failed tool calls, one after another; rewrite their arguments."""
        pending = _verdict_for_node(state, action_name)
        if not pending:
            return None
        done = _pending(action_name, None)
        answer, calls = self._tool_calls_to_check(state)
        if answer is None or answer.id != pending["message_id"]:
            return done
        reviewed_args: dict[str, dict[str, Any]] = {}
        for key, call in calls:
            verdict = pending["calls"].get(key)
            if verdict is None:
                continue
            with _acting_on(verdict):
                modified = await self._check_tool_input(
                    call, _tool_input(call), state, beside_node=True
                )
            if isinstance(modified, dict) and modified != call.get("args"):
                reviewed_args[key] = modified
            elif modified is not None and not isinstance(modified, dict):
                raise AgentRuntimeError(
                    code=AgentRuntimeErrorCode.TERMINATION_ESCALATION_ERROR,
                    title="Reviewed tool arguments are not an object",
                    detail=(
                        f"Guardrail '{self._name}': the reviewer's arguments for tool "
                        f"'{call.get('name', '')}' are not a JSON object."
                    ),
                    category=UiPathErrorCategory.USER,
                )
        if not reviewed_args:
            return done
        return {"messages": [_with_tool_args(answer, reviewed_args)], **done}

    async def _act_on_tool_output(
        self, action_name: str, state: Mapping[str, Any]
    ) -> dict[str, Any] | Command[Any] | None:
        """Act on this guardrail's failed held results, one after another.

        An edit becomes the held content, so the guardrails after this one check
        it again. A result is released into its message once no review is left.
        """
        actions = dict(state.get(_OUTPUT_ACTIONS_KEY) or {})
        prefix = f"{action_name}:"
        mine = [
            key.removeprefix(prefix)
            for key, verdict in actions.items()
            if key.startswith(prefix) and verdict
        ]
        if not mine:
            return None
        update: dict[str, Any] = {}
        for call_id in self._in_message_order(state, mine):
            key = f"{prefix}{call_id}"
            verdict = actions[key]
            held = actions.get(_held_key(call_id))
            actions[key] = update[key] = None
            if not held:
                continue
            with _acting_on(verdict):
                modified = await self._check_tool_output(
                    held.get("tool_name", ""),
                    call_id,
                    self._extract_tool_output_data(
                        ToolMessage(content=held["content"], tool_call_id=call_id)
                    ),
                    held.get("input_payload"),
                    state,
                    beside_node=True,
                    call_args=held.get("call_args"),
                )
            if modified is not None:
                version = held["version"] + 1
                held = {
                    **held,
                    "content": _content_after(held["content"], modified, call_id),
                    "version": version,
                    "seen": {**held["seen"], action_name: version},
                }
            actions[_held_key(call_id)] = update[_held_key(call_id)] = held
        return _released(state, actions, update)

    async def _recheck_tool_outputs(
        self, action_name: str, state: Mapping[str, Any]
    ) -> dict[str, Any] | Command[Any] | None:
        """Check again a held result an earlier guardrail's reviewer edited.

        Its own node, before this guardrail's action: the action then acts on a
        verdict about the result as it is now. A guardrail whose turn came before
        the edit doesn't check it again.
        """
        actions = dict(state.get(_OUTPUT_ACTIONS_KEY) or {})
        held_ids = [
            key.removeprefix(_HELD_PREFIX)
            for key, held in actions.items()
            if key.startswith(_HELD_PREFIX) and held
        ]
        if not held_ids:
            return None
        update: dict[str, Any] = {}
        for call_id in self._in_message_order(state, held_ids):
            held = actions[_held_key(call_id)]
            seen = held["seen"].get(action_name)
            if seen is not None and seen < held["version"]:
                with _saving_verdicts() as saved:
                    await self._check_tool_output(
                        held.get("tool_name", ""),
                        call_id,
                        self._extract_tool_output_data(
                            ToolMessage(content=held["content"], tool_call_id=call_id)
                        ),
                        held.get("input_payload"),
                        state,
                        beside_node=True,
                        call_args=held.get("call_args"),
                    )
                key = f"{action_name}:{call_id}"
                actions[key] = update[key] = (
                    {**saved[0], "tool_name": held.get("tool_name", "")}
                    if saved
                    else None
                )
                held = {**held, "seen": {**held["seen"], action_name: held["version"]}}
            held = {**held, "visited": [*held["visited"], action_name]}
            actions[_held_key(call_id)] = update[_held_key(call_id)] = held
        return _released(state, actions, update)

    def _in_message_order(
        self, state: Mapping[str, Any], call_ids: Sequence[str]
    ) -> list[str]:
        """``call_ids`` in the order of their results in the messages."""
        order = {
            m.tool_call_id: i
            for i, m in enumerate(state.get("messages", []))
            if isinstance(m, ToolMessage)
        }
        return sorted(call_ids, key=lambda call_id: order.get(call_id, len(order)))

    def _drop_unfinished_reviews(
        self, state: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        """At the start of a run, remove the results an earlier run left held.

        Their review never finished (a Reject, or a run that wasn't resumed), so
        their placeholder becomes a note, and nothing they held is ever released.
        """
        actions = state.get(_OUTPUT_ACTIONS_KEY) or {}
        held_ids = [
            key.removeprefix(_HELD_PREFIX)
            for key, held in actions.items()
            if key.startswith(_HELD_PREFIX) and held
        ]
        if not held_ids:
            return None
        messages = state.get("messages", [])
        update: dict[str, Any] = {
            key: None
            for key in actions
            if any(key.endswith(f":{call_id}") for call_id in held_ids)
        }
        removed = []
        for call_id in held_ids:
            message = _tool_message(messages, call_id)
            if message is not None:
                removed.append(
                    message.model_copy(
                        update={"content": _REVIEW_UNFINISHED, "artifact": None}
                    )
                )
        logger.warning(
            "Guardrail '%s': %d tool result(s) left waiting for review by an earlier "
            "run were removed.",
            self._name,
            len(removed),
        )
        result: dict[str, Any] = {_OUTPUT_ACTIONS_KEY: update}
        if removed:
            result["messages"] = removed
        return result

    def _build_message_hooks(
        self,
        scope: GuardrailScope,
        stage: GuardrailExecutionStage,
        guardrail_name: str,
    ) -> list[AgentMiddleware]:
        """Build stage-gated message hooks for an AGENT or LLM scope.

        AGENT: ``PRE`` registers only ``before_agent``, ``POST`` only
        ``after_agent``, and ``PRE_AND_POST`` both. LLM: one model hook that
        checks the input, the output or both. Shared by the message-based
        middlewares (PII / harmful content / intellectual property).
        """
        include_pre = stage in (
            GuardrailExecutionStage.PRE,
            GuardrailExecutionStage.PRE_AND_POST,
        )
        include_post = stage in (
            GuardrailExecutionStage.POST,
            GuardrailExecutionStage.PRE_AND_POST,
        )
        hooks: list[AgentMiddleware] = []

        if scope == GuardrailScope.AGENT:
            if include_pre:
                hooks.extend(self._agent_input_hooks(guardrail_name))
            if include_post:
                hooks.extend(self._agent_output_hooks(guardrail_name))

        elif scope == GuardrailScope.LLM:
            hooks.append(
                self._create_model_wrap_hook(guardrail_name, include_pre, include_post)
            )
            if self._pauses:
                hooks.extend(
                    self._model_review_hooks(guardrail_name, include_pre, include_post)
                )

        return hooks

    def _agent_input_hooks(self, guardrail_name: str) -> list[AgentMiddleware]:
        """The Agent input check, and its action's node if the action may pause."""
        mw = self
        pauses = self._pauses
        action_name = f"{guardrail_name}_before_agent_action"

        async def _before_agent_func(
            state: AgentState[Any], runtime: Runtime
        ) -> dict[str, Any] | None:
            if not pauses:
                return mw._run_agent_input_check(state)
            with _saving_verdicts() as saved:
                mw._run_agent_input_check(state)
            return _pending(action_name, saved[0] if saved else None)

        _before_agent_func.__name__ = f"{guardrail_name}_before_agent"
        register_guardrail_node(
            f"{_before_agent_func.__name__}.before_agent",
            GuardrailScope.AGENT,
            GuardrailExecutionStage.PRE,
        )
        check = before_agent(_before_agent_func)
        if not pauses:
            return [check]

        def act(state: Mapping[str, Any]) -> dict[str, Any] | None:
            verdict = _verdict_for_node(state, action_name)
            if not verdict:
                return None
            with _acting_on(verdict):
                update = mw._run_agent_input_check(state) or {}
            return {**update, **_pending(action_name, None)}

        register_guardrail_node(
            f"{action_name}.before_agent",
            GuardrailScope.AGENT,
            GuardrailExecutionStage.PRE,
        )
        return [check, _BeforeAgentNode(action_name, act)]

    def _run_agent_input_check(self, state: Mapping[str, Any]) -> dict[str, Any] | None:
        """Check the agent's input; return the messages the action edited."""
        messages = list(state.get("messages", []))
        checked = [message.model_copy() for message in messages]
        self._check_messages(
            checked,
            scope=GuardrailScope.AGENT,
            stage=GuardrailExecutionStage.PRE,
            attachments=self._attachments_for(
                scope=GuardrailScope.AGENT,
                stage=GuardrailExecutionStage.PRE,
                state=state,
            ),
        )
        edited = [
            copy
            for copy, message in zip(checked, messages, strict=True)
            if copy.content != message.content
        ]
        return {"messages": edited} if edited else None

    def _agent_output_hooks(self, guardrail_name: str) -> list[AgentMiddleware]:
        """The Agent output check, and its action's node if the action may pause."""
        mw = self
        pauses = self._pauses
        action_name = f"{guardrail_name}_after_agent_action"

        async def _after_agent_func(
            state: AgentState[Any], runtime: Runtime
        ) -> dict[str, Any] | None:
            if not pauses:
                return mw._check_agent_output(state)
            with _saving_verdicts() as saved:
                mw._check_agent_output(state)
            return _pending(action_name, saved[0] if saved else None)

        _after_agent_func.__name__ = f"{guardrail_name}_after_agent"
        register_guardrail_node(
            f"{_after_agent_func.__name__}.after_agent",
            GuardrailScope.AGENT,
            GuardrailExecutionStage.POST,
        )
        check = after_agent(_after_agent_func)
        if not pauses:
            return [check]

        def act(state: Mapping[str, Any]) -> dict[str, Any] | None:
            verdict = _verdict_for_node(state, action_name)
            if not verdict:
                return None
            with _acting_on(verdict):
                update = mw._check_agent_output(state) or {}
            return {**update, **_pending(action_name, None)}

        register_guardrail_node(
            f"{action_name}.after_agent",
            GuardrailScope.AGENT,
            GuardrailExecutionStage.POST,
        )
        # after_agent hooks run in reverse list order: the check, then the action.
        return [_AfterAgentNode(action_name, act), check]

    def _model_review_hooks(
        self, guardrail_name: str, include_pre: bool, include_post: bool
    ) -> list[AgentMiddleware]:
        """The nodes an LLM check gets when its action may pause the run.

        The input check runs in the model hook's ``before_model`` node, and its
        action in the next one. The output is checked in an ``after_model`` node
        of its own, which runs before the model hook's, where the action runs.
        """
        hook_name = (
            f"{guardrail_name}_{_HOOK_STAGES[(include_pre, include_post)]}"
            "_wrap_model_call"
        )
        hooks: list[AgentMiddleware] = []
        if include_pre:
            action_name = f"{hook_name}_input_action"

            def act_on_input(state: Mapping[str, Any]) -> dict[str, Any] | None:
                verdict = _verdict_for_node(state, action_name)
                if not verdict:
                    return None
                with _acting_on(verdict):
                    update = self._run_input_check(state) or {}
                return {**update, **_pending(action_name, None)}

            register_guardrail_node(
                f"{action_name}.before_model",
                GuardrailScope.LLM,
                GuardrailExecutionStage.PRE,
            )
            hooks.append(_BeforeModelNode(action_name, act_on_input))
        if include_post:
            check_name = f"{hook_name}_output_check"

            def check_output(state: Mapping[str, Any]) -> dict[str, Any]:
                return self._save_output_verdict(state, hook_name)

            register_guardrail_node(
                f"{check_name}.after_model",
                GuardrailScope.LLM,
                GuardrailExecutionStage.POST,
            )
            hooks.append(_AfterModelNode(check_name, check_output))
        return hooks

    def _save_input_verdict(
        self, action_name: str, state: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Check the model's input; leave a failed verdict for the action's node."""
        with _saving_verdicts() as saved:
            self._run_input_check(state)
        return _pending(action_name, saved[0] if saved else None)

    def _save_output_verdict(
        self, state: Mapping[str, Any], hook_name: str
    ) -> dict[str, Any]:
        """Check the model's answer; leave a failed verdict for the action's node."""
        messages = state.get("messages", [])
        answer = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        if answer is None:
            return _pending(hook_name, None)
        if answer.id is not None:
            _pending_answers.discard(_pending_key(answer.id))
        violation = self._failed_output_check(
            answer,
            self._attachments_for(
                scope=GuardrailScope.LLM,
                stage=GuardrailExecutionStage.POST,
                state=state,
            ),
            beside_node=True,
        )
        if violation is not None:
            violation.update(
                message_id=answer.id,
                input_text=self._last_input_text(messages),
                checked_at=time.time_ns(),
            )
        return _pending(hook_name, violation)

    def _create_model_wrap_hook(
        self, guardrail_name: str, include_pre: bool, include_post: bool
    ) -> AgentMiddleware:
        """Create the hook that checks the model's input and output in the model node.

        Only the built-in Log acts there. Any other action may pause the run or
        raise, and inside the model call a retry or fallback middleware could
        catch that: its input check runs in the hook's ``before_model`` node and
        its output action in the ``after_model`` node. An output check that
        cannot run is raised in the ``after_model`` node too, whatever the action.
        """
        guardrails_in_use()
        mw = self
        # The stage keeps same-named PRE and POST guardrails distinct.
        stage = _HOOK_STAGES[(include_pre, include_post)]
        hook_name = f"{guardrail_name}_{stage}_wrap_model_call"
        # Exactly LogAction: a subclass may pause the run.
        outside_model = type(self.action) is not LogAction
        check_before_model = include_pre and outside_model
        act_after_model = include_post and outside_model
        # An action that may pause has its output checked in a node of its own.
        check_in_call = include_post and not self._pauses

        async def _wrap_model_call_func(request: ModelRequest, handler: Any) -> Any:
            if include_pre and not check_before_model:
                mw._check_model_input(request)
            response = await handler(request)
            if not include_post:
                return response
            if not check_in_call:
                # Checked after the model: outer checks wait for its action.
                _mark_pending(response)
                return response
            return mw._check_model_output(
                request, response, hook_name, act_after_model=act_after_model
            )

        before: StateHook | None = None
        after: StateHook | None = None
        if check_before_model:
            register_guardrail_node(
                f"{hook_name}.before_model",
                GuardrailScope.LLM,
                GuardrailExecutionStage.PRE,
            )
            before = (
                partial(mw._save_input_verdict, f"{hook_name}_input_action")
                if self._pauses
                else mw._run_input_check
            )
        if include_post:
            register_guardrail_node(
                f"{hook_name}.after_model",
                GuardrailScope.LLM,
                GuardrailExecutionStage.POST,
            )

            def after(state: Mapping[str, Any]) -> dict[str, Any] | None:
                return mw._run_output_action(state, hook_name)

        hook_class = {
            (False, False): _ModelGuardrailHook,
            (True, False): _WithInputCheck,
            (False, True): _WithOutputAction,
            (True, True): _WithInputCheckAndOutputAction,
        }[(before is not None, after is not None)]
        return hook_class(hook_name, _wrap_model_call_func, before, after)

    def _check_model_input(self, request: ModelRequest) -> None:
        """Check the messages the model gets (Log only: no edits, no raise)."""
        self._check_messages(
            cast(list[BaseMessage], request.messages),
            scope=GuardrailScope.LLM,
            stage=GuardrailExecutionStage.PRE,
            attachments=self._attachments_for(
                scope=GuardrailScope.LLM,
                stage=GuardrailExecutionStage.PRE,
                state=request.state,
            ),
        )

    def _run_input_check(self, state: Mapping[str, Any]) -> dict[str, Any] | None:
        """Check the saved messages before the model; return the edited ones.

        A tool result held for review is checked as the model will read it once
        released, with what else the tool returned: a guardrail listed before
        the one reviewing it runs first. Its own messages are never written here.
        """
        viewed = _as_released(state)
        checked = [view.message.model_copy() for view in viewed]
        self._check_messages(
            checked,
            scope=GuardrailScope.LLM,
            stage=GuardrailExecutionStage.PRE,
            attachments=self._attachments_for(
                scope=GuardrailScope.LLM,
                stage=GuardrailExecutionStage.PRE,
                state=state,
            ),
            beside_node=True,
        )
        edited = [
            copy
            for copy, view in zip(checked, viewed, strict=True)
            if not view.held and copy.content != view.message.content
        ]
        return {"messages": edited} if edited else None

    def _check_model_output(
        self,
        request: ModelRequest,
        response: Any,
        hook_name: str,
        *,
        act_after_model: bool,
    ) -> Any:
        """Check the answer; leave a failed check's action, or the check itself if an
        inner action is pending, for the hook's node."""
        answer = _last_ai_message(response)
        state: Mapping[str, Any] = request.state or {}
        # A new turn's check replaces an earlier one's action (an answer from the
        # model cache can repeat its message id).
        stale = hook_name in (state.get(_OUTPUT_ACTIONS_KEY) or {})
        if answer is None:
            return _with_output_action(response, hook_name, None) if stale else response
        # The question from the state if an earlier middleware trimmed the request.
        input_text = self._last_input_text(request.messages) or self._last_input_text(
            state.get("messages", [])
        )
        attachments = self._attachments_for(
            scope=GuardrailScope.LLM,
            stage=GuardrailExecutionStage.POST,
            # The full history: an earlier middleware may have trimmed the request.
            state={**state, "messages": [*state.get("messages", []), answer]},
        )
        after_inner_action = (
            answer.id is not None and _pending_key(answer.id) in _pending_answers
        )
        violation: dict[str, Any] | None = None
        try:
            if after_inner_action:
                violation = {}  # checked in this hook's node, after the inner action
            elif act_after_model:
                violation = self._failed_output_check(answer, attachments)
            else:
                self._check_messages(
                    [answer],
                    scope=GuardrailScope.LLM,
                    stage=GuardrailExecutionStage.POST,
                    input_text=input_text,
                    attachments=attachments,
                )
        except AgentRuntimeError as error:
            # Raised in the hook's node, as a Block is, so a retry or fallback
            # middleware around the model call can't catch it.
            violation = {"error": _saved_error(error)}
        if violation is None:
            return _with_output_action(response, hook_name, None) if stale else response
        if answer.id is None:
            answer.id = str(uuid4())  # so the action's node finds it
        _pending_answers.add(_pending_key(answer.id))
        violation.update(message_id=answer.id, input_text=input_text)
        return _with_output_action(response, hook_name, violation)

    def _failed_output_check(
        self,
        answer: AIMessage,
        attachments: list[GuardrailAttachment] | None,
        *,
        beside_node: bool = False,
    ) -> dict[str, Any] | None:
        """Check the model's answer; if it fails, what its action's node needs."""
        text = extract_text_from_messages([answer])
        if not text and not attachments:
            return None
        payload = text or NO_TEXT_PLACEHOLDER
        scope, stage = GuardrailScope.LLM, GuardrailExecutionStage.POST
        with self._guardrail_errors():
            with guardrail_stage(scope, stage, beside_node=beside_node):
                result = self._evaluated(payload, attachments, scope, stage)
                failed = _with_container(
                    {
                        "result": result.model_dump(mode="json"),
                        "payload": payload,
                        "has_text": bool(text),
                    }
                )
            _require_verdict(result)
            if result.result == GuardrailValidationResultType.VALIDATION_FAILED:
                return failed
        return None

    def _run_output_action(
        self, state: Mapping[str, Any], hook_name: str
    ) -> dict[str, Any] | None:
        """Run the output action left for this node and return the state update.

        Dropped if a later model turn replaced its answer.
        """
        violation = (state.get(_OUTPUT_ACTIONS_KEY) or {}).get(hook_name)
        if not violation:
            return None
        done: dict[str, Any] = {_OUTPUT_ACTIONS_KEY: {hook_name: None}}
        _pending_answers.discard(_pending_key(violation["message_id"]))
        answer = next(
            (
                message
                for message in reversed(state.get("messages", []))
                if isinstance(message, AIMessage)
            ),
            None,
        )
        if answer is None or answer.id != violation["message_id"]:
            return done
        if "error" in violation:
            raise _restored_error(violation["error"])
        if not self._pauses:
            violation = self._violation_now(violation, answer, state)
            if violation is None:
                return done
        scope, stage = GuardrailScope.LLM, GuardrailExecutionStage.POST
        payload = violation["payload"]
        input_text = violation.get("input_text")
        reviewed = answer.model_copy()
        review = _acting_on(violation) if self._pauses else nullcontext()
        once = _one_span_per_decision() if self._pauses else nullcontext()
        with self._guardrail_errors(), once, review:
            with guardrail_stage(scope, stage, beside_node=True):
                modified_text = self._handle_validation_result(
                    GuardrailValidationResult.model_validate(violation["result"]),
                    payload,
                    scope=scope,
                    stage=stage,
                    component=component_label(scope),
                    input_payload=json.dumps(input_text) if input_text else None,
                )
            if violation.get("has_text"):
                _apply_text_modification([reviewed], payload, modified_text)
        if reviewed.content == answer.content:
            return done
        return {"messages": [reviewed], **done}

    def _violation_now(
        self,
        violation: dict[str, Any],
        answer: AIMessage,
        state: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        """The violation for the answer as it is now; re-checks it if it changed."""
        checked = "result" in violation and not (
            violation.get("has_text")
            and extract_text_from_messages([answer]) != violation["payload"]
        )
        if checked:
            return violation
        rechecked = self._failed_output_check(
            answer,
            self._attachments_for(
                scope=GuardrailScope.LLM,
                stage=GuardrailExecutionStage.POST,
                state=state,
            ),
            beside_node=True,
        )
        return None if rechecked is None else {**violation, **rechecked}

    def _check_agent_output(self, state: Mapping[str, Any]) -> dict[str, Any] | None:
        """Check the agent's output at Agent POST; return any state update."""
        # POST validates the agent's OUTPUT — the final AI message —
        # not the whole conversation, so the flagged content maps back
        # to a single message (an escalation's ReviewedOutputs edit can
        # be applied) and the original input is carried separately as
        # input_text. Mirrors the LLM-scope output check.
        messages = state.get("messages", [])
        answer = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        if answer is None:
            return None
        reviewed = answer.model_copy()
        self._check_messages(
            [reviewed],
            scope=GuardrailScope.AGENT,
            stage=GuardrailExecutionStage.POST,
            input_text=self._last_input_text(messages),
            attachments=self._attachments_for(
                scope=GuardrailScope.AGENT,
                stage=GuardrailExecutionStage.POST,
                state=state,
            ),
        )
        if reviewed.content == answer.content:
            return None
        return {"messages": [reviewed]}

    def _last_input_text(self, messages: Sequence[BaseMessage]) -> str | None:
        """Return the last HumanMessage text — the input for a POST check.

        Used by output (POST) checks to supply the original input alongside the
        flagged output when escalating an output violation.
        """
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                return extract_text_from_messages([msg]) or None
        return None

    @contextmanager
    def _guardrail_errors(self) -> Generator[None]:
        """Turn an action's block into the run's guardrail violation."""
        try:
            yield
        except GuardrailBlockException as exc:
            raise convert_block_exception(exc) from exc

    def _check_messages(
        self,
        messages: list[BaseMessage],
        scope: GuardrailScope | None = None,
        stage: GuardrailExecutionStage | None = None,
        input_text: str | None = None,
        attachments: list[GuardrailAttachment] | None = None,
        *,
        beside_node: bool = False,
    ) -> None:
        """Evaluate guardrail against message text; apply action on violation.

        ``input_text`` is the original input for a POST (output) check — the
        message that produced the flagged output — so an escalation can show it
        as ``Inputs`` alongside the flagged ``Outputs``. ``attachments`` are the
        file references sent with the text; with files but no text, the
        placeholder ``NO_TEXT_PLACEHOLDER`` is evaluated instead.
        """
        text = extract_text_from_messages(messages)
        if not text and not attachments:
            return
        payload = text or NO_TEXT_PLACEHOLDER

        with self._guardrail_errors():
            with guardrail_stage(scope, stage, beside_node=beside_node):
                result = self._evaluated(payload, attachments, scope, stage)
                modified_text = self._handle_validation_result(
                    result,
                    payload,
                    scope=scope,
                    stage=stage,
                    component=component_label(scope),
                    input_payload=json.dumps(input_text) if input_text else None,
                )
            if text:
                _apply_text_modification(messages, text, modified_text)
