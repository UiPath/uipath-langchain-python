"""Advanced agent builder."""

import dataclasses
import operator
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from typing import Annotated, Any, Literal, NotRequired, cast
from uuid import uuid4

from deepagents import (
    AsyncSubAgent,
    AsyncSubAgentMiddleware,
    CompiledSubAgent,
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    SubAgent,
    SubAgentMiddleware,
    register_harness_profile,
)
from deepagents import create_deep_agent as _create_deep_agent
from deepagents.backends import BackendProtocol, FilesystemBackend
from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
    ToolErrorMiddleware,
)
from langchain.agents.middleware.types import ExtendedModelResponse, PrivateStateAttr
from langchain.agents.structured_output import (
    ResponseFormat,
    StructuredOutputValidationError,
    ToolStrategy,
)
from langchain_core.exceptions import ModelRefusalError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple
from langgraph.config import get_config
from langgraph.constants import CONFIG_KEY_CHECKPOINTER
from langgraph.graph import END, START
from langgraph.graph.state import CompiledStateGraph, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field, create_model
from typing_extensions import TypeIs
from uipath.agent.react import RAISE_ERROR_TOOL
from uipath.core.chat import UiPathConversationMessageData
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain._utils import get_unique_model_field_name
from uipath_langchain.agent.attachments.job_attachments import (
    get_job_attachment_paths,
    get_job_attachments,
)
from uipath_langchain.agent.attachments.output_files import (
    DEFAULT_MAX_OUTPUT_FILE_RETRIES,
    check_output_files,
    get_output_file_fields,
)
from uipath_langchain.agent.contracts.tool_call_streaming import (
    without_tool_call_streaming,
)
from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    AgentStartupError,
    AgentStartupErrorCode,
    llm_raised_error,
    max_iterations_error,
)
from uipath_langchain.agent.exceptions.llm import raise_for_llm_call_error
from uipath_langchain.agent.messages.message_utils import replace_tool_calls
from uipath_langchain.agent.react.conversational_forced_answer import (
    with_answer_request,
    with_subagent_answer_request,
)
from uipath_langchain.agent.react.conversational_output_node import (
    create_conversational_output_extractor,
)
from uipath_langchain.agent.react.llm_node import filter_control_flow_tool_calls
from uipath_langchain.agent.react.memory_node import recall_memory_injection
from uipath_langchain.agent.react.types import MemoryConfig
from uipath_langchain.agent.react.utils import (
    has_custom_conversational_output_fields,
)
from uipath_langchain.agent.tools.internal_tools.create_file_tool import (
    CreateFileTool,
    create_file_tool_name,
)
from uipath_langchain.chat.handlers import get_payload_handler
from uipath_langchain.runtime.messages import UiPathChatMessagesMapper

from .built_in_tools import (
    BuiltInToolFilterMiddleware,
    ResolvedBuiltInTools,
)
from .code_interpreter import EVAL_TOOL_NAME
from .fork_task_middleware import ForkTaskMiddleware
from .guardrails._escalate import AGENT_INPUT_STATE_KEY, AgentInputStateMiddleware
from .job_attachments_middleware import (
    JOB_ATTACHMENTS_STATE_KEY,
    JobAttachmentsMiddleware,
    dump_attachments,
)
from .static_args import binds_agent_input, check_static_args_order
from .subagent_files_middleware import SubagentFilesSentMiddleware
from .tool_choice import ToolChoiceMiddleware
from .types import (
    AdvancedAgentGraphState,
    ConversationalAdvancedAgentGraphState,
    _ConversationalAdvancedAgentGraphInput,
)
from .unknown_tool_middleware import UnknownToolMiddleware
from .utils import (
    MEMORY_INDEX_VIRTUAL_PATH,
    create_state_with_input,
    resolve_input_attachments,
    resolve_message_attachments,
)


def _add_to_system_message(
    request: ModelRequest[Any], text: str, *, prepend: bool
) -> ModelRequest[Any]:
    """Return ``request`` with ``text`` added before or after its system message."""
    if request.system_message is None:
        return request.override(system_message=SystemMessage(content=text))
    existing = request.system_message.content_blocks
    if prepend:
        content = [{"type": "text", "text": f"{text}\n\n"}, *existing]
    else:
        content = [*existing, {"type": "text", "text": text}]
    return request.override(
        system_message=request.system_message.model_copy(update={"content": content})
    )


class _StateSystemPromptMiddleware(AgentMiddleware[AgentState[Any], Any]):
    """Add text kept in a graph state key to the system message of every call."""

    _schema_name: str
    _annotation: Any

    def __init__(self, state_key: str) -> None:
        self.state_key = state_key
        self.state_schema = type(
            self._schema_name,
            (AgentState,),
            {"__annotations__": {state_key: self._annotation}},
        )

    def _prepare_request(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        raise NotImplementedError

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        return handler(self._prepare_request(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        return await handler(self._prepare_request(request))


class _RuntimeSystemPromptMiddleware(_StateSystemPromptMiddleware):
    """Attach a once-resolved invocation prompt to every model request."""

    _schema_name = "RuntimeSystemPromptState"
    _annotation = NotRequired[str | None]

    def _prepare_request(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        runtime_prompt = cast("str | None", request.state.get(self.state_key))
        if runtime_prompt is None:
            return request
        return _add_to_system_message(request, runtime_prompt, prepend=True)


class _RecalledMemoryMiddleware(_StateSystemPromptMiddleware):
    """Append the examples recalled from the memory space to every model request.

    The standard agent appends the same ``systemPromptInjection`` to its system
    prompt. Only the main agent gets it, as only the main agent fills the output.
    """

    _schema_name = "RecalledMemoryState"
    _annotation = NotRequired[str]

    def _prepare_request(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        injection = cast("str | None", request.state.get(self.state_key))
        if not injection:
            return request
        return _add_to_system_message(request, injection, prepend=False)


_SUBAGENT_ITERATIONS_KEY = "uipath__subagent_iterations"
_ITERATION_BUDGET_MIDDLEWARE_NAME = "UiPathIterationBudgetMiddleware"
_SUBAGENT_CALLS_KEY = "uipath__subagent_model_calls"
_TASK_TOOL_NAME = "task"
_NOT_STARTED_REPORT = (
    "This subagent was not started: the maximum number of iterations was reached."
)
_NO_REPORT = (
    "This subagent stopped without a report: the maximum number of iterations was "
    "reached."
)
_EMPTY_ANSWER_TITLE = "The model returned an empty response."
_SUBAGENT_STARTING_TOOLS = frozenset({_TASK_TOOL_NAME, EVAL_TOOL_NAME})


@dataclass
class _TaskCall:
    """Model calls of one subagent, or of all the subagents one ``eval`` started."""

    step: "_Step"
    calls: int = 0
    dispatched: list["_TaskCall"] = field(default_factory=list)
    refusal: AgentRuntimeError | None = None

    @property
    def total(self) -> int:
        return self.calls + sum(call.calls for call in self.dispatched)


@dataclass
class _Step:
    spent: int
    tasks: dict[str, _TaskCall] = field(default_factory=dict)
    open: int = 0

    @property
    def total(self) -> int:
        return self.spent + sum(task.total for task in self.tasks.values())


@dataclass(frozen=True)
class _TaskScope:
    step_key: tuple[Any, str | None]
    task_key: str
    saver: BaseCheckpointSaver[Any] | None = None
    checkpoint_config: RunnableConfig | None = None


def _task_scope() -> _TaskScope:
    """Locate the running task call and the main agent checkpoint it belongs to."""
    configurable = get_config().get("configurable", {})
    thread_id = configurable.get("thread_id")
    namespace = configurable.get("checkpoint_ns")
    if not namespace:
        return _TaskScope((thread_id, None), uuid4().hex)
    parent_ns, _, segment = namespace.rpartition("|")
    task_key = segment.partition(":")[2] or segment
    checkpoint_id = (configurable.get("checkpoint_map") or {}).get(parent_ns)
    saver = configurable.get(CONFIG_KEY_CHECKPOINTER)
    if saver is None or checkpoint_id is None:
        return _TaskScope((thread_id, parent_ns), task_key)
    return _TaskScope(
        (thread_id, parent_ns),
        task_key,
        saver,
        {
            "configurable": {
                "thread_id": str(thread_id),
                "checkpoint_ns": parent_ns,
                "checkpoint_id": checkpoint_id,
            }
        },
    )


def _finished_siblings(
    checkpoint: CheckpointTuple | None, task_key: str
) -> dict[str, int]:
    """Subagent spend that sibling task calls of this step already wrote."""
    if checkpoint is None or not checkpoint.pending_writes:
        return {}
    return {
        task_id: value
        for task_id, channel, value in checkpoint.pending_writes
        if channel == _SUBAGENT_ITERATIONS_KEY and task_id != task_key
    }


class _IterationBudget:
    """Subagent model calls of the task and eval calls in a step, shared by siblings.

    Siblings that already finished are read from the pending writes of the
    main agent's checkpoint when a task call opens.
    """

    def __init__(self, max_iterations: int) -> None:
        self.max_iterations = max_iterations
        self._running: dict[tuple[Any, str | None], _Step] = {}
        self._lock = threading.Lock()
        self._current: ContextVar[_TaskCall | None] = ContextVar(
            "uipath_iteration_budget_task", default=None
        )

    def check(self, spent: int) -> None:
        if spent >= self.max_iterations:
            raise max_iterations_error(self.max_iterations)

    @contextmanager
    def task_call(self, spent: int) -> Iterator[_TaskCall]:
        scope = _task_scope()
        checkpoint = (
            scope.saver.get_tuple(scope.checkpoint_config)
            if scope.saver is not None and scope.checkpoint_config is not None
            else None
        )
        with self._enter(spent, scope, checkpoint) as task:
            yield task

    @asynccontextmanager
    async def atask_call(self, spent: int) -> AsyncIterator[_TaskCall]:
        scope = _task_scope()
        checkpoint = (
            await scope.saver.aget_tuple(scope.checkpoint_config)
            if scope.saver is not None and scope.checkpoint_config is not None
            else None
        )
        with self._enter(spent, scope, checkpoint) as task:
            yield task

    @contextmanager
    def _enter(
        self, spent: int, scope: _TaskScope, checkpoint: CheckpointTuple | None
    ) -> Iterator[_TaskCall]:
        finished = _finished_siblings(checkpoint, scope.task_key)
        with self._lock:
            step = self._running.setdefault(scope.step_key, _Step(spent))
            for key, calls in finished.items():
                step.tasks.setdefault(key, _TaskCall(step, calls))
            task = step.tasks.setdefault(scope.task_key, _TaskCall(step))
            step.open += 1
        try:
            with self._charging(task):
                yield task
        finally:
            with self._lock:
                step.open -= 1
                if not step.open:
                    del self._running[scope.step_key]

    @contextmanager
    def _charging(self, task: _TaskCall) -> Iterator[None]:
        token = self._current.set(task)
        try:
            yield
        finally:
            self._current.reset(token)

    def dispatch(self, eval_call: _TaskCall) -> AbstractContextManager[None]:
        """Admit one subagent started from ``eval``, refused once the budget is spent."""
        subagent = _TaskCall(eval_call.step)
        with self._lock:
            self.check(eval_call.step.total)
            eval_call.dispatched.append(subagent)
        return self._charging(subagent)

    def record_subagent_calls(self, calls: int) -> None:
        current = self._current.get()
        if current is None:
            return
        with self._lock:
            current.calls = max(current.calls, calls)

    def spend_subagent(self, calls: int) -> int:
        """Charge one subagent model call and return the subagent's new count."""
        current = self._current.get()
        if current is None:
            return calls + 1
        with self._lock:
            current.calls = max(current.calls, calls)
            self.check(current.step.total)
            current.calls += 1
            return current.calls


_Dispatch = Callable[[Callable[[], Awaitable[Any]]], Awaitable[Any]]


class _BudgetedTask(BaseTool):
    """The ``task`` tool as ``task()`` in ``eval`` calls it, charged per subagent."""

    inner: BaseTool
    dispatch: _Dispatch

    async def arun(self, tool_input: Any, *args: Any, **kwargs: Any) -> Any:
        return await self.dispatch(
            partial(self.inner.arun, tool_input, *args, **kwargs)
        )

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("The code interpreter calls task() through arun.")


def _with_budgeted_task(
    request: ToolCallRequest, dispatch: _Dispatch
) -> ToolCallRequest:
    """The same ``eval`` call, with ``dispatch`` running each subagent its code starts."""
    tools = [
        _BudgetedTask(
            name=tool.name,
            description=tool.description,
            args_schema=tool.args_schema,
            inner=tool,
            dispatch=dispatch,
        )
        if tool.name == _TASK_TOOL_NAME
        else tool
        for tool in request.runtime.tools
    ]
    return dataclasses.replace(
        request, runtime=dataclasses.replace(request.runtime, tools=tools)
    )


def _with_subagent_spend(result: ToolMessage | Command[Any], spent: int) -> Any:
    if not spent:
        return result
    if isinstance(result, Command) and isinstance(result.update, dict):
        return dataclasses.replace(
            result, update={**result.update, _SUBAGENT_ITERATIONS_KEY: spent}
        )
    if isinstance(result, ToolMessage):
        return Command(update={"messages": [result], _SUBAGENT_ITERATIONS_KEY: spent})
    return result


class _MaxIterationsMiddleware(AgentMiddleware[AgentState[Any], Any]):
    """Stop the main loop once the turn has spent its iteration budget.

    Counts the AI messages the agent produced since the turn started, the way the
    standard agent's llm node does, and raises the same termination error. Calls
    made by finished subagents are added to a private state field when their task
    call returns. Both live in the checkpoint, so the spend survives a suspend and
    resume. The field is private, so deepagents never hands it to a subagent.
    """

    def __init__(
        self,
        budget: _IterationBudget,
        initial_message_count_key: str | None = None,
    ) -> None:
        self.budget = budget
        self.initial_message_count_key = initial_message_count_key
        annotations: dict[str, Any] = {
            _SUBAGENT_ITERATIONS_KEY: NotRequired[
                Annotated[int, PrivateStateAttr, operator.add]
            ]
        }
        if initial_message_count_key is not None:
            annotations[initial_message_count_key] = NotRequired[int | None]
        self.state_schema = type(
            "MaxIterationsState", (AgentState,), {"__annotations__": annotations}
        )

    @property
    def name(self) -> str:
        return _ITERATION_BUDGET_MIDDLEWARE_NAME

    def _spent(self, state: Any) -> int:
        initial_count = (
            cast("int | None", state.get(self.initial_message_count_key)) or 0
            if self.initial_message_count_key is not None
            else 0
        )
        messages = cast("list[Any]", state.get("messages") or [])
        produced = sum(
            1 for message in messages[initial_count:] if isinstance(message, AIMessage)
        )
        return produced + (state.get(_SUBAGENT_ITERATIONS_KEY) or 0)

    def _budgeted(self, request: ToolCallRequest, call: _TaskCall) -> ToolCallRequest:
        if request.tool_call["name"] != EVAL_TOOL_NAME:
            return request
        return _with_budgeted_task(request, partial(self._dispatch, call))

    async def _dispatch(
        self, call: _TaskCall, start: Callable[[], Awaitable[Any]]
    ) -> Any:
        """Run one subagent started from ``eval``, keeping a refusal its code may catch."""
        try:
            with self.budget.dispatch(call):
                return await start()
        except AgentRuntimeError as error:
            if _is_max_iterations(error):
                call.refusal = error
            raise

    def _result(
        self, result: ToolMessage | Command[Any], call: _TaskCall
    ) -> ToolMessage | Command[Any]:
        """The tool result with its spend. A refusal the ``eval`` code caught still ends the run."""
        if call.refusal is not None:
            raise call.refusal
        return _with_subagent_spend(result, call.total)

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        self.budget.check(self._spent(request.state))
        return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        self.budget.check(self._spent(request.state))
        return await handler(request)

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        if request.tool_call["name"] not in _SUBAGENT_STARTING_TOOLS:
            return handler(request)
        with self.budget.task_call(self._spent(request.state)) as task:
            result = handler(self._budgeted(request, task))
        return self._result(result, task)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        if request.tool_call["name"] not in _SUBAGENT_STARTING_TOOLS:
            return await handler(request)
        async with self.budget.atask_call(self._spent(request.state)) as task:
            result = await handler(self._budgeted(request, task))
        return self._result(result, task)


def _forced_answer_request(
    request: ModelRequest[Any], messages: list[AnyMessage]
) -> ModelRequest[Any]:
    """The same call with ``messages`` swapped in and tool calling off."""
    bound_tools = [tool for tool in request.tools if isinstance(tool, BaseTool)]
    kwargs = dict(
        get_payload_handler(request.model).get_tool_binding_kwargs(
            tools=bound_tools, tool_choice="none"
        )
    )
    # Pass both tool_choice="none" and also mark that any potential tool-calls should not
    # be streamed to the chat. This is extra insurance for models without tool_choice="none" support.
    overrides: dict[str, Any] = {
        "messages": messages,
        "model": without_tool_call_streaming(request.model),
    }
    if "tool_choice" in kwargs:
        overrides["tool_choice"] = kwargs.pop("tool_choice")

    # Handle Gemini's tool_config, which bind_tools receives via model_settings.
    if kwargs:
        overrides["model_settings"] = {**request.model_settings, **kwargs}
    return request.override(**overrides)


def _report_request(request: ModelRequest[Any]) -> ModelRequest[Any]:
    """The subagent's last call: a text report, also when it has a response format."""
    return _forced_answer_request(
        request, with_subagent_answer_request(request.messages)
    ).override(response_format=None)


def _without_tool_calls(response: ModelResponse[Any]) -> ModelResponse[Any]:
    """The reply with any potential tool calls dropped, so a spent turn cannot loop.

    Works in conjunction with without_tool_call_streaming, which prevents tool-call events from being streamed as chat events.
    """
    result = [
        replace_tool_calls(message, [])
        if isinstance(message, AIMessage) and message.tool_calls
        else message
        for message in response.result
    ]
    return dataclasses.replace(response, result=result)


def _is_max_iterations(error: AgentRuntimeError) -> bool:
    return error.error_info.code.endswith(
        AgentRuntimeErrorCode.TERMINATION_MAX_ITERATIONS.value
    )


def _is_empty_answer(error: AgentRuntimeError) -> bool:
    """Other failures share the code, so the title has to match too."""
    return (
        error.error_info.code.endswith(AgentRuntimeErrorCode.LLM_INVALID_RESPONSE.value)
        and error.error_info.title == _EMPTY_ANSWER_TITLE
    )


class _ConversationalMaxIterationsMiddleware(_MaxIterationsMiddleware):
    """When reaching max-iterations, answer with a non-tool-calling response instead of raising an error."""

    async def _dispatch(
        self, call: _TaskCall, start: Callable[[], Awaitable[Any]]
    ) -> Any:
        """Run one subagent started from ``eval``, or return a fixed text if refused."""
        try:
            charging = self.budget.dispatch(call)
        except AgentRuntimeError:
            return _NOT_STARTED_REPORT
        with charging:
            return await start()

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        if self._spent(request.state) < self.budget.max_iterations:
            return super().wrap_model_call(request, handler)
        return _without_tool_calls(
            handler(
                _forced_answer_request(request, with_answer_request(request.messages))
            )
        )

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        if self._spent(request.state) < self.budget.max_iterations:
            return await super().awrap_model_call(request, handler)
        return _without_tool_calls(
            await handler(
                _forced_answer_request(request, with_answer_request(request.messages))
            )
        )


class _SubagentIterationsMiddleware(AgentMiddleware[AgentState[Any], Any]):
    """Charge a subagent's model calls, counted in its own state, to the turn's budget."""

    state_schema = type(
        "SubagentIterationsState",
        (AgentState,),
        {
            "__annotations__": {
                _SUBAGENT_CALLS_KEY: NotRequired[Annotated[int, PrivateStateAttr]]
            }
        },
    )

    def __init__(self, budget: _IterationBudget) -> None:
        self.budget = budget

    @property
    def name(self) -> str:
        return _ITERATION_BUDGET_MIDDLEWARE_NAME

    def _spend(self, state: Any) -> int:
        return self.budget.spend_subagent(state.get(_SUBAGENT_CALLS_KEY) or 0)

    def _record(self, state: Any) -> None:
        self.budget.record_subagent_calls(state.get(_SUBAGENT_CALLS_KEY) or 0)

    def _charge_retries(self, calls: int, response: ModelResponse[Any]) -> int:
        """Charge the model calls a retry inside this one made, one per AI message."""
        replies = sum(isinstance(m, AIMessage) for m in response.result)
        if replies <= 1:
            return calls
        calls += replies - 1
        self.budget.record_subagent_calls(calls)
        return calls

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ExtendedModelResponse[Any]:
        calls = self._spend(request.state)
        response = handler(request)
        return ExtendedModelResponse(
            model_response=response,
            command=Command(
                update={_SUBAGENT_CALLS_KEY: self._charge_retries(calls, response)}
            ),
        )

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ExtendedModelResponse[Any]:
        calls = self._spend(request.state)
        response = await handler(request)
        return ExtendedModelResponse(
            model_response=response,
            command=Command(
                update={_SUBAGENT_CALLS_KEY: self._charge_retries(calls, response)}
            ),
        )

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        self._record(request.state)
        return handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        self._record(request.state)
        return await handler(request)

    def after_agent(self, state: AgentState[Any], runtime: Runtime[Any]) -> None:
        self._record(state)

    async def aafter_agent(self, state: AgentState[Any], runtime: Runtime[Any]) -> None:
        self._record(state)


class _ConversationalSubagentIterationsMiddleware(_SubagentIterationsMiddleware):
    """Turn a refused subagent call into one uncounted call for its report.

    A subagent refused before its first call has nothing to report: it answers a
    fixed text, without a model call. So does one whose report has no text.
    """

    @staticmethod
    def _fixed_report(text: str) -> ExtendedModelResponse[Any]:
        return ExtendedModelResponse(
            model_response=ModelResponse(result=[AIMessage(text)])
        )

    def _report(self, response: ModelResponse[Any]) -> ExtendedModelResponse[Any]:
        report = _without_tool_calls(response)
        if not any(message.text.strip() for message in report.result):
            return self._fixed_report(_NO_REPORT)
        return ExtendedModelResponse(model_response=report)

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ExtendedModelResponse[Any]:
        try:
            return super().wrap_model_call(request, handler)
        except AgentRuntimeError as error:
            if not _is_max_iterations(error):
                raise
        if not request.state.get(_SUBAGENT_CALLS_KEY):
            return self._fixed_report(_NOT_STARTED_REPORT)
        try:
            response = handler(_report_request(request))
        except AgentRuntimeError as error:
            if not _is_empty_answer(error):
                raise
            return self._fixed_report(_NO_REPORT)
        return self._report(response)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ExtendedModelResponse[Any]:
        try:
            return await super().awrap_model_call(request, handler)
        except AgentRuntimeError as error:
            if not _is_max_iterations(error):
                raise
        if not request.state.get(_SUBAGENT_CALLS_KEY):
            return self._fixed_report(_NOT_STARTED_REPORT)
        try:
            response = await handler(_report_request(request))
        except AgentRuntimeError as error:
            if not _is_empty_answer(error):
                raise
            return self._fixed_report(_NO_REPORT)
        return self._report(response)


@dataclass(frozen=True)
class _RuntimeSystemPrompt:
    """A system prompt that is either fixed or resolved from each invocation's input."""

    static_prompt: str | None
    build_prompt: Callable[[dict[str, Any]], str] | None
    state_key: str | None

    @property
    def middleware(self) -> list[AgentMiddleware[Any, Any]]:
        if self.state_key is None:
            return []
        return [_RuntimeSystemPromptMiddleware(self.state_key)]

    @property
    def state_fields(self) -> dict[str, Any]:
        if self.state_key is None:
            return {}
        return {self.state_key: (str | None, None)}

    def resolve(self, input_args: dict[str, Any]) -> dict[str, Any]:
        """Build the state update carrying the prompt for this invocation."""
        if self.build_prompt is None or self.state_key is None:
            return {}
        return {self.state_key: self.build_prompt(input_args)}


def _resolve_runtime_system_prompt(
    system_prompt: str | Callable[[dict[str, Any]], str],
    base_state: type[BaseModel],
    input_schema: type[BaseModel] | None,
) -> _RuntimeSystemPrompt:
    if not callable(system_prompt):
        return _RuntimeSystemPrompt(system_prompt, None, None)
    state_key = get_unique_model_field_name(
        "uipath__system_prompt", base_state, input_schema
    )
    return _RuntimeSystemPrompt(None, system_prompt, state_key)


@dataclass(frozen=True)
class _EpisodicMemory:
    """Recall from the agent's memory space, kept in graph state.

    The examples are searched once per run or exchange and stored under
    ``state_key``, so a resumed run, which does not search again, still sends them.
    """

    config: MemoryConfig | None
    state_key: str | None
    input_schema: type[BaseModel] | None
    model: BaseChatModel

    @property
    def middleware(self) -> list[AgentMiddleware[Any, Any]]:
        if self.state_key is None:
            return []
        return [_RecalledMemoryMiddleware(self.state_key)]

    @property
    def state_fields(self) -> dict[str, Any]:
        if self.state_key is None:
            return {}
        return {self.state_key: (str, "")}

    async def recall(self, input_args: dict[str, Any]) -> dict[str, Any]:
        """Build the state update carrying the examples for this invocation."""
        if self.config is None or self.state_key is None:
            return {}
        injection = await recall_memory_injection(
            self.config, input_args, input_schema=self.input_schema, model=self.model
        )
        return {self.state_key: injection}


def _resolve_episodic_memory(
    config: MemoryConfig | None,
    base_state: type[BaseModel],
    input_schema: type[BaseModel] | None,
    model: BaseChatModel,
) -> _EpisodicMemory:
    state_key = (
        get_unique_model_field_name(
            "uipath__memory_injection", base_state, input_schema
        )
        if config is not None
        else None
    )
    return _EpisodicMemory(config, state_key, input_schema, model)


def _iteration_budget_middleware(
    max_iterations: int | None,
    initial_message_count_key: str | None,
    force_answer_on_max_iterations: bool = False,
) -> tuple[list[AgentMiddleware[Any, Any]], list[AgentMiddleware[Any, Any]]]:
    """Middleware for the main agent and for its subagents, sharing one budget."""
    if max_iterations is None:
        return [], []
    budget = _IterationBudget(max_iterations)
    if force_answer_on_max_iterations:
        return (
            [_ConversationalMaxIterationsMiddleware(budget, initial_message_count_key)],
            [_ConversationalSubagentIterationsMiddleware(budget)],
        )
    return (
        [_MaxIterationsMiddleware(budget, initial_message_count_key)],
        [_SubagentIterationsMiddleware(budget)],
    )


def _tool_error_content(exc: Exception, request: ToolCallRequest) -> str | None:
    """Hand a failed tool call back to the model, except errors meant to end the run."""
    if isinstance(exc, AgentStartupError):
        return None
    if isinstance(exc, AgentRuntimeError) and exc.error_info.code.startswith(
        "AGENT_RUNTIME.TERMINATION_"
    ):
        return None
    return str(exc)


class _ProviderErrorMiddleware(AgentMiddleware[AgentState[Any], Any]):
    """Map a failed model call the way the standard agent's llm node maps it.

    A provider 400 becomes a user error with actionable detail instead of the
    gateway's raw body, and a centralized guardrail block ends the run, in a
    subagent too. Errors with no mapping propagate unchanged.
    """

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        try:
            return handler(request)
        except Exception as error:
            raise_for_llm_call_error(error)
            raise

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        try:
            return await handler(request)
        except Exception as error:
            raise_for_llm_call_error(error)
            raise


def _raise_error_tool() -> StructuredTool:
    def raise_error(message: str, details: str | None = None) -> None:
        raise llm_raised_error(message, details or "")

    return StructuredTool(
        name=RAISE_ERROR_TOOL.name,
        description=RAISE_ERROR_TOOL.description,
        args_schema=RAISE_ERROR_TOOL.args_schema,
        func=raise_error,
    )


class _RaiseErrorFilterMiddleware(AgentMiddleware[AgentState[Any], Any]):
    """Drop the raise_error calls the standard agent's llm node drops.

    A reply with a regular tool call keeps none, so the tools run and the model
    takes another turn. A reply with only control flow calls keeps the first.
    """

    def after_model(
        self, state: AgentState[Any], runtime: Runtime[Any]
    ) -> dict[str, Any] | None:
        reply = next(
            (m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None
        )
        if reply is None:
            return None
        kept = filter_control_flow_tool_calls(reply.tool_calls, {RAISE_ERROR_TOOL.name})
        tool_calls = [
            call
            for call in reply.tool_calls
            if call["name"] != RAISE_ERROR_TOOL.name or call in kept
        ]
        if len(tool_calls) == len(reply.tool_calls):
            return None
        return {"messages": [replace_tool_calls(reply, tool_calls)]}


_OUTPUT_TOOL_NUDGE = (
    "Call a tool to continue. Terminal tool calls must contain the final output."
)
_NAMED_OUTPUT_TOOL_NUDGE = (
    "If the task is done, call {names} now with the final output. "
    "If not, call the tool for the next step."
)


def _output_tool_nudge(request: ModelRequest[Any]) -> str:
    strategy = request.response_format
    if not isinstance(strategy, ToolStrategy):
        return _OUTPUT_TOOL_NUDGE
    names = " or ".join(spec.name for spec in strategy.schema_specs)
    return _NAMED_OUTPUT_TOOL_NUDGE.format(names=names)


# A subagent returns only a text report, so a reference it produces never reaches
# the main agent -- the only agent that fills the typed output.
class _PayloadHandlerMiddleware(AgentMiddleware[AgentState[Any], Any]):
    """Route deep-agent model calls through the provider's payload handler.

    The react path shapes every call and checks the finish reason. Deep agents
    do neither, so a Gemini subagent turn reaches Vertex with no function
    calling mode and its malformed replies read as final answers.
    """

    def _prepare_request(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        # create_agent derives the bound tool_choice after middleware runs, as
        # `"any" if structured_output_tools else request.tool_choice`, and
        # langchain_google_genai rejects a request carrying both that and a mode.
        if (
            request.tool_choice
            or request.response_format is not None
            # Handles when tool_config is already resolved in upstream middleware (particularly _ConversationalMaxIterationsMiddleware)
            or "tool_config" in request.model_settings
        ):
            return request
        bound_tools = [tool for tool in request.tools if isinstance(tool, BaseTool)]
        tool_config = (
            get_payload_handler(request.model)
            .get_tool_binding_kwargs(
                tools=bound_tools,
                tool_choice="auto",
                strict_mode=True,
            )
            .get("tool_config")
        )
        if tool_config is None:
            return request
        return request.override(
            model_settings={**request.model_settings, "tool_config": tool_config}
        )

    def _validate_response(
        self, request: ModelRequest[Any], response: ModelResponse[Any]
    ) -> None:
        self._check_stop_reason(request, response)
        self._reject_empty_answer(response)

    def _check_stop_reason(
        self, request: ModelRequest[Any], response: ModelResponse[Any]
    ) -> None:
        handler = get_payload_handler(request.model)
        for message in response.result:
            if isinstance(message, AIMessage):
                handler.check_stop_reason(message)

    @staticmethod
    def _missed_output_tool(
        request: ModelRequest[Any], response: ModelResponse[Any]
    ) -> bool:
        """A structured-output turn that ended with no tool call, so no answer."""
        if request.response_format is None or response.structured_response is not None:
            return False
        messages = [m for m in response.result if isinstance(m, AIMessage)]
        return bool(messages) and not messages[-1].tool_calls

    @staticmethod
    def _retry_request(request: ModelRequest[Any]) -> ModelRequest[Any]:
        # The stalled turn is not replayed: a reasoning-only turn can't be sent alone.
        nudge = _output_tool_nudge(request)
        return request.override(
            messages=[*request.messages, HumanMessage(content=nudge)]
        )

    @staticmethod
    def _missing_output_tool_error() -> AgentRuntimeError:
        return AgentRuntimeError(
            code=AgentRuntimeErrorCode.LLM_INVALID_RESPONSE,
            title="The model did not return a final answer.",
            detail=(
                "The model ended its turn without calling the output tool, even "
                "after being asked to. If you are using a BYOM configuration, "
                "verify your model deployment returns tool calls for the tools "
                "it is given."
            ),
            category=UiPathErrorCategory.SYSTEM,
        )

    def _reject_empty_answer(self, response: ModelResponse[Any]) -> None:
        """Refuse a turn with no text and no tool calls, which ends the loop."""
        if response.structured_response is not None:
            return
        messages = [m for m in response.result if isinstance(m, AIMessage)]
        if not messages:
            return
        last = messages[-1]
        if last.text.strip() or last.tool_calls:
            return
        # A reasoning-only turn has no text and no tool calls either.
        if any(block.get("type") != "text" for block in last.content_blocks):
            return
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.LLM_INVALID_RESPONSE,
            title=_EMPTY_ANSWER_TITLE,
            detail=(
                "The model produced neither text nor a tool call, which ends the "
                "agent loop with nothing to report. If you are using a BYOM "
                "configuration, verify your model deployment returns tool calls "
                "for the tools it is given."
            ),
            category=UiPathErrorCategory.SYSTEM,
        )

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        response = handler(self._prepare_request(request))
        self._check_stop_reason(request, response)
        if self._missed_output_tool(request, response):
            response = handler(self._prepare_request(self._retry_request(request)))
            self._check_stop_reason(request, response)
            if self._missed_output_tool(request, response):
                raise self._missing_output_tool_error()
        self._reject_empty_answer(response)
        return response

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        response = await handler(self._prepare_request(request))
        self._check_stop_reason(request, response)
        if self._missed_output_tool(request, response):
            response = await handler(
                self._prepare_request(self._retry_request(request))
            )
            self._check_stop_reason(request, response)
            if self._missed_output_tool(request, response):
                raise self._missing_output_tool_error()
        self._reject_empty_answer(response)
        return response


def _is_opaque(
    spec: SubAgent | CompiledSubAgent | AsyncSubAgent,
) -> TypeIs[CompiledSubAgent | AsyncSubAgent]:
    """Whether the subagent is a compiled (``runnable``) or remote (``graph_id``) graph."""
    return "runnable" in spec or "graph_id" in spec


def _reject_unfiltered_subagents(
    subagents: Sequence[SubAgent | CompiledSubAgent | AsyncSubAgent],
    middleware: Sequence[AgentMiddleware[Any, Any]],
) -> None:
    """Refuse subagents the built-in tool settings can't reach.

    A compiled or remote subagent keeps the tools of its own graph, and a caller's
    own subagent middleware replaces the one that carries the filter.
    """
    names = [f"'{spec['name']}'" for spec in subagents if _is_opaque(spec)]
    names += [
        type(m).__name__
        for m in middleware
        if isinstance(m, (SubAgentMiddleware, AsyncSubAgentMiddleware))
    ]
    if not names:
        return
    raise AgentStartupError(
        code=AgentStartupErrorCode.INVALID_AGENT_CONFIG,
        title="Built-in tool settings cannot apply to these subagents",
        detail=(
            f"{', '.join(names)} keep{'s' if len(names) == 1 else ''} the tools "
            "of their own graph. Pass subagents as declarative specs in "
            "`subagents`, or build the agent without built-in tool settings."
        ),
        category=UiPathErrorCategory.USER,
    )


class _RefusalResponseMiddleware(AgentMiddleware[AgentState[Any], Any]):
    """Return a refused main-agent turn as a response instead of ``ModelRefusalError``.

    Sits outside the caller's middleware, so a ``ModelFallbackMiddleware`` there
    still sees the refusal, and applies the provider's stop-reason check itself.
    A structured-output turn has no answer to return, so its refusal propagates.
    """

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        try:
            return handler(request)
        except ModelRefusalError as error:
            return _refused_response(request, error)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        try:
            return await handler(request)
        except ModelRefusalError as error:
            return _refused_response(request, error)


def _refused_response(
    request: ModelRequest[Any], error: ModelRefusalError
) -> ModelResponse[Any]:
    if isinstance(error.__context__, StructuredOutputValidationError):
        raise error.__context__
    if not isinstance(error.raw_message, AIMessage):
        raise error
    get_payload_handler(request.model).check_stop_reason(error.raw_message)
    if request.response_format is not None:
        raise error
    return ModelResponse(result=[error.raw_message])


def _harness_profile_key(model: BaseChatModel) -> str | None:
    """Return the key deepagents resolves a pre-built model's profile under.

    A canonical ``provider:model`` identifier is used as-is; a bare identifier is
    combined with the provider. Returns ``None`` otherwise — never a provider-only
    key, which would over-apply the override to every model of that provider, and
    ``None`` when deepagents no longer exposes its model helpers.
    """
    try:
        from deepagents._models import get_model_identifier, get_model_provider
    except ImportError:
        return None
    identifier = get_model_identifier(model)
    provider = get_model_provider(model)
    if identifier and ":" in identifier:
        return identifier
    if provider and identifier:
        return f"{provider}:{identifier}"
    return None


def _disable_implicit_general_purpose(
    model: BaseChatModel,
    subagents: Sequence[SubAgent | CompiledSubAgent | AsyncSubAgent],
) -> None:
    if any(spec.get("name") == GENERAL_PURPOSE_SUBAGENT["name"] for spec in subagents):
        return
    key = _harness_profile_key(model)
    if key is None:
        raise AgentStartupError(
            code=AgentStartupErrorCode.INVALID_AGENT_CONFIG,
            title="Configured subagents cannot be applied",
            detail=(
                f"No harness profile key for model {type(model).__name__}, so "
                "deepagents would add its own general-purpose subagent next to "
                "the configured ones."
            ),
            category=UiPathErrorCategory.SYSTEM,
        )
    register_harness_profile(
        key,
        HarnessProfile(
            general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)
        ),
    )


def _fork_task_marker(spec: SubAgent) -> list[AgentMiddleware[Any, Any]]:
    """A fork's own marker of its task message; nothing for any other subagent."""
    if spec.get("mode") != "fork":
        return []
    return [ForkTaskMiddleware(spec.get("system_prompt"))]


def _resolve_subagent_specs(
    subagents: Sequence[SubAgent | CompiledSubAgent | AsyncSubAgent] | None,
    shared_tools: Sequence[BaseTool],
    skills: Sequence[str] | None,
    middleware: Sequence[AgentMiddleware[Any, Any]] = (),
    leading_middleware: Sequence[AgentMiddleware[Any, Any]] = (),
    isolated_middleware: Sequence[AgentMiddleware[Any, Any]] = (),
) -> list[SubAgent | CompiledSubAgent | AsyncSubAgent]:
    """Pin the shared tool list and middleware on every subagent spec.

    ``None`` means the caller did not configure subagents, so the implicit
    ``general-purpose`` subagent is appended. A list, empty included, is used as
    is: an empty list declares no subagents. ``create_advanced_agent`` stops
    deepagents from auto-adding its own ``general-purpose`` next to a list
    through the harness profile (``GeneralPurposeSubagentProfile(enabled=False)``).

    deepagents hands a subagent the parent's ``tools`` unless its spec declares its
    own (``graph.py``: ``spec.get("tools") if "tools" in spec else tools``).

    The auto-added ``general-purpose`` subagent is replaced with an explicit spec,
    since it would otherwise inherit the parent list too. Supplying a spec under
    that name suppresses the built-in one, so the profile's ``description`` and
    ``system_prompt`` overrides do not apply to it. ``skills`` has to be repeated into the
    spec: the built-in branch reads the top-level ``skills`` argument, while a
    caller-supplied spec reads ``spec["skills"]``, so omitting it silently drops
    skills from that subagent.

    ``middleware`` rides along for the same reason: ``create_deep_agent`` gives its
    own ``middleware`` argument to the main agent alone. ``leading_middleware``
    goes ahead of a spec's own middleware, so a code interpreter the spec brings
    sees only what it lets through. ``isolated_middleware`` follows the spec's own,
    on every subagent but a fork: a fork already inherits the main agent's
    middleware. Each subagent gets its own outermost ``UnknownToolMiddleware``, and a
    fork a ``ForkTaskMiddleware`` for its instructions.
    A compiled (``runnable``) or remote (``graph_id``) subagent takes none of
    these.
    """
    resolved: list[SubAgent | CompiledSubAgent | AsyncSubAgent] = []
    for spec in subagents or ():
        # A compiled or remote subagent brings its own graph; nothing to add to it.
        if _is_opaque(spec):
            resolved.append(spec)
            continue
        resolved.append(
            {
                **spec,
                "tools": list(spec["tools"] if "tools" in spec else shared_tools),
                "middleware": [
                    UnknownToolMiddleware(),
                    *_fork_task_marker(spec),
                    *leading_middleware,
                    *spec.get("middleware", []),
                    *(isolated_middleware if spec.get("mode") != "fork" else ()),
                    *middleware,
                ],
            }
        )

    if subagents is None and not any(
        spec.get("name") == GENERAL_PURPOSE_SUBAGENT["name"] for spec in resolved
    ):
        gp: dict[str, Any] = {
            **GENERAL_PURPOSE_SUBAGENT,
            "tools": list(shared_tools),
            "middleware": [
                UnknownToolMiddleware(),
                *leading_middleware,
                *isolated_middleware,
                *middleware,
            ],
        }
        if skills:
            gp["skills"] = list(skills)
        resolved.append(gp)  # type: ignore[arg-type]
    return resolved


def create_advanced_agent(
    model: BaseChatModel,
    system_prompt: str | SystemMessage | None = "",
    tools: Sequence[BaseTool] = (),
    subagents: Sequence[SubAgent | CompiledSubAgent | AsyncSubAgent] | None = None,
    backend: BackendProtocol | None = None,
    response_format: ResponseFormat[Any] | None = None,
    memory: Sequence[str] = (),
    middleware: Sequence[AgentMiddleware[Any, Any]] = (),
    skills: Sequence[str] | None = None,
    max_iterations: int | None = None,
    initial_message_count_key: str | None = None,
    force_answer_on_max_iterations: bool = False,
    unforced_tool_choice: bool = False,
    built_in_tools: ResolvedBuiltInTools | None = None,
    subagent_middleware: Sequence[AgentMiddleware[Any, Any]] = (),
    isolated_subagent_middleware: Sequence[AgentMiddleware[Any, Any]] = (),
    thinking_tool_choice: bool = False,
    map_provider_errors: bool = False,
    main_agent_tools: Sequence[BaseTool] = (),
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Create a deepagents agent with planning, filesystem, and sub-agent tools.

    ``memory`` is a list of file paths loaded via deepagents' ``MemoryMiddleware``:
    each is read from ``backend`` and injected into the system prompt every turn,
    and the model maintains them with ``write_file`` and ``edit_file``. Empty
    disables the middleware.

    ``skills`` is a list of skill source paths for deepagents' ``SkillsMiddleware``;
    ``None`` or empty disables it (mirroring ``_create_deep_agent``'s contract).

    ``max_iterations`` caps the model calls of a turn, declarative subagent calls
    included, also those started with ``task()`` in ``eval``, checked before each
    model call the loop makes. The main agent counts
    the AI messages its turn keeps in its history, and a subagent charges each AI
    message a model call returns. A retry whose message a later retry replaces is
    not counted (``_PayloadHandlerMiddleware``'s nudge replaces
    ``ToolChoiceMiddleware``'s calls), so a loop step can make up to four model
    calls under one check and count two of them. ``None`` leaves it uncapped.
    ``initial_message_count_key`` names the state field holding the message count
    at the start of the turn, for agents whose input carries earlier turns.
    ``force_answer_on_max_iterations`` makes a spent turn answer instead of failing:
    the main agent, and any subagent that already made a call, get one more
    uncounted call with tool calling off. A subagent refused before its first call
    answers a fixed text instead.

    ``unforced_tool_choice`` adds ``ToolChoiceMiddleware``, which sends the main
    agent's structured-output calls unforced on models that reject a forced tool
    choice. It must stay after ``shared_middleware`` so that
    ``_PayloadHandlerMiddleware`` sees the original ``response_format``.
    ``thinking_tool_choice`` adds it for models with thinking on, whose text replies
    get a thinking-off forced retry, on the main agent and on every declarative
    subagent, whose structured-output calls it unforces the same way.

    ``map_provider_errors`` maps a failed model call the way the standard agent
    maps it (see ``_ProviderErrorMiddleware``), on the main agent and every
    subagent. Off, the error reaches the runtime unchanged.

    ``built_in_tools`` applies the agent's built-in tool settings (see
    ``resolve_built_in_tools``) to the main agent and every subagent; ``None``
    keeps deepagents' full tool set. Its filter goes ahead of ``middleware``, and
    ahead of each subagent's own middleware, so a code interpreter can't reach a
    turned-off tool either. Without both ``write_file`` and ``edit_file`` it also
    drops ``memory``, which the model writes with them. A compiled or remote
    subagent, or a ``SubAgentMiddleware`` in ``middleware``, is rejected while
    ``built_in_tools`` is given: its subagents keep their own tools.

    ``subagent_middleware`` goes on every declarative subagent, ahead of the
    subagent's own middleware, so a code interpreter the subagent brings runs the
    tools it offers. A ``StaticArgsMiddleware`` must come before the code
    interpreter's, in ``middleware`` and in every subagent; see
    ``check_static_args_order``.

    ``subagents`` ``None`` keeps the implicit ``general-purpose`` subagent; a list
    is the exact set of subagents (see ``_resolve_subagent_specs``).

    ``middleware`` runs on the main agent only. ``isolated_subagent_middleware``
    runs on every declarative subagent except a fork, which inherits ``middleware``.

    ``UnknownToolMiddleware`` is the outermost user middleware of the main agent
    and of each declarative subagent.

    ``main_agent_tools`` go to the main agent only, after ``tools``.
    """
    check_static_args_order(middleware)
    tools = [
        tool.with_workspace(backend)
        if isinstance(tool, CreateFileTool)
        and tool.workspace is None
        and backend is not None
        else tool
        for tool in tools
    ]
    shared_middleware: list[AgentMiddleware[Any, Any]] = [
        ToolErrorMiddleware(_tool_error_content),
        *([_ProviderErrorMiddleware()] if map_provider_errors else []),
        _PayloadHandlerMiddleware(),
        JobAttachmentsMiddleware(),
        SubagentFilesSentMiddleware(),
    ]
    tool_filter: list[AgentMiddleware[Any, Any]] = []
    if built_in_tools is not None:
        _reject_unfiltered_subagents(subagents or (), middleware)
        tool_filter = [BuiltInToolFilterMiddleware(built_in_tools)]
        if not built_in_tools.supports_memory:
            memory = ()
    if subagents is not None:
        _disable_implicit_general_purpose(model, subagents)
    main_budget, subagent_budget = _iteration_budget_middleware(
        max_iterations,
        initial_message_count_key,
        force_answer_on_max_iterations,
    )
    resolved_subagents = _resolve_subagent_specs(
        subagents,
        tools,
        skills,
        [
            *shared_middleware,
            *(
                [ToolChoiceMiddleware(skip_forced=False, thinking=True)]
                if thinking_tool_choice
                else []
            ),
        ],
        leading_middleware=[*subagent_budget, *tool_filter, *subagent_middleware],
        isolated_middleware=isolated_subagent_middleware,
    )
    for spec in resolved_subagents:
        if not _is_opaque(spec):
            check_static_args_order(spec.get("middleware", []))
    return _create_deep_agent(
        model=model,
        system_prompt=system_prompt,
        tools=[*tools, *main_agent_tools],
        subagents=resolved_subagents,
        backend=backend,
        response_format=response_format,
        memory=list(memory) or None,
        middleware=[
            UnknownToolMiddleware(),
            _RefusalResponseMiddleware(),
            *main_budget,
            *tool_filter,
            *middleware,
            *shared_middleware,
            *(
                [
                    ToolChoiceMiddleware(
                        skip_forced=unforced_tool_choice,
                        thinking=thinking_tool_choice,
                    )
                ]
                if unforced_tool_choice or thinking_tool_choice
                else []
            ),
        ],
        skills=list(skills) if skills else None,
    )


def _reads_agent_input(middleware: Sequence[AgentMiddleware[Any, Any]]) -> bool:
    return any(isinstance(m, AgentInputStateMiddleware) for m in middleware)


def _declaring_agent_input(
    middleware: Sequence[AgentMiddleware[Any, Any]], tools: Sequence[BaseTool]
) -> list[AgentMiddleware[Any, Any]]:
    """``middleware``, declaring the agent input key when a tool binds agent inputs.

    The key goes in state whether or not the static-args middleware is wired, so
    a run checkpointed without it still holds the input when a build that wires
    it resumes the run.
    """
    if _reads_agent_input(middleware) or not any(map(binds_agent_input, tools)):
        return list(middleware)
    return [AgentInputStateMiddleware(), *middleware]


def create_advanced_agent_graph(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    system_prompt: str | Callable[[dict[str, Any]], str],
    backend: BackendProtocol | None,
    response_format: ResponseFormat[Any] | None,
    input_schema: type[BaseModel] | None,
    output_schema: type[BaseModel],
    build_user_message: Callable[[dict[str, Any]], str],
    skills: Sequence[str] | None = None,
    output_files_enabled: bool = False,
    max_iterations: int | None = None,
    middleware: Sequence[AgentMiddleware[Any, Any]] = (),
    unforced_tool_choice: bool = False,
    built_in_tools: ResolvedBuiltInTools | None = None,
    subagent_middleware: Sequence[AgentMiddleware[Any, Any]] = (),
    subagents: Sequence[SubAgent | CompiledSubAgent | AsyncSubAgent] | None = None,
    isolated_subagent_middleware: Sequence[AgentMiddleware[Any, Any]] = (),
    episodic_memory: MemoryConfig | None = None,
    thinking_tool_choice: bool = False,
    map_provider_errors: bool = False,
) -> StateGraph[Any, Any, Any, Any]:
    """Wrap the advanced agent in a parent graph that maps typed I/O to/from messages.

    With a ``FilesystemBackend``, attachment-shaped inputs are downloaded into the
    workspace and given a ``FilePath`` before the user message is built. A
    ``FilesystemBackend`` also enables workspace memory: deepagents'
    ``MemoryMiddleware`` reads ``/memory/MEMORY.md`` from the backend each turn.
    Memory stays disabled for non-filesystem backends, which carry no workspace.

    With ``output_files_enabled``, a job-attachment field in the output schema
    is gated by a verification node: an unfilled required file field, or a
    reference to an attachment that is not linked to this job, sends the agent
    back for another turn instead of emitting an output it cannot honor.

    ``max_iterations`` is ``create_advanced_agent``'s iteration budget, subagent
    calls included; ``None`` leaves it uncapped. ``unforced_tool_choice``,
    ``thinking_tool_choice`` and ``map_provider_errors`` are passed to
    ``create_advanced_agent``.

    ``built_in_tools`` is passed to ``create_advanced_agent``, which can also
    drop memory (see there). ``subagent_middleware`` goes on every declarative
    subagent.

    When ``middleware`` holds an ``AgentInputStateMiddleware``, such as the
    static-args middleware, or a tool binds an argument to an agent input, the
    invocation's input is kept in the agent's state, which deepagents also hands to
    every subagent.

    ``episodic_memory`` enables recall from the agent's memory space. Before the
    agent starts, the raw input is searched the way the standard agent's recall
    node searches it, and the examples are appended to the system prompt of every
    model call of the run, as the standard agent appends them.

    The main agent can end the run with an error by calling ``raise_error``, in a
    reply with no regular tool call, as the standard agent can.
    """
    middleware = _declaring_agent_input(middleware, tools)
    subagent_middleware = _declaring_agent_input(subagent_middleware, tools)
    memory_sources = (
        [MEMORY_INDEX_VIRTUAL_PATH] if isinstance(backend, FilesystemBackend) else []
    )
    runtime_prompt = _resolve_runtime_system_prompt(
        system_prompt, AdvancedAgentGraphState, input_schema
    )
    recalled = _resolve_episodic_memory(
        episodic_memory, AdvancedAgentGraphState, input_schema, model
    )
    output_file_fields = (
        get_output_file_fields(output_schema) if output_files_enabled else []
    )

    inner_graph = create_advanced_agent(
        model=model,
        tools=tools,
        subagents=subagents,
        system_prompt=runtime_prompt.static_prompt,
        backend=backend,
        response_format=response_format,
        memory=memory_sources,
        middleware=[
            *runtime_prompt.middleware,
            *recalled.middleware,
            *middleware,
            _RaiseErrorFilterMiddleware(),
        ],
        skills=skills,
        max_iterations=max_iterations,
        unforced_tool_choice=unforced_tool_choice,
        built_in_tools=built_in_tools,
        subagent_middleware=subagent_middleware,
        isolated_subagent_middleware=isolated_subagent_middleware,
        thinking_tool_choice=thinking_tool_choice,
        map_provider_errors=map_provider_errors,
        main_agent_tools=[_raise_error_tool()],
    )

    output_file_retries_key = get_unique_model_field_name(
        "uipath__output_file_retries", AdvancedAgentGraphState, input_schema
    )
    state_fields: dict[str, Any] = {
        **runtime_prompt.state_fields,
        **recalled.state_fields,
    }
    if output_file_fields:
        state_fields[output_file_retries_key] = (int, 0)
    attachment_paths = (
        get_job_attachment_paths(input_schema) if input_schema is not None else []
    )
    state_fields[JOB_ATTACHMENTS_STATE_KEY] = (dict[str, dict[str, Any]], {})
    keeps_agent_input = _reads_agent_input(middleware)
    if keeps_agent_input:
        state_fields[AGENT_INPUT_STATE_KEY] = (dict[str, Any], {})

    wrapper_state = create_state_with_input(input_schema)
    if state_fields:
        wrapper_state = create_model(
            "RuntimeAdvancedAgentGraphState",
            __base__=wrapper_state,
            **state_fields,
        )
    internal_fields = set(AdvancedAgentGraphState.model_fields) | set(state_fields)

    async def transform_input_async(state: BaseModel) -> dict[str, Any]:
        state_data = state.model_dump()
        input_data = {k: v for k, v in state_data.items() if k not in internal_fields}
        input_args = (
            input_schema.model_validate(input_data).model_dump(by_alias=True)
            if input_schema is not None
            else {}
        )
        update: dict[str, Any] = {}
        if keeps_agent_input:
            update[AGENT_INPUT_STATE_KEY] = dict(input_args)
        # Searched before attachments are downloaded: the memory key holds the
        # attachment reference the standard agent searches on, not a FilePath.
        update.update(await recalled.recall(input_args))
        if attachment_paths and input_schema is not None:
            update[JOB_ATTACHMENTS_STATE_KEY] = dump_attachments(
                {
                    str(attachment.id): attachment
                    for attachment in get_job_attachments(input_schema, input_args)
                    if attachment.id is not None
                }
            )
            input_args = await resolve_input_attachments(
                backend, attachment_paths, input_args
            )
        user_text = build_user_message(input_args)
        update["messages"] = [HumanMessage(content=user_text, id="user-input")]
        update.update(runtime_prompt.resolve(input_args))
        return update

    def transform_output(state: BaseModel) -> dict[str, Any]:
        structured = getattr(state, "structured_response", {})
        return output_schema.model_validate(structured).model_dump()

    async def verify_output_files(
        state: BaseModel,
    ) -> Command[Literal["advanced_agent", "transform_output"]]:
        structured = getattr(state, "structured_response", {}) or {}
        problem, output = await check_output_files(
            output_file_fields, structured, create_file_tool_name(tools)
        )
        if problem is None:
            return Command(
                goto="transform_output", update={"structured_response": output}
            )

        retries = getattr(state, output_file_retries_key, 0) or 0
        if retries >= DEFAULT_MAX_OUTPUT_FILE_RETRIES:
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.OUTPUT_VALIDATION_ERROR,
                title="Agent did not produce the required output file",
                detail=(
                    f"{problem} The agent was given "
                    f"{DEFAULT_MAX_OUTPUT_FILE_RETRIES} chance(s) to correct this "
                    "and did not. Verify the agent's prompt asks for the file, and "
                    "that the output schema's file fields are the ones you intend."
                ),
                category=UiPathErrorCategory.USER,
            )

        # The structured-output tool call is already answered by this point, so the
        # correction goes in as a new user turn rather than a tool result.
        return Command(
            goto="advanced_agent",
            update={
                "messages": [HumanMessage(content=problem)],
                output_file_retries_key: retries + 1,
            },
        )

    wrapper: StateGraph[Any, Any, Any, Any] = StateGraph(
        wrapper_state, input_schema=input_schema, output_schema=output_schema
    )
    wrapper.add_node("transform_input", transform_input_async)
    wrapper.add_node("advanced_agent", inner_graph)
    wrapper.add_node("transform_output", transform_output)
    wrapper.add_edge(START, "transform_input")
    wrapper.add_edge("transform_input", "advanced_agent")
    if output_file_fields:
        wrapper.add_node("verify_output_files", verify_output_files)
        wrapper.add_edge("advanced_agent", "verify_output_files")
    else:
        wrapper.add_edge("advanced_agent", "transform_output")
    wrapper.add_edge("transform_output", END)

    return wrapper


def create_conversational_advanced_agent_graph(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    system_prompt: str | Callable[[dict[str, Any]], str],
    backend: BackendProtocol | None,
    skills: Sequence[str] | None = None,
    input_schema: type[BaseModel] | None = None,
    output_schema: type[BaseModel] | None = None,
    max_iterations: int | None = None,
    middleware: Sequence[AgentMiddleware[Any, Any]] = (),
    built_in_tools: ResolvedBuiltInTools | None = None,
    subagent_middleware: Sequence[AgentMiddleware[Any, Any]] = (),
    subagents: Sequence[SubAgent | CompiledSubAgent | AsyncSubAgent] | None = None,
    isolated_subagent_middleware: Sequence[AgentMiddleware[Any, Any]] = (),
    episodic_memory: MemoryConfig | None = None,
    map_provider_errors: bool = False,
) -> StateGraph[Any, Any, Any, Any]:
    """Wrap the advanced agent in a parent graph that speaks the conversational contract.

    Conversational agents receive the full conversation history in the
    ``messages`` input each exchange and must output the newly produced
    messages as ``uipath__agent_response_messages``. Callable system prompts
    are resolved once from the exchange input and used by the deep agent for
    that invocation.

    When ``output_schema`` declares fields beyond the response messages, they are
    filled the same way the standard conversational agent fills them: a focused
    extraction call over the exchange's messages, after the loop has finished.
    The loop itself produces messages, so nothing in it can produce those fields.

    ``max_iterations`` caps the model calls the agent loop may make per exchange,
    subagent calls included; ``None`` leaves it uncapped.

    ``built_in_tools`` is passed to ``create_advanced_agent``, which can also
    drop memory (see there), and so is ``map_provider_errors``.
    ``subagent_middleware`` goes on every declarative subagent.

    When ``middleware`` holds an ``AgentInputStateMiddleware``, such as the
    static-args middleware, or a tool binds an argument to an agent input, the
    exchange's input is kept in the agent's state, which deepagents also hands to
    every subagent.

    ``episodic_memory`` enables recall from the agent's memory space at the start
    of every exchange, searched on the exchange's declared input (see
    ``create_advanced_agent_graph``).
    """
    middleware = _declaring_agent_input(middleware, tools)
    subagent_middleware = _declaring_agent_input(subagent_middleware, tools)
    memory_sources = (
        [MEMORY_INDEX_VIRTUAL_PATH] if isinstance(backend, FilesystemBackend) else []
    )
    runtime_prompt = _resolve_runtime_system_prompt(
        system_prompt, _ConversationalAdvancedAgentGraphInput, input_schema
    )
    recalled = _resolve_episodic_memory(
        episodic_memory, _ConversationalAdvancedAgentGraphInput, input_schema, model
    )
    initial_message_count_key = get_unique_model_field_name(
        "initial_message_count",
        _ConversationalAdvancedAgentGraphInput,
        input_schema,
    )

    inner_graph = create_advanced_agent(
        model=model,
        tools=tools,
        subagents=subagents,
        system_prompt=runtime_prompt.static_prompt,
        backend=backend,
        memory=memory_sources,
        middleware=[*runtime_prompt.middleware, *recalled.middleware, *middleware],
        skills=skills,
        max_iterations=max_iterations,
        initial_message_count_key=initial_message_count_key,
        # When reaching max-iterations, produce a conversational message rather than throw an error
        force_answer_on_max_iterations=True,
        built_in_tools=built_in_tools,
        subagent_middleware=subagent_middleware,
        isolated_subagent_middleware=isolated_subagent_middleware,
        map_provider_errors=map_provider_errors,
    )

    class ConversationalAdvancedAgentOutput(BaseModel):
        uipath__agent_response_messages: list[UiPathConversationMessageData] = Field(
            default_factory=list
        )

    with_output_extraction = has_custom_conversational_output_fields(output_schema)
    graph_output: type[BaseModel] = (
        output_schema
        if with_output_extraction and output_schema is not None
        else ConversationalAdvancedAgentOutput
    )

    graph_input: type[BaseModel] = _ConversationalAdvancedAgentGraphInput
    wrapper_input: type[BaseModel] = _ConversationalAdvancedAgentGraphInput
    if input_schema:
        conflicting_fields = [
            field_name
            for field_name, field in input_schema.model_fields.items()
            if field_name != "messages" and field.alias == "messages"
        ]
        if conflicting_fields:
            raise ValueError(
                "Conversational input fields cannot use the reserved 'messages' alias: "
                + ", ".join(conflicting_fields)
            )
        wrapper_input = create_state_with_input(
            input_schema,
            base=_ConversationalAdvancedAgentGraphInput,
            name="CompleteConversationalAdvancedAgentInput",
            model_config=ConfigDict(validate_by_alias=True, validate_by_name=True),
        )
        graph_input = (
            input_schema if "messages" in input_schema.model_fields else wrapper_input
        )

    conversational_output_key = get_unique_model_field_name(
        "uipath__conversational_output",
        _ConversationalAdvancedAgentGraphInput,
        input_schema,
    )
    state_fields: dict[str, Any] = {
        initial_message_count_key: (int | None, None),
        **runtime_prompt.state_fields,
        **recalled.state_fields,
    }
    if with_output_extraction:
        state_fields[conversational_output_key] = (dict[str, Any] | None, None)
    keeps_agent_input = _reads_agent_input(middleware)
    if keeps_agent_input:
        state_fields[AGENT_INPUT_STATE_KEY] = (dict[str, Any], {})
    wrapper_state = cast(
        type[BaseModel],
        create_model(
            "ConversationalAdvancedAgentGraphState",
            __base__=wrapper_input,
            **state_fields,
        ),
    )

    internal_fields = set(_ConversationalAdvancedAgentGraphInput.model_fields) | set(
        state_fields
    )

    def declared_input(state: BaseModel) -> dict[str, Any]:
        """The exchange input as declared by the agent, without the wrapper's fields."""
        if input_schema is None:
            return {}
        wrapper_fields = set(input_schema.model_fields) & internal_fields
        return input_schema.model_construct(
            **{
                field_name: getattr(state, field_name)
                for field_name in input_schema.model_fields
                if field_name not in wrapper_fields
            }
        ).model_dump(by_alias=True, exclude=wrapper_fields)

    async def capture_exchange_start(state: BaseModel) -> dict[str, Any]:
        messages = cast(ConversationalAdvancedAgentGraphState, state).messages
        update: dict[str, Any] = {initial_message_count_key: len(messages)}
        hydrated_messages = await resolve_message_attachments(backend, messages)
        if hydrated_messages:
            update["messages"] = hydrated_messages
        if keeps_agent_input:
            update[AGENT_INPUT_STATE_KEY] = declared_input(state)
        if runtime_prompt.build_prompt is not None:
            update.update(runtime_prompt.resolve(declared_input(state)))
        update.update(await recalled.recall(declared_input(state)))
        return update

    def _new_messages(state: BaseModel) -> list[Any]:
        initial_count = getattr(state, initial_message_count_key) or 0
        messages = cast(ConversationalAdvancedAgentGraphState, state).messages
        return list(messages[initial_count:])

    def transform_output(state: BaseModel) -> dict[str, Any]:
        new_messages = _new_messages(state)
        converted = (
            UiPathChatMessagesMapper.map_langchain_messages_to_uipath_message_data_list(
                messages=new_messages, include_tool_results=False
            )
            if new_messages
            else []
        )
        if not with_output_extraction or output_schema is None:
            return {"uipath__agent_response_messages": converted}

        custom_fields = getattr(state, conversational_output_key, None) or {}
        output = {
            **custom_fields,
            "uipath__agent_response_messages": [
                message.model_dump(by_alias=True) for message in converted
            ],
        }
        return output_schema.model_validate(output).model_dump(
            by_alias=True, exclude_none=True
        )

    extract_output = (
        create_conversational_output_extractor(model, output_schema)
        if with_output_extraction and output_schema is not None
        else None
    )

    async def generate_conversational_output(state: BaseModel) -> dict[str, Any]:
        assert extract_output is not None  # guarded by with_output_extraction
        messages = cast(ConversationalAdvancedAgentGraphState, state).messages
        # Inject the system prompt into the messages array for extraction, matching
        # standard loop behavior (for advanced, the system prompt is not in the messages array for the core loop).
        system_prompt = runtime_prompt.static_prompt or (
            getattr(state, runtime_prompt.state_key, None)
            if runtime_prompt.state_key
            else None
        )
        if system_prompt:
            messages = [SystemMessage(content=system_prompt), *messages]
        return {conversational_output_key: await extract_output(messages)}

    wrapper: StateGraph[Any, Any, Any, Any] = StateGraph(
        wrapper_state,
        input_schema=graph_input,
        output_schema=graph_output,
    )
    wrapper.add_node("capture_exchange_start", capture_exchange_start)
    wrapper.add_node("advanced_agent", inner_graph)
    wrapper.add_node("transform_output", transform_output)
    wrapper.add_edge(START, "capture_exchange_start")
    wrapper.add_edge("capture_exchange_start", "advanced_agent")
    if with_output_extraction:
        wrapper.add_node(
            "generate_conversational_output", generate_conversational_output
        )
        wrapper.add_edge("advanced_agent", "generate_conversational_output")
        wrapper.add_edge("generate_conversational_output", "transform_output")
    else:
        wrapper.add_edge("advanced_agent", "transform_output")
    wrapper.add_edge("transform_output", END)

    return wrapper
