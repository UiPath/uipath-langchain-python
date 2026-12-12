"""The low-code agent's guard subgraphs, with the shared guardrail logic in their nodes.

Each function returns what its ``guardrails_subgraph`` counterpart returns: the
plain node when no guardrail applies, else a subgraph with the same node names,
order and routes. A check node evaluates and saves a failed verdict; the action
nodes act on it, so a resume replays only the node that waits.
"""

import json
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Protocol, TypeVar

from langchain_core.messages import AIMessage, AnyMessage, ToolCall, ToolMessage
from langgraph._internal._runnable import RunnableCallable
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field
from uipath.core.guardrails import DeterministicGuardrail
from uipath.platform.guardrails import BuiltInValidatorGuardrail, GuardrailScope

from uipath_langchain.agent.attachments.job_attachments import files_sent_key
from uipath_langchain.agent.exceptions import AgentRuntimeError
from uipath_langchain.agent.guardrails.guardrail_nodes import (
    AttachmentSource,
    _resolve_attachments,
)
from uipath_langchain.agent.guardrails.types import ExecutionStage
from uipath_langchain.agent.guardrails.utils import (
    _extract_tool_output_data,
    _extract_tools_args_from_message,
    _tool_call_field,
    current_tool_call_args,
    get_message_content,
    llm_payload,
)
from uipath_langchain.agent.messages.guardrail_payloads import (
    NO_TEXT_PLACEHOLDER,
    payload_text,
)
from uipath_langchain.agent.react.types import (
    AgentGraphState,
    AgentGuardrailsGraphState,
)
from uipath_langchain.agent.react.utils import (
    _create_state_model_with_input,
    extract_current_tool_call_index,
    find_latest_ai_message,
)
from uipath_langchain.agent.tools.utils import sanitize_tool_name
from uipath_langchain.guardrails.middlewares._grouping import (
    GUARDRAIL_STATE_KEY,
    register_guardrail_node,
)
from uipath_langchain.guardrails.middlewares._verdicts import _merge_output_actions

from ._actions import Guard, node_name
from ._builder import EVALUATION_LOGGER, ReactAgentGuardrails, ReactGuardrail
from .guardrails_subgraph import runs_at_stage

_check_logger = logging.getLogger(EVALUATION_LOGGER)


class CheckNode(Protocol):
    """A check node of a guard subgraph."""

    def __call__(self, state: AgentGuardrailsGraphState) -> Awaitable[Command[Any]]:
        """Evaluate and route to the next node or the first action node."""
        ...


class GuardGraphState(AgentGuardrailsGraphState):
    """The old guard subgraph state, with the verdicts saved for action nodes.

    The verdicts are keyed by check node; a ``None`` entry removes one. The key
    exists only inside a guard subgraph.
    """

    uipath_guardrail_output_actions: Annotated[
        dict[str, Any], _merge_output_actions
    ] = Field(default_factory=dict)


def guard_state(input_schema: type[BaseModel] | None) -> type[GuardGraphState]:
    """The state of a guard subgraph for an agent with ``input_schema``."""
    return _create_state_model_with_input(
        GuardGraphState, input_schema, model_name="CompleteGuardGraphState"
    )


@dataclass(frozen=True)
class _Reading:
    """What a check reads from the state: its text, and where its files are named."""

    payload: Callable[[AgentGuardrailsGraphState], str]
    files: AttachmentSource | None = None


def _llm_reading(stage: ExecutionStage) -> _Reading:
    def payload(state: AgentGuardrailsGraphState) -> str:
        found = llm_payload(state.messages, stage)
        return payload_text(found) if found else ""

    def tool_call_args(state: AgentGuardrailsGraphState) -> Any:
        if not state.messages:
            return None
        return _extract_tools_args_from_message(state.messages[-1])

    return _Reading(
        payload, tool_call_args if stage == ExecutionStage.POST_EXECUTION else None
    )


def _agent_input_text(state: AgentGuardrailsGraphState) -> str:
    if not state.messages:
        return ""
    return get_message_content(state.messages[-1])


def _agent_output_text(state: AgentGuardrailsGraphState) -> str:
    return str(state.inner_state.agent_result)


def _agent_result(state: AgentGuardrailsGraphState) -> Any:
    return state.inner_state.agent_result


def _tool_reading(tool_name: str, stage: ExecutionStage) -> _Reading:
    def call_args(state: AgentGuardrailsGraphState) -> dict[str, Any]:
        return current_tool_call_args(state.messages, tool_name, stage)

    def payload(state: AgentGuardrailsGraphState) -> str:
        if not state.messages:
            return ""
        if stage == ExecutionStage.PRE_EXECUTION:
            return json.dumps(call_args(state))
        return get_message_content(state.messages[-1])

    def tool_result(state: AgentGuardrailsGraphState) -> Any:
        if not state.messages or "ID" not in get_message_content(state.messages[-1]):
            return None
        return _extract_tool_output_data(state)

    return _Reading(
        payload, call_args if stage == ExecutionStage.PRE_EXECUTION else tool_result
    )


def current_tool_call(
    messages: list[AnyMessage], tool_name: str, stage: ExecutionStage
) -> tuple[ToolCall | None, AIMessage | None]:
    """The ``tool_name`` call a tool check is about, and the answer that made it.

    The call ``current_tool_call_args`` reads: before the tool runs, the first one
    without a ToolMessage; after, the one the last ToolMessage answers; else the
    first one by that name.
    """
    answer = find_latest_ai_message(messages) if messages else None
    if answer is None or not answer.tool_calls:
        return None, answer
    selected: ToolCall | None = None
    if stage == ExecutionStage.PRE_EXECUTION:
        try:
            index = extract_current_tool_call_index(messages, tool_name)
        except AgentRuntimeError:
            index = None
        if index is not None and index < len(answer.tool_calls):
            selected = answer.tool_calls[index]
    elif isinstance(messages[-1], ToolMessage):
        answered = messages[-1].tool_call_id
        selected = next(
            (
                call
                for call in answer.tool_calls
                if _tool_call_field(call, "id") == answered
                and _tool_call_field(call, "name") == tool_name
            ),
            None,
        )
    if selected is None:
        selected = next(
            (
                call
                for call in answer.tool_calls
                if _tool_call_field(call, "name") == tool_name
            ),
            None,
        )
    return selected, answer


def _rule_data(
    state: AgentGuardrailsGraphState, guard: Guard
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """A custom rule's data: the call's arguments before the tool, its output after.

    Returns:
        The payload, and the call's arguments when the payload is the output.
    """
    tool_name = guard.tool_name or ""
    call_args = current_tool_call_args(state.messages, tool_name, guard.stage)
    if guard.stage == ExecutionStage.PRE_EXECUTION:
        return call_args, None
    # The old node extracts the output twice, so its warning is logged twice.
    _extract_tool_output_data(state)
    return _extract_tool_output_data(state), call_args


def _check_node(
    guard: Guard,
    guardrail: BuiltInValidatorGuardrail | DeterministicGuardrail,
    reading: _Reading,
    success_node: str,
    failure_node: str,
) -> CheckNode:
    files_check = (
        files_sent_key(guard.check_node, guardrail)
        if guard.scope == GuardrailScope.LLM
        and guard.stage == ExecutionStage.PRE_EXECUTION
        else None
    )

    async def check(state: AgentGuardrailsGraphState) -> Command[Any]:
        payload: str | dict[str, Any]
        tool_args: dict[str, Any] | None = None
        attachments = None
        if isinstance(guardrail, DeterministicGuardrail):
            payload, tool_args = _rule_data(state, guard)
        else:
            payload = reading.payload(state)
            attachments = await _resolve_attachments(
                state, guardrail, reading.files, files_check
            )
            if guard.scope == GuardrailScope.LLM and not payload:
                if not attachments:
                    return Command(goto=success_node)
                payload = NO_TEXT_PLACEHOLDER
        call: ToolCall | None = None
        answer: AIMessage | None = None
        if guard.tool_name is not None:
            call, answer = current_tool_call(
                state.messages, guard.tool_name, guard.stage
            )
        result = await guard.stages.check(
            payload,
            scope=guard.scope,
            stage=guard.shared_stage,
            attachments=attachments,
            tool_args=tool_args,
            component=guard.tool_name,
            call_id=call["id"] if call else None,
        )
        read = (
            {files_check: [a.id.lower() for a in result.files_read]}
            if files_check and result.files_read
            else None
        )
        if result.verdict is None:
            update = {"inner_state": {"guardrail_files_sent": read}} if read else {}
            return Command(goto=success_node, update=update)
        verdict = dict(result.verdict)
        if guard.tool_name is not None:
            verdict["tool_call_id"] = call["id"] if call else None
            verdict["message_id"] = answer.id if answer else None
        failed: dict[str, Any] = {GUARDRAIL_STATE_KEY: {guard.check_node: verdict}}
        if read:
            failed["inner_state"] = {"guardrail_files_sent_pending": read}
        return Command(goto=failure_node, update=failed)

    async def node(state: AgentGuardrailsGraphState) -> Command[Any]:
        try:
            return await check(state)
        except Exception as exc:
            _check_logger.error(
                "Failed to evaluate guardrail '%s': %s", guardrail.name, exc
            )
            raise

    return node


def _at_stage(
    guardrails: Sequence[ReactGuardrail], stage: ExecutionStage
) -> list[ReactGuardrail]:
    """The guardrails whose validator runs at ``stage``, by the old rule."""
    return [g for g in guardrails if runs_at_stage(g.guardrail, stage)]


def _build_chain(
    subgraph: StateGraph[GuardGraphState],
    guardrails: Sequence[ReactGuardrail],
    scope: GuardrailScope,
    stage: ExecutionStage,
    next_node: str,
    guarded_node: str,
    reading: _Reading,
    tool_name: str | None = None,
) -> str:
    """Add the checks and actions of ``guardrails``, last first; return the first node.

    The same nodes and edges as ``_build_guardrail_node_chain``.
    """
    if not guardrails:
        return next_node
    react = guardrails[-1]
    guard = Guard(
        stages=react.stages,
        scope=scope,
        stage=stage,
        guarded_node=guarded_node,
        check_node=node_name(scope, stage, react.guardrail.name),
        tool_name=tool_name,
    )
    actions = list(react.action.nodes(guard))
    subgraph.add_node(
        guard.check_node,
        _check_node(guard, react.guardrail, reading, next_node, actions[0][0]),
    )
    register_guardrail_node(guard.check_node, scope, guard.shared_stage)
    for index, (action_name, action_node) in enumerate(actions):
        subgraph.add_node(action_name, action_node, input_schema=subgraph.state_schema)
        register_guardrail_node(action_name, scope, guard.shared_stage)
        if index > 0:
            subgraph.add_edge(actions[index - 1][0], action_name)
    subgraph.add_edge(actions[-1][0], next_node)
    return _build_chain(
        subgraph,
        guardrails[:-1],
        scope,
        stage,
        guard.check_node,
        guarded_node,
        reading,
        tool_name,
    )


def _guarded(
    inner: tuple[str, Any],
    guardrails: Sequence[ReactGuardrail],
    scope: GuardrailScope,
    stages: Sequence[ExecutionStage],
    reading: Callable[[ExecutionStage], _Reading],
    input_schema: type[BaseModel] | None,
    tool_name: str | None = None,
) -> Any:
    """``inner`` between its checks, as ``_create_guardrails_subgraph`` builds it."""
    inner_name, inner_node = inner
    subgraph = StateGraph(guard_state(input_schema))
    subgraph.add_node(inner_name, inner_node)
    pre, post = ExecutionStage.PRE_EXECUTION, ExecutionStage.POST_EXECUTION
    if pre in stages:
        first = _build_chain(
            subgraph,
            _at_stage(guardrails, pre),
            scope,
            pre,
            inner_name,
            inner_name,
            reading(pre),
            tool_name,
        )
        subgraph.add_edge(START, first)
    else:
        subgraph.add_edge(START, inner_name)
    if post in stages:
        first = _build_chain(
            subgraph,
            _at_stage(guardrails, post),
            scope,
            post,
            END,
            inner_name,
            reading(post),
            tool_name,
        )
        subgraph.add_edge(inner_name, first)
    else:
        subgraph.add_edge(inner_name, END)
    return subgraph.compile()


def _scoped(
    guardrails: ReactAgentGuardrails, scope: GuardrailScope
) -> list[ReactGuardrail]:
    """The Agent or LLM scope guardrails; custom rules never apply there."""
    return [
        g
        for g in guardrails.guardrails
        if g.guardrail.selector is not None
        and scope in g.guardrail.selector.scopes
        and not isinstance(g.guardrail, DeterministicGuardrail)
    ]


def guarded_init(
    init_node: tuple[str, Any],
    guardrails: ReactAgentGuardrails,
    input_schema: type[BaseModel] | None = None,
) -> Any:
    """The INIT node, followed by the Agent input checks."""
    applicable = _at_stage(
        _scoped(guardrails, GuardrailScope.AGENT), ExecutionStage.PRE_EXECUTION
    )
    if not applicable:
        return init_node[1]
    inner_name, inner_node = init_node
    subgraph = StateGraph(guard_state(input_schema))
    subgraph.add_node(inner_name, inner_node)
    subgraph.add_edge(START, inner_name)
    first = _build_chain(
        subgraph,
        applicable,
        GuardrailScope.AGENT,
        ExecutionStage.PRE_EXECUTION,
        END,
        inner_name,
        _Reading(_agent_input_text),
    )
    subgraph.add_edge(inner_name, first)
    return subgraph.compile()


def guarded_llm(
    llm_node: tuple[str, Any],
    guardrails: ReactAgentGuardrails,
    input_schema: type[BaseModel] | None = None,
) -> Any:
    """The LLM node between the LLM input and output checks."""
    applicable = _scoped(guardrails, GuardrailScope.LLM)
    if not applicable:
        return llm_node[1]
    return _guarded(
        llm_node,
        applicable,
        GuardrailScope.LLM,
        [ExecutionStage.PRE_EXECUTION, ExecutionStage.POST_EXECUTION],
        _llm_reading,
        input_schema,
    )


def guarded_tools(
    tool_nodes: Mapping[str, RunnableCallable],
    guardrails: ReactAgentGuardrails,
    input_schema: type[BaseModel] | None = None,
) -> dict[str, RunnableCallable]:
    """Each tool node between the Tool input and output checks naming it."""
    return {
        tool_name: _guarded_tool(tool_name, tool_node, guardrails, input_schema)
        for tool_name, tool_node in tool_nodes.items()
    }


def _guarded_tool(
    tool_name: str,
    tool_node: RunnableCallable,
    guardrails: ReactAgentGuardrails,
    input_schema: type[BaseModel] | None,
) -> Any:
    tool = getattr(tool_node, "tool", None)
    metadata = getattr(tool, "metadata", None) if tool is not None else None
    display_name = metadata.get("display_name") if isinstance(metadata, dict) else None
    selector_names = {tool_name}
    if display_name:
        selector_names.add(sanitize_tool_name(display_name))
    applicable = [
        g
        for g in guardrails.guardrails
        if g.guardrail.selector is not None
        and GuardrailScope.TOOL in g.guardrail.selector.scopes
        and g.guardrail.selector.match_names is not None
        and not selector_names.isdisjoint(g.guardrail.selector.match_names)
    ]
    if not applicable:
        return tool_node
    return _guarded(
        (tool_name, tool_node),
        applicable,
        GuardrailScope.TOOL,
        [ExecutionStage.PRE_EXECUTION, ExecutionStage.POST_EXECUTION],
        lambda stage: _tool_reading(tool_name, stage),
        input_schema,
        tool_name,
    )


def guarded_terminate(
    terminate_node: tuple[str, Any],
    guardrails: ReactAgentGuardrails,
    input_schema: type[BaseModel] | None = None,
) -> Any:
    """The TERMINATE node, followed by the Agent output checks."""
    node_name_, node_func = terminate_node

    def terminate_wrapper(state: Any) -> dict[str, Any]:
        result = node_func(state)
        return {"inner_state": {"agent_result": result}}

    applicable = _scoped(guardrails, GuardrailScope.AGENT)
    if not applicable:
        return terminate_node[1]

    subgraph = _guarded(
        (node_name_, terminate_wrapper),
        applicable,
        GuardrailScope.AGENT,
        [ExecutionStage.POST_EXECUTION],
        lambda _stage: _Reading(_agent_output_text, _agent_result),
        input_schema,
    )

    StateT = TypeVar("StateT", bound=AgentGraphState)

    async def run_terminate_subgraph(
        state: StateT,
    ) -> dict[str, Any]:
        result_state = await subgraph.ainvoke(state)
        return result_state["inner_state"].agent_result

    return run_terminate_subgraph
