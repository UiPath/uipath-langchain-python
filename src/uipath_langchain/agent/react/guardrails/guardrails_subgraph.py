from functools import partial
from typing import Any, Callable, Mapping, Protocol, Sequence, TypeVar

from langgraph._internal._runnable import RunnableCallable
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.types import Command, Overwrite
from pydantic import BaseModel
from uipath.core.guardrails import DeterministicGuardrail
from uipath.platform.guardrails import (
    BaseGuardrail,
    GuardrailScope,
    GuardrailTerminationMode,
)

from uipath_langchain.agent.guardrails.actions.base_action import (
    GuardrailAction,
    GuardrailActionNode,
    GuardrailActionNodes,
)
from uipath_langchain.agent.guardrails.agent_scope import AgentScopeIO
from uipath_langchain.agent.guardrails.guardrail_nodes import (
    create_agent_init_guardrail_node,
    create_agent_terminate_guardrail_node,
    create_llm_guardrail_node,
    create_tool_guardrail_node,
    end_run_on_policy_block,
    route_failed_check_to_action,
)
from uipath_langchain.agent.guardrails.stages import (
    VALIDATOR_ALLOWED_STAGES,
    runs_at_stage,
)
from uipath_langchain.agent.guardrails.types import (
    ExecutionStage,
    GuardrailEnforcementContext,
)
from uipath_langchain.agent.react.types import (
    AgentGraphState,
    AgentGuardrailsGraphState,
)
from uipath_langchain.agent.react.utils import create_guardrails_state_with_input
from uipath_langchain.agent.tools.utils import sanitize_tool_name
from uipath_langchain.chat.hitl import IS_CONVERSATIONAL_CLIENT_SIDE_TOOL


class GuardrailNodeFactory(Protocol):
    """Builds a guardrail evaluation node routing to ``success_node`` or ``failure_node``."""

    def __call__(
        self,
        guardrail: BaseGuardrail,
        execution_stage: ExecutionStage,
        success_node: str,
        failure_node: str,
        *,
        termination_mode: GuardrailTerminationMode | None = None,
        enforcement_context: GuardrailEnforcementContext | None = None,
    ) -> GuardrailActionNode: ...


_VALIDATOR_ALLOWED_STAGES = VALIDATOR_ALLOWED_STAGES

ConfirmCall = Callable[[Any], dict[str, Any] | None]
"""Asks the user about a tool call; the state update with the answer, if it asked."""


def _filter_guardrails_by_stage(
    guardrails: Sequence[tuple[BaseGuardrail, GuardrailAction]] | None,
    stage: ExecutionStage,
) -> list[tuple[BaseGuardrail, GuardrailAction]]:
    """Filter guardrails that apply to a specific execution stage."""
    return [
        (guardrail, action)
        for guardrail, action in guardrails or []
        if runs_at_stage(guardrail, stage)
    ]


def _create_guardrails_subgraph(
    main_inner_node: tuple[str, Any],
    guardrails: Sequence[tuple[BaseGuardrail, GuardrailAction]] | None,
    scope: GuardrailScope,
    execution_stages: Sequence[ExecutionStage],
    node_factory: GuardrailNodeFactory = create_llm_guardrail_node,
    input_schema: type[BaseModel] | None = None,
    confirm: ConfirmCall | None = None,
):
    """Build a subgraph that enforces guardrails around an inner node.

    The constructed graph conditionally includes pre- and/or post-execution guardrail
    chains based on ``execution_stages``:
    - If ``ExecutionStage.PRE_EXECUTION`` is included, the graph links
      START -> first pre-guardrail node -> ... -> inner.
      Otherwise, it directly links START -> inner.
    - If ``ExecutionStage.POST_EXECUTION`` is included, the graph links
      inner -> first post-guardrail node -> ... -> END.
      Otherwise, it directly links inner -> END.
    - With ``confirm``, the user is asked between the pre-execution guardrails and
      the inner node, and an input they edited goes through those guardrails again.

    No static edges are added between guardrail nodes; each evaluation node routes
    dynamically to its configured success/failure targets. Failure nodes are added
    but not chained; they are expected to route via Command to the provided next node.
    """
    inner_name, inner_node = main_inner_node

    subgraph = StateGraph(create_guardrails_state_with_input(input_schema))

    subgraph.add_node(inner_name, inner_node)

    # Add pre execution guardrail nodes
    if ExecutionStage.PRE_EXECUTION in execution_stages:
        pre_guardrails = _filter_guardrails_by_stage(
            guardrails, ExecutionStage.PRE_EXECUTION
        )
        checked_name = inner_name
        if confirm is not None and pre_guardrails:
            checked_name = f"{inner_name}_confirmation"
        first_pre_exec_guardrail_node = _build_guardrail_node_chain(
            subgraph,
            pre_guardrails,
            scope,
            ExecutionStage.PRE_EXECUTION,
            node_factory,
            checked_name,
            inner_name,
        )
        if confirm is not None and checked_name != inner_name:
            subgraph.add_node(
                checked_name,
                _create_confirmation_node(
                    confirm, inner_name, first_pre_exec_guardrail_node
                ),
            )
        subgraph.add_edge(START, first_pre_exec_guardrail_node)
    else:
        subgraph.add_edge(START, inner_name)

    # Add post execution guardrail nodes
    if ExecutionStage.POST_EXECUTION in execution_stages:
        post_guardrails = _filter_guardrails_by_stage(
            guardrails, ExecutionStage.POST_EXECUTION
        )
        first_post_exec_guardrail_node = _build_guardrail_node_chain(
            subgraph,
            post_guardrails,
            scope,
            ExecutionStage.POST_EXECUTION,
            node_factory,
            END,
            inner_name,
        )
        subgraph.add_edge(inner_name, first_post_exec_guardrail_node)
    else:
        subgraph.add_edge(inner_name, END)

    return subgraph.compile()


def _create_confirmation_node(
    confirm: ConfirmCall, inner_name: str, first_check: str
) -> Any:
    def node(state: AgentGuardrailsGraphState) -> Command[Any]:
        update = confirm(state) or {}
        edited = "messages" in update
        return Command(goto=first_check if edited else inner_name, update=update)

    return node


def _build_guardrail_node_chain(
    subgraph: StateGraph[AgentGuardrailsGraphState],
    guardrails: Sequence[tuple[BaseGuardrail, GuardrailAction]] | None,
    scope: GuardrailScope,
    execution_stage: ExecutionStage,
    node_factory: GuardrailNodeFactory,
    next_node: str,
    guarded_node_name: str,
) -> str:
    """Recursively build a chain of guardrail nodes in reverse order.

    This function processes guardrails from last to first, creating a chain where:
    - Each guardrail node evaluates the guardrail condition
    - On success, it routes to the next guardrail node (or the final next_node)
    - On failure, it routes to a failure node that either throws an error or continues to next_node

    Args:
        subgraph: The StateGraph to add nodes and edges to.
        guardrails: Sequence of (guardrail, action) tuples to process. Processed in reverse.
        scope: The scope of the guardrails (LLM, AGENT, or TOOL).
        execution_stage: Whether this is "PreExecution" or "PostExecution" guardrails.
        node_factory: Factory function to create guardrail evaluation nodes.
        next_node: The node name to route to after all guardrails pass.

    Returns:
        The name of the first guardrail node in the chain (or next_node if no guardrails).
    """
    # Base case: no guardrails to process, return the next node directly
    if not guardrails:
        return next_node

    guardrail, action = guardrails[-1]
    remaining_guardrails = guardrails[:-1]

    action_nodes: GuardrailActionNodes = action.action_node(
        guardrail=guardrail,
        scope=scope,
        execution_stage=execution_stage,
        guarded_component_name=guarded_node_name,
    )

    # Normalize to a list: single tuple → list of one tuple
    if isinstance(action_nodes, tuple):
        action_nodes = [action_nodes]

    # The first node is where the guardrail-eval routes on failure;
    # the last node gets the outgoing edge to ``next_node``.
    first_fail_node_name = action_nodes[0][0]
    last_fail_node_name = action_nodes[-1][0]

    # Create the guardrail evaluation node.
    guardrail_node_name, guardrail_node = node_factory(
        guardrail,
        execution_stage,
        next_node,
        first_fail_node_name,
        termination_mode=action.termination_mode,
        enforcement_context=GuardrailEnforcementContext(
            scope=scope,
            execution_stage=execution_stage,
            action_type=action.action_type,
        ),
    )
    if action.guards_chat:
        guardrail_node = end_run_on_policy_block(guardrail_node)
    if action.handles_failed_check:
        guardrail_node = route_failed_check_to_action(
            guardrail_node, next_node, first_fail_node_name
        )

    guardrail_node_metadata = getattr(guardrail_node, "__metadata__", None) or {}
    guardrail_node_metadata = {
        **guardrail_node_metadata,
        "action_type": action.action_type,
        "node_type": "guardrail_evaluation",
    }

    subgraph.add_node(
        guardrail_node_name, guardrail_node, metadata={**guardrail_node_metadata}
    )

    # Add all action nodes and chain them together
    for i, (fail_node_name, fail_node) in enumerate(action_nodes):
        fail_node_metadata = getattr(fail_node, "__metadata__", None) or {}
        fail_node_metadata = {
            **fail_node_metadata,
            "action_type": action.action_type,
            "node_type": "guardrail_action",
            "tool_type": guardrail_node_metadata.get("tool_type"),
        }
        subgraph.add_node(fail_node_name, fail_node, metadata={**fail_node_metadata})
        # Chain consecutive action nodes: node[i] → node[i+1]
        if i > 0:
            prev_name = action_nodes[i - 1][0]
            subgraph.add_edge(prev_name, fail_node_name)

    # Last action node routes to the next guardrail / inner node
    subgraph.add_edge(last_fail_node_name, next_node)

    previous_node_name = _build_guardrail_node_chain(
        subgraph,
        remaining_guardrails,
        scope,
        execution_stage,
        node_factory,
        guardrail_node_name,
        guarded_node_name,
    )

    return previous_node_name


def create_llm_guardrails_subgraph(
    llm_node: tuple[str, Any],
    guardrails: Sequence[tuple[BaseGuardrail, GuardrailAction]] | None,
    input_schema: type[BaseModel] | None = None,
):
    """Create a guarded LLM node.

    Args:
        llm_node: Tuple of (node_name, node_callable) for the LLM node.
        guardrails: Optional sequence of (guardrail, action) tuples.
        input_schema: Optional input schema to include in state.

    Returns:
        Either the original node callable (if no applicable guardrails) or a compiled
        LangGraph subgraph that enforces the configured guardrails.
    """
    applicable_guardrails = [
        (guardrail, _)
        for (guardrail, _) in (guardrails or [])
        if guardrail.selector is not None
        and GuardrailScope.LLM in guardrail.selector.scopes
        and not isinstance(guardrail, DeterministicGuardrail)
    ]
    if applicable_guardrails is None or len(applicable_guardrails) == 0:
        return llm_node[1]

    return _create_guardrails_subgraph(
        main_inner_node=llm_node,
        guardrails=applicable_guardrails,
        scope=GuardrailScope.LLM,
        execution_stages=[ExecutionStage.PRE_EXECUTION, ExecutionStage.POST_EXECUTION],
        node_factory=create_llm_guardrail_node,
        input_schema=input_schema,
    )


def _tool_metadata(tool_node: RunnableCallable) -> dict[str, Any] | None:
    """A UiPathToolNode's underlying tool metadata, when it carries any."""
    tool = getattr(tool_node, "tool", None)
    metadata = getattr(tool, "metadata", None) if tool is not None else None
    return metadata if isinstance(metadata, dict) else None


def _extract_tool_type(tool_node: RunnableCallable) -> str | None:
    """Extract tool_type from a UiPathToolNode's underlying tool metadata.

    Args:
        tool_node: A RunnableCallable, potentially a UiPathToolNode with tool metadata.

    Returns:
        The tool_type string if available, otherwise None.
    """
    metadata = _tool_metadata(tool_node)
    return metadata.get("tool_type") if metadata else None


def create_tools_guardrails_subgraph(
    tool_nodes: Mapping[str, RunnableCallable],
    guardrails: Sequence[tuple[BaseGuardrail, GuardrailAction]] | None,
    input_schema: type[BaseModel] | None = None,
    recheck_edited_input: bool = False,
) -> dict[str, RunnableCallable]:
    """Create tool nodes with guardrails applied.
    Args:
        tool_nodes: Mapping of tool name to a LangGraph `ToolNode`.
        guardrails: Optional sequence of (guardrail, action) tuples.
        input_schema: Optional input schema to include in state.
        recheck_edited_input: Whether an input the user edits while confirming the
            call goes through the input guardrails again. A guardrail's action can
            only have the user asked with this on.

    Returns:
        A mapping of tool name to either the original `ToolNode` or a compiled subgraph
        that enforces the matching tool guardrails.
    """
    from uipath_langchain.agent.tools.tool_node import UiPathToolNode

    result: dict[str, RunnableCallable] = {}
    for tool_name, tool_node in tool_nodes.items():
        metadata = _tool_metadata(tool_node)
        display_name = metadata.get("display_name") if metadata else None
        checks = _tool_guardrails(guardrails, tool_name, display_name)
        if metadata and metadata.get(IS_CONVERSATIONAL_CLIENT_SIDE_TOOL):
            checks = [(check, action.without_asking()) for check, action in checks]
        confirm = None
        if (
            recheck_edited_input
            and isinstance(tool_node, UiPathToolNode)
            and (
                tool_node.requires_confirmation
                or any(action.asks_user for _, action in checks)
            )
        ):
            confirm = tool_node.confirm
        subgraph = create_tool_guardrails_subgraph(
            (tool_name, tool_node),
            checks,
            input_schema=input_schema,
            tool_type=metadata.get("tool_type") if metadata else None,
            display_name=display_name,
            confirm=confirm,
        )
        result[tool_name] = subgraph

    return result


def _agent_scope_guardrails(
    guardrails: Sequence[tuple[BaseGuardrail, GuardrailAction]] | None,
) -> list[tuple[BaseGuardrail, GuardrailAction]]:
    """The guardrails that check the agent."""
    return [
        (guardrail, action)
        for (guardrail, action) in (guardrails or [])
        if guardrail.selector is not None
        and GuardrailScope.AGENT in guardrail.selector.scopes
        and not isinstance(guardrail, DeterministicGuardrail)
    ]


def create_agent_init_guardrails_subgraph(
    init_node: tuple[str, Any],
    guardrails: Sequence[tuple[BaseGuardrail, GuardrailAction]] | None,
    input_schema: type[BaseModel] | None = None,
    io: AgentScopeIO | None = None,
) -> Any:
    """Create a subgraph for the INIT node and apply AGENT guardrails after INIT.

    This subgraph intentionally **runs the INIT node first** (so it can seed/normalize
    the agent state), and then evaluates guardrails as **PRE_EXECUTION**. This lets
    guardrails intended to run "before agent execution" validate the post-init state.

    Args:
        init_node: Tuple of (node_name, node_callable) for the INIT node.
        guardrails: Optional sequence of (guardrail, action) tuples.
        input_schema: Optional input schema to include in state.
        io: What the checks read, for a chat; the last message without.
            A chat's INIT replaces the whole conversation, so the subgraph is run
            by a node that hands that replacement on to the parent graph.

    Returns:
        Either the original node callable (if no applicable guardrails) or a compiled
        LangGraph subgraph that runs INIT then enforces PRE_EXECUTION AGENT guardrails.
    """
    applicable_guardrails = _filter_guardrails_by_stage(
        _agent_scope_guardrails(guardrails), ExecutionStage.PRE_EXECUTION
    )
    if applicable_guardrails is None or len(applicable_guardrails) == 0:
        return init_node[1]

    inner_name, inner_node = init_node
    subgraph = StateGraph(create_guardrails_state_with_input(input_schema))
    subgraph.add_node(inner_name, inner_node)
    subgraph.add_edge(START, inner_name)

    first_guardrail_node = _build_guardrail_node_chain(
        subgraph=subgraph,
        guardrails=applicable_guardrails,
        scope=GuardrailScope.AGENT,
        execution_stage=ExecutionStage.PRE_EXECUTION,
        node_factory=(
            create_agent_init_guardrail_node
            if io is None
            else partial(create_agent_init_guardrail_node, io=io)
        ),
        next_node=END,
        guarded_node_name=inner_name,
    )
    subgraph.add_edge(inner_name, first_guardrail_node)
    compiled = subgraph.compile()
    if io is None:
        return compiled

    async def run_init_subgraph(state: Any) -> dict[str, Any]:
        result_state = await compiled.ainvoke(state)
        return {
            "messages": Overwrite(result_state["messages"]),
            "inner_state": result_state["inner_state"],
        }

    return run_init_subgraph


def create_agent_terminate_guardrails_subgraph(
    terminate_node: tuple[str, Any],
    guardrails: Sequence[tuple[BaseGuardrail, GuardrailAction]] | None,
    input_schema: type[BaseModel] | None = None,
    io: AgentScopeIO | None = None,
):
    """Create a subgraph for TERMINATE node that applies guardrails on the agent result.

    With ``io``, for a chat, the checks run before TERMINATE and read the reply
    in the messages.
    """
    node_name, node_func = terminate_node

    def terminate_wrapper(state: Any) -> dict[str, Any]:
        # Call original terminate node
        result = node_func(state)
        return {"inner_state": {"agent_result": result}}

    applicable_guardrails = _agent_scope_guardrails(guardrails)
    if applicable_guardrails is None or len(applicable_guardrails) == 0:
        return terminate_node[1]

    if io is None:
        subgraph = _create_guardrails_subgraph(
            main_inner_node=(node_name, terminate_wrapper),
            guardrails=applicable_guardrails,
            scope=GuardrailScope.AGENT,
            execution_stages=[ExecutionStage.POST_EXECUTION],
            node_factory=create_agent_terminate_guardrail_node,
            input_schema=input_schema,
        )
    else:
        builder = StateGraph(create_guardrails_state_with_input(input_schema))
        builder.add_node(node_name, terminate_wrapper)
        first_guardrail_node = _build_guardrail_node_chain(
            subgraph=builder,
            guardrails=_filter_guardrails_by_stage(
                applicable_guardrails, ExecutionStage.POST_EXECUTION
            ),
            scope=GuardrailScope.AGENT,
            execution_stage=ExecutionStage.POST_EXECUTION,
            node_factory=partial(create_agent_terminate_guardrail_node, io=io),
            next_node=node_name,
            guarded_node_name=node_name,
        )
        builder.add_edge(START, first_guardrail_node)
        builder.add_edge(node_name, END)
        subgraph = builder.compile()

    StateT = TypeVar("StateT", bound=AgentGraphState)

    async def run_terminate_subgraph(
        state: StateT,
    ) -> dict[str, Any]:
        result_state = await subgraph.ainvoke(state)
        return result_state["inner_state"].agent_result

    return run_terminate_subgraph


def _tool_guardrails(
    guardrails: Sequence[tuple[BaseGuardrail, GuardrailAction]] | None,
    tool_name: str,
    display_name: str | None,
) -> list[tuple[BaseGuardrail, GuardrailAction]]:
    """The guardrails that check the tool."""
    # Tool-scope selectors are sanitized before they reach here
    # (_sanitize_selector_tool_names), so the display name is normalized the same
    # way before being matched against them.
    selector_names = {tool_name}
    if display_name:
        selector_names.add(sanitize_tool_name(display_name))
    return [
        (guardrail, action)
        for (guardrail, action) in (guardrails or [])
        if guardrail.selector is not None
        and GuardrailScope.TOOL in guardrail.selector.scopes
        and guardrail.selector.match_names is not None
        and not selector_names.isdisjoint(guardrail.selector.match_names)
    ]


def create_tool_guardrails_subgraph(
    tool_node: tuple[str, Any],
    guardrails: Sequence[tuple[BaseGuardrail, GuardrailAction]] | None,
    input_schema: type[BaseModel] | None = None,
    tool_type: str | None = None,
    display_name: str | None = None,
    confirm: ConfirmCall | None = None,
):
    """Create a guarded tool node.

    Args:
        tool_node: Tuple of (tool_name, tool_node_callable).
        guardrails: Optional sequence of (guardrail, action) tuples.
        input_schema: Optional input schema to include in state.
        tool_type: Optional type of the tool (e.g., "process", "escalation", "mcp").
        display_name: The tool's own name, where it differs from the node key. A
            selector naming an MCP tool holds that name sanitized, not the qualified
            key, and ``guardrails_factory`` accepts it when validating the same
            selector.
        confirm: Asks the user about the call before the tool runs, when an input
            they edit has to be checked again.

    Returns:
        Either the original tool node callable (if no matching guardrails) or a compiled
        LangGraph subgraph that enforces the matching tool guardrails.
    """
    tool_name, _ = tool_node
    applicable_guardrails = _tool_guardrails(guardrails, tool_name, display_name)
    if not applicable_guardrails:
        return tool_node[1]

    return _create_guardrails_subgraph(
        main_inner_node=tool_node,
        guardrails=applicable_guardrails,
        scope=GuardrailScope.TOOL,
        execution_stages=[ExecutionStage.PRE_EXECUTION, ExecutionStage.POST_EXECUTION],
        node_factory=partial(
            create_tool_guardrail_node, tool_name=tool_name, tool_type=tool_type
        ),
        input_schema=input_schema,
        confirm=confirm,
    )
