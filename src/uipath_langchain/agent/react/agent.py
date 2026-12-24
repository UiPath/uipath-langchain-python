from functools import partial
from typing import Callable, Sequence, Type, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph._internal._runnable import RunnableCallable
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from pydantic import BaseModel
from uipath.platform.context_grounding import DeepRagContent
from uipath.platform.guardrails import BaseGuardrail, GuardrailScope
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.tools.client_side_tool import ClientSideToolInfo
from uipath_langchain.chat.hitl import IS_CONVERSATIONAL_CLIENT_SIDE_TOOL

from ...runtime._citations import cas_deep_rag_citation_wrapper
from ..attachments.output_files import (
    DEFAULT_MAX_OUTPUT_FILE_RETRIES,
    get_output_file_fields,
)
from ..exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    AgentStartupError,
    AgentStartupErrorCode,
    is_guardrail_error,
)
from ..exceptions.guardrail_block import get_guardrail_block
from ..guardrails.actions import GuardrailAction
from ..guardrails.agent_scope import CHAT_AGENT_SCOPE
from ..guardrails.unanswered_messages import leave_out_blocked_messages
from ..tools.internal_tools.create_file_tool import create_file_tool_name
from ..tools.structured_tool_with_output_type import StructuredToolWithOutputType
from .conversational_output_node import (
    create_conversational_output_node,
)
from .defer_control_tool_node import defer_control_tool_node
from .guardrails.guardrails_subgraph import (
    create_agent_init_guardrails_subgraph,
    create_agent_terminate_guardrails_subgraph,
    create_llm_guardrails_subgraph,
    create_tools_guardrails_subgraph,
)
from .init_node import (
    create_init_node,
)
from .llm_node import (
    create_llm_node,
)
from .memory_node import create_memory_recall_node
from .output_files_node import create_output_files_node
from .router import (
    create_route_agent,
)
from .router_conversational import create_route_agent_conversational
from .terminate_node import (
    create_terminate_node,
)
from .tools import create_flow_control_tools
from .types import (
    AgentGraphConfig,
    AgentGraphNode,
    AgentGraphState,
    MemoryConfig,
)
from .unknown_tool_node import unknown_tool_node
from .utils import (
    create_state_with_input,
    has_custom_conversational_output_fields,
)

InputT = TypeVar("InputT", bound=BaseModel)
OutputT = TypeVar("OutputT", bound=BaseModel)


def _chat_tool_error_message(tool: BaseTool) -> Callable[[Exception], str | None]:
    """A guarded chat's tool errors: a guardrail that blocks or fails ends the run,
    the rest go back."""

    def message(error: Exception) -> str | None:
        block = get_guardrail_block(error)
        if block is None and not is_guardrail_error(error):
            return str(error)
        if block is not None and block.scope == GuardrailScope.TOOL:
            block.display_name = (tool.metadata or {}).get("display_name")
        return None

    return message


def _refuse_user_confirmation(
    guardrails: Sequence[tuple[BaseGuardrail, GuardrailAction]] | None,
) -> None:
    for guardrail, action in guardrails or []:
        if action.asks_user:
            raise AgentStartupError(
                code=AgentStartupErrorCode.INVALID_GUARDRAIL_CONFIG,
                title="Unsupported guardrail action",
                detail=f"Guardrail '{guardrail.name}' uses User confirmation, which only works in conversational agents.",
                category=UiPathErrorCategory.USER,
            )


def _user_file_error_message(error: Exception) -> str | None:
    if (
        isinstance(error, AgentRuntimeError)
        and error.error_info.category == UiPathErrorCategory.USER
        and error.error_info.code
        in {
            AgentRuntimeError.full_code(AgentRuntimeErrorCode.FILE_ERROR),
            AgentRuntimeError.full_code(AgentRuntimeErrorCode.LLM_PROVIDER_BAD_REQUEST),
        }
    ):
        return f"{error.error_info.title}: {error.error_info.detail}"
    return None


def create_agent(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    messages: Sequence[SystemMessage | HumanMessage]
    | Callable[[InputT], Sequence[SystemMessage | HumanMessage]],
    *,
    input_schema: Type[InputT] | None = None,
    output_schema: Type[OutputT] | None = None,
    config: AgentGraphConfig | None = None,
    guardrails: Sequence[tuple[BaseGuardrail, GuardrailAction]] | None = None,
    memory: MemoryConfig | None = None,
) -> StateGraph[AgentGraphState, None, InputT, OutputT]:
    """Build agent graph with INIT -> AGENT (subgraph) <-> TOOLS loop, terminated by control flow tools.

    The AGENT node is a subgraph that runs:
    - before-agent guardrail middlewares
    - the LLM tool-executing node
    - after-agent guardrail middlewares

    Control flow tools (end_execution, raise_error) are auto-injected alongside regular tools.
    """
    from ..tools import create_tool_node, wrap_tools_with_error_handling
    from ..tools.tool_node import RETURN_FILE_ERRORS_TO_MODEL

    if config is None:
        config = AgentGraphConfig()
    if not config.is_conversational:
        _refuse_user_confirmation(guardrails)

    agent_tools = list(tools)
    output_file_fields = (
        get_output_file_fields(output_schema)
        if output_schema is not None
        and not config.is_conversational
        and config.output_files_enabled
        else []
    )
    flow_control_tools: list[BaseTool] = (
        [] if config.is_conversational else create_flow_control_tools(output_schema)
    )
    llm_tools: list[BaseTool] = [*agent_tools, *flow_control_tools]
    reserved_names = {AgentGraphNode.UNKNOWN_TOOL.value}
    if not config.is_conversational:
        reserved_names.add(AgentGraphNode.DEFER_CONTROL_TOOL.value)
    for tool in llm_tools:
        if tool.name not in reserved_names:
            continue
        raise AgentStartupError(
            code=AgentStartupErrorCode.INVALID_TOOL_CONFIG,
            title="Reserved tool name",
            detail=(
                f"A tool cannot be named '{tool.name}'. "
                "The name is reserved for an internal agent node."
            ),
            category=UiPathErrorCategory.USER,
        )

    # Derive client-side tool schemas from tools for input validation in the init node.
    conversational_client_side_tools: dict[str, ClientSideToolInfo] | None = None
    if config.is_conversational:
        conversational_client_side_tools = {}
        for t in agent_tools:
            meta = getattr(t, "metadata", None) or {}
            if meta.get(IS_CONVERSATIONAL_CLIENT_SIDE_TOOL):
                conversational_client_side_tools[t.name] = {
                    "input_schema": t.args_schema.model_json_schema()
                    if hasattr(t, "args_schema")
                    and t.args_schema
                    and hasattr(t.args_schema, "model_json_schema")
                    else None,
                    "output_schema": meta.get("output_schema"),
                }
        conversational_client_side_tools = conversational_client_side_tools or None

    init_node = create_init_node(
        messages,
        input_schema,
        config.is_conversational,
        conversational_client_side_tools,
    )

    tool_nodes = create_tool_node(agent_tools)

    # for conversational agents we transform deeprag's citation format into cas's
    if config.is_conversational:
        for node in tool_nodes.values():
            if isinstance(node.tool, StructuredToolWithOutputType) and issubclass(
                node.tool.output_type, DeepRagContent
            ):
                node.awrapper = cas_deep_rag_citation_wrapper

    chat_guardrails = config.is_conversational and config.conversational_guardrails
    if chat_guardrails:
        guardrails = [
            (guardrail, action.for_chat()) for guardrail, action in guardrails or []
        ]

    tool_nodes_with_guardrails = create_tools_guardrails_subgraph(
        tool_nodes,
        guardrails,
        input_schema=input_schema,
        recheck_edited_input=chat_guardrails,
    )

    agent_scope = CHAT_AGENT_SCOPE if chat_guardrails else None
    guarded_init_node = (
        leave_out_blocked_messages(init_node, guardrails)
        if chat_guardrails
        else init_node
    )

    processed_tool_nodes: dict[str, RunnableCallable] = dict(tool_nodes_with_guardrails)
    if chat_guardrails:
        for name, guarded_node in tool_nodes_with_guardrails.items():
            tool_nodes[name].guarded = guarded_node is not tool_nodes[name]
            processed_tool_nodes.update(
                wrap_tools_with_error_handling(
                    {name: guarded_node},
                    _chat_tool_error_message(tool_nodes[name].tool),
                )
            )
    elif config.is_conversational:
        processed_tool_nodes = wrap_tools_with_error_handling(
            tool_nodes_with_guardrails
        )
    else:
        file_error_nodes = {
            name: node
            for name, node in tool_nodes_with_guardrails.items()
            if (getattr(tool_nodes[name].tool, "metadata", None) or {}).get(
                RETURN_FILE_ERRORS_TO_MODEL
            )
        }
        processed_tool_nodes.update(
            wrap_tools_with_error_handling(file_error_nodes, _user_file_error_message)
        )

    with_conversational_output_node = (
        config.is_conversational
        and has_custom_conversational_output_fields(output_schema)
    )

    terminate_node = create_terminate_node(output_schema, config.is_conversational)

    CompleteAgentGraphState = create_state_with_input(
        input_schema if input_schema is not None else BaseModel
    )

    builder: StateGraph[AgentGraphState, None, InputT, OutputT] = StateGraph(
        CompleteAgentGraphState, input_schema=input_schema, output_schema=output_schema
    )
    init_with_guardrails_subgraph = create_agent_init_guardrails_subgraph(
        (AgentGraphNode.GUARDED_INIT, guarded_init_node),
        guardrails,
        input_schema=input_schema,
        io=agent_scope,
    )
    builder.add_node(AgentGraphNode.INIT, init_with_guardrails_subgraph)

    for tool_name, tool_node in processed_tool_nodes.items():
        builder.add_node(tool_name, tool_node)

    terminate_with_guardrails_subgraph = create_agent_terminate_guardrails_subgraph(
        (AgentGraphNode.GUARDED_TERMINATE, terminate_node),
        guardrails,
        input_schema=input_schema,
        io=agent_scope,
    )
    builder.add_node(AgentGraphNode.TERMINATE, terminate_with_guardrails_subgraph)

    if output_file_fields:
        builder.add_node(
            AgentGraphNode.VERIFY_OUTPUT_FILES,
            create_output_files_node(
                output_file_fields,
                DEFAULT_MAX_OUTPUT_FILE_RETRIES,
                create_file_tool_name(tools),
            ),
        )
    if with_conversational_output_node and output_schema is not None:
        builder.add_node(
            AgentGraphNode.GENERATE_CONVERSATIONAL_OUTPUT,
            create_conversational_output_node(model, output_schema),
        )
        builder.add_edge(
            AgentGraphNode.GENERATE_CONVERSATIONAL_OUTPUT,
            AgentGraphNode.TERMINATE,
        )

    if memory:
        memory_recall = create_memory_recall_node(
            memory, input_schema=input_schema, model=model
        )
        builder.add_node(AgentGraphNode.MEMORY_RECALL, memory_recall)
        builder.add_edge(START, AgentGraphNode.MEMORY_RECALL)
        builder.add_edge(AgentGraphNode.MEMORY_RECALL, AgentGraphNode.INIT)
    else:
        builder.add_edge(START, AgentGraphNode.INIT)

    llm_node = create_llm_node(
        model,
        llm_tools,
        input_schema=input_schema,
        is_conversational=config.is_conversational,
        llm_messages_limit=config.llm_messages_limit,
        tool_choice=config.tool_choice,
        parallel_tool_calls=config.parallel_tool_calls,
        strict_mode=config.strict_mode,
        prompt_caching=config.prompt_caching,
    )
    llm_with_guardrails_subgraph = create_llm_guardrails_subgraph(
        (AgentGraphNode.LLM, llm_node), guardrails, input_schema=input_schema
    )
    builder.add_node(AgentGraphNode.AGENT, llm_with_guardrails_subgraph)
    builder.add_edge(AgentGraphNode.INIT, AgentGraphNode.AGENT)

    llm_tool_names = [tool.name for tool in llm_tools]
    builder.add_node(
        AgentGraphNode.UNKNOWN_TOOL,
        partial(unknown_tool_node, tool_names=frozenset(llm_tool_names)),
    )

    tool_node_names = list(tool_nodes_with_guardrails.keys())

    if config.is_conversational:
        target_node_names: list[str] = [
            *tool_node_names,
            AgentGraphNode.UNKNOWN_TOOL,
            AgentGraphNode.TERMINATE,
        ]
        if with_conversational_output_node:
            target_node_names.append(AgentGraphNode.GENERATE_CONVERSATIONAL_OUTPUT)
        route_agent = create_route_agent_conversational(
            valid_targets=target_node_names,
            with_generate_output_node=with_conversational_output_node,
            tool_names=llm_tool_names,
        )
    else:
        builder.add_node(AgentGraphNode.DEFER_CONTROL_TOOL, defer_control_tool_node)
        target_node_names = [
            AgentGraphNode.AGENT,
            AgentGraphNode.DEFER_CONTROL_TOOL,
            *tool_node_names,
            AgentGraphNode.UNKNOWN_TOOL,
            AgentGraphNode.TERMINATE,
        ]
        if output_file_fields:
            target_node_names.append(AgentGraphNode.VERIFY_OUTPUT_FILES)
        route_agent = create_route_agent(
            valid_targets=target_node_names,
            verify_output_files=bool(output_file_fields),
            tool_names=llm_tool_names,
        )

    builder.add_conditional_edges(
        AgentGraphNode.AGENT,
        route_agent,
        target_node_names,
    )

    if config.is_conversational:
        target_node_names.append(AgentGraphNode.AGENT)

    if not config.is_conversational:
        builder.add_conditional_edges(
            AgentGraphNode.DEFER_CONTROL_TOOL, route_agent, target_node_names
        )

    for node_name in [*tool_node_names, AgentGraphNode.UNKNOWN_TOOL]:
        builder.add_conditional_edges(node_name, route_agent, target_node_names)
    builder.add_edge(AgentGraphNode.TERMINATE, END)

    return builder
