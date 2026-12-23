"""The first layer's view: the one tool the outer agent calls, for low-code and coded agents.

The outer agent sends a request in its own words. The user's own words come from
the agent's state, not from the model: UiPath's tool node hands a tool's wrapper
the state (``set_tool_wrappers``, as the context tools use it), the wrapper puts
the user's last message in a context variable and invokes the tool as usual, so
tracing and callbacks see an ordinary tool call. The context variable is local
to the call's task, so parallel calls never see each other's question. Run
outside UiPath's tool node (a plain LangGraph agent), the tool answers from the
request alone.

The tool answers in the standard two parts: the checked answer and its table as
the message the outer model reads, and the same answer as data in the tool
message's ``artifact`` (see :mod:`.answer`), for the agent's code and its output.

Low-code: a ``datafabricontology`` context uses this tool when the flag
:data:`ONTOLOGY_GRAPH_TOOLS_FF` is on, and ``main``'s tool otherwise. Coded:
:func:`create_ontology_query_tool`, no flag.
"""

from contextvars import ContextVar
from typing import Any, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage
from langchain_core.messages.tool import ToolCall
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field
from uipath.agent.models.agent import AgentContextResourceConfig

from ..base_uipath_structured_tool import BaseUiPathStructuredTool
from ..datafabric_tool.datafabric_tool import BASE_SYSTEM_PROMPT
from ..tool_node import ToolWrapperMixin
from .connection import Connect, OntologyConnection, connect_with_sdk
from .handover import latest_user_question
from .query_subgraph import OntologyQuerySubgraph
from .toolset import OntologyToolset

#: Turns the low-code ontology context over to these tools; off leaves ``main``'s.
ONTOLOGY_GRAPH_TOOLS_FF = "DataFabricOntologyGraphTools"

_USER_QUESTION: ContextVar[str | None] = ContextVar(
    "ontology_user_question", default=None
)


class OntologyRequestInput(BaseModel):
    """What the outer agent asks of the ontology."""

    request: str = Field(
        description=(
            "What you need from this ontology's data, in plain words: the values, "
            "the conditions and the number of rows. The user's own question is "
            "passed to the tool as well, so do not add to it what they did not ask."
        )
    )


class _ConversationState(BaseModel):
    """The slice of the outer agent's state the wrapper reads."""

    messages: list[AnyMessage] = []


class OntologyQueryTool(BaseUiPathStructuredTool, ToolWrapperMixin):
    """The outer agent's ontology tool; its wrapper reads the user's question."""


def build_ontology_query_tool(
    query: OntologyQuerySubgraph, *, name: str, description: str
) -> BaseTool:
    """The outer tool over ``query``, with the user's words passed from the agent's state."""

    async def ask(request: str) -> tuple[str, dict[str, Any]]:
        answer = await query.submitted(request, _USER_QUESTION.get())
        return answer.render(), answer.structured()

    tool = OntologyQueryTool(
        name=name,
        description=description,
        args_schema=OntologyRequestInput,
        coroutine=ask,
        response_format="content_and_artifact",
        metadata={"tool_type": "ontology_graph"},
    )

    async def with_user_question(
        tool: BaseTool, call: ToolCall, state: _ConversationState
    ) -> Any:
        token = _USER_QUESTION.set(latest_user_question(state.messages))
        try:
            return await tool.ainvoke(call)
        finally:
            _USER_QUESTION.reset(token)

    tool.set_tool_wrappers(awrapper=with_user_question)
    return tool


def create_ontology_query_tool(
    *,
    llm: BaseChatModel,
    name: str,
    description: str,
    ontology_id: str,
    base_system_prompt: str = "",
    toolsets: Sequence[OntologyToolset] | None = None,
    connect: Connect | None = None,
) -> BaseTool:
    """The ontology tool for a coded agent.

    The ontology is reached and checked on the first call; an unknown id or an
    ontology not deployed fails that call, not the agent's start. Pass the agent's
    own system prompt so its instructions reach the query sub-graph too, and extra
    ``toolsets`` to add tools to the query sub-graph.
    """
    query = OntologyQuerySubgraph(
        llm,
        connect or _sdk_connect(ontology_id),
        resource_description=description,
        base_system_prompt=base_system_prompt,
        toolsets=toolsets,
    )
    return build_ontology_query_tool(query, name=name, description=description)


def create_ontology_graph_context_tool(
    resource: AgentContextResourceConfig,
    llm: BaseChatModel,
    tool_name: str,
    agent_config: dict[str, str] | None = None,
) -> BaseTool:
    """The ontology tool for a low-code ``datafabricontology`` context (one ontology)."""
    first = next(iter(resource.ontology_set or []), None)
    ontology_name = (first.name if first else None) or resource.name
    query = OntologyQuerySubgraph(
        llm,
        _sdk_connect(getattr(first, "id", None) if first else None),
        resource_description=resource.description or "",
        base_system_prompt=(agent_config or {}).get(BASE_SYSTEM_PROMPT, ""),
    )
    return build_ontology_query_tool(
        query,
        name=tool_name,
        description=(
            f"Answer questions about the business data described by the ontology "
            f"'{ontology_name}'. Say what you need in plain words; the tool reads "
            "the ontology, queries the data and answers."
        ),
    )


def _sdk_connect(ontology_id: str | None) -> Connect:
    async def connect() -> OntologyConnection:
        from uipath.platform import UiPath

        return await connect_with_sdk(UiPath(), ontology_id)

    return connect
