"""The second layer: one ontology's inner sub-graph, answering a fenced request.

The outer agent's tool call lands in :meth:`OntologyQuerySubgraph.answer`. On first use
the ontology is reached (``connect``, see :mod:`.connection`), loaded into its graph, each toolset builds its tools over it, the
prompt is assembled with each toolset's guidance, and ``main``'s ``OntologyGraph``
sub-graph is compiled with those tools. It runs until the model calls
``submit_answer`` (:mod:`.answer`), so the model checks its rows against the
user's question before it answers, and the rows handed on are the service's own.
Later calls reuse it.

The tools are code, not agents: the only models are the outer agent and this
sub-graph. New tools arrive as a toolset passed in ``toolsets``.
"""

import asyncio
import logging
from typing import Any, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph

from ..datafabric_tool.ontology.ontology_subgraph import OntologyGraph as SubGraph
from .answer import (
    SUBMIT_ANSWER,
    OntologyAnswer,
    RecordingClient,
    answer_from,
    start_statement_log,
    submit_answer_tool,
    with_result_ids,
)
from .connection import Connect
from .core import load_ontology_graph, ontology_context
from .handover import WITHHELD_ANSWER, fenced_request, marker_for
from .prompt import build_inner_prompt, ontology_message
from .subgraph_tools import default_toolsets
from .toolset import OntologyToolset, ToolContext

logger = logging.getLogger(__name__)

#: Tool calls one request may make before the sub-graph ends with what it has.
DEFAULT_MAX_TOOL_CALLS = 15

NO_ANSWER = "Unable to generate an answer from the available data."


class OntologyQuerySubgraph:
    """Loads one ontology once and answers requests over it with the inner sub-graph."""

    def __init__(
        self,
        llm: BaseChatModel,
        connect: Connect,
        *,
        resource_description: str = "",
        base_system_prompt: str = "",
        toolsets: Sequence[OntologyToolset] | None = None,
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    ) -> None:
        self._llm = llm
        self._connect = connect
        self._resource_description = resource_description
        self._base_system_prompt = base_system_prompt
        self._toolsets = list(default_toolsets() if toolsets is None else toolsets)
        self._max_tool_calls = max_tool_calls
        self._marker = ""
        self._compiled: CompiledStateGraph[Any] | None = None
        self._lock = asyncio.Lock()
        self.system_prompt = ""
        self.ontology_message = ""

    async def answer(self, agent_request: str, user_question: str | None = None) -> str:
        """Answer the outer agent's request, held to the user's own question."""
        return (await self.submitted(agent_request, user_question)).render()

    async def submitted(
        self, agent_request: str, user_question: str | None = None
    ) -> OntologyAnswer:
        """The answer the sub-graph submitted, with its statement's recorded rows."""
        graph = await self._ensure_graph()
        log = start_statement_log()
        state = await graph.ainvoke(
            {
                "messages": [
                    HumanMessage(fenced_request(user_question, agent_request)),
                ]
            },
            # A model step and a tool step per call, the reminder, and the end.
            {"recursion_limit": 2 * self._max_tool_calls + 6},
        )
        answer = answer_from(state.get("messages") or [], log, NO_ANSWER)
        if self._marker in answer.render() or self._marker in str(answer.structured()):
            logger.warning("Ontology tool answer repeated its system prompt; withheld.")
            return OntologyAnswer("cannot_answer", WITHHELD_ANSWER)
        return answer

    async def _ensure_graph(self) -> CompiledStateGraph[Any]:
        # Parallel tool calls from the outer agent can arrive before the first build ends.
        if self._compiled is not None:
            return self._compiled
        async with self._lock:
            if self._compiled is None:
                self._compiled = await self._build()
            return self._compiled

    async def _build(self) -> CompiledStateGraph[Any]:
        connection = await self._connect()
        self._marker = marker_for(connection.ontology_id)
        graph = await load_ontology_graph(
            connection.graph_source, connection.ontology_id, connection.label
        )
        context = ToolContext(
            graph,
            RecordingClient(connection.client),
            connection.ontology_id,
            connection.label,
        )
        tools = [
            with_result_ids(tool) for ts in self._toolsets for tool in ts.tools(context)
        ]
        tools.append(submit_answer_tool())
        overview = ontology_context(graph)
        self.ontology_message = ontology_message(overview.text, connection.description)
        self.system_prompt = build_inner_prompt(
            label=connection.label,
            marker=self._marker,
            resource_description=self._resource_description,
            base_system_prompt=self._base_system_prompt,
            tool_guidance=[ts.guidance() for ts in self._toolsets],
        )
        # The definition goes last, fenced as data: it then caches with the
        # rules, which a message of its own would not (the cache breakpoints are
        # the system message and the last message).
        self.system_prompt += "\n\n" + self.ontology_message
        logger.info(
            "Ontology %s loaded: %d objects, %d links, %d tools; prompt ~%d tokens%s",
            connection.ontology_id,
            len(graph.objects),
            len(graph.links),
            len(tools),
            len(self.system_prompt) // 4,
            " (focused)" if overview.is_focused else "",
        )
        return SubGraph.create(
            self._llm,
            self.system_prompt,
            max_iterations=self._max_tool_calls,
            tools=tools,
            stop_at_first_rows=False,
            finish_tool=SUBMIT_ANSWER,
        )
