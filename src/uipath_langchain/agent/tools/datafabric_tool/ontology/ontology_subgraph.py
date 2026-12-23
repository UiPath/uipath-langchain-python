"""Inner LangGraph sub-graph for the ontology tool.

A self-contained ReAct loop that turns a natural-language question into SQL over
the ontology's business objects, runs it through the ``execute_sql`` tool bound to
the Ontology service, retries on a rejected statement and short-circuits straight
to END on a successful execution so the outer agent receives the raw rows.

It also runs a set of tools (``tools=``), each called by name, and with
``stop_at_first_rows=False`` it runs until the model answers in text, so the
model can check the rows against the question before it answers. Both are off by
default: a caller that passes only ``execute_sql_tool`` gets the loop above.
With ``finish_tool`` named, the sub-graph ends once that tool accepts the
model's call, whose arguments are then the answer; a call it refuses goes back to
the model like any refused tool call. A model that answers in text instead is
reminded once to call it.

The sub-graph is prompt-agnostic: the caller passes the ready system prompt (see
:mod:`ontology_service_prompt`) and the ``execute_sql`` tool (see
:mod:`ontology_service_sql`). It shares nothing with the entity-set tool's
``datafabric_subgraph`` beyond the pattern.
"""

import asyncio
import logging
from typing import Annotated, Any, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class OntologySubgraphState(BaseModel):
    """State for the inner ontology ReAct sub-graph."""

    messages: Annotated[list[AnyMessage], add_messages] = []
    iteration_count: int = 0
    last_tool_success: bool = False
    finished: bool = False
    reminded: bool = False


class OntologyGraph:
    """Inner ReAct sub-graph: the model writes SQL, ``execute_sql`` runs it.

    Each graph node is a method. The graph is compiled during ``__init__`` and is
    available as ``compiled_graph``.
    """

    def __init__(
        self,
        llm: BaseChatModel,
        system_prompt: str,
        execute_sql_tool: BaseTool | None = None,
        max_iterations: int = 25,
        *,
        tools: Sequence[BaseTool] = (),
        stop_at_first_rows: bool = True,
        finish_tool: str | None = None,
    ) -> None:
        bound = [*([execute_sql_tool] if execute_sql_tool else []), *tools]
        if not bound:
            raise ValueError("The ontology sub-graph needs at least one tool.")
        self._max_iterations = max_iterations
        self._tools = {tool.name: tool for tool in bound}
        self._execute_sql_tool = execute_sql_tool
        self._stop_at_first_rows = stop_at_first_rows
        self._finish_tool = finish_tool
        self._system_message = SystemMessage(content=system_prompt)
        self._inner_llm = llm.model_copy(update={"disable_streaming": True}).bind_tools(
            bound
        )

        graph = StateGraph(OntologySubgraphState)
        graph.add_node("inner_llm", self.llm_node)
        graph.add_node("inner_tool", self.tool_node)
        graph.add_node("termination", self.termination_node)
        graph.add_node("reminder", self.reminder_node)
        graph.add_edge(START, "inner_llm")
        graph.add_conditional_edges(
            "inner_llm", self.router, ["inner_tool", "termination", "reminder", END]
        )
        graph.add_edge("reminder", "inner_llm")
        graph.add_conditional_edges("inner_tool", self.tool_router, ["inner_llm", END])
        graph.add_edge("termination", END)
        self.compiled_graph: CompiledStateGraph[Any] = graph.compile()

    async def llm_node(self, state: OntologySubgraphState) -> dict[str, Any]:
        """Invoke the inner LLM with the current message history."""
        messages = [self._system_message] + list(state.messages)
        response = await self._inner_llm.ainvoke(messages)
        return {"messages": [response]}

    async def tool_node(self, state: OntologySubgraphState) -> dict[str, Any]:
        """Execute all tool calls from the last AIMessage concurrently."""
        last = state.messages[-1]
        if not isinstance(last, AIMessage) or not last.tool_calls:
            return {"iteration_count": state.iteration_count}

        results = await asyncio.gather(
            *[self._execute_tool_call(tc) for tc in last.tool_calls]
        )
        tool_messages = [msg for msg, _, _ in results]
        all_succeeded = bool(results) and all(success for _, success, _ in results)
        finished = bool(self._finish_tool) and any(
            call.get("name") == self._finish_tool and not refused
            for call, (_, _, refused) in zip(last.tool_calls, results, strict=True)
        )
        return {
            "messages": tool_messages,
            "iteration_count": state.iteration_count + len(last.tool_calls),
            "last_tool_success": all_succeeded,
            "finished": finished,
        }

    async def _execute_tool_call(
        self, tool_call: ToolCall
    ) -> tuple[ToolMessage, bool, bool]:
        """Execute one tool call: its message, whether it returned rows, whether it was refused."""
        args = tool_call.get("args", {})
        name = tool_call.get("name") or "execute_sql"
        tool = self._tool_named(name)
        try:
            if tool is None:
                raise ValueError(
                    f"There is no tool called '{name}'. "
                    f"The tools are: {', '.join(self._tools)}."
                )
            result = await tool.ainvoke(args)
        except ValueError as e:
            result = {
                "records": [],
                "total_count": 0,
                "error": str(e),
                "sql_query": args.get("sql_query", ""),
            }
        refused = isinstance(result, dict) and bool(result.get("error"))
        succeeded = (
            isinstance(result, dict)
            and not refused
            and result.get("total_count", 0) > 0
        )
        return (
            ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"],
                name=name,
            ),
            succeeded,
            refused,
        )

    def _tool_named(self, name: str) -> BaseTool | None:
        """The bound tool called ``name``; ``execute_sql`` is the ``execute_sql_tool`` given."""
        if self._execute_sql_tool is not None and name == "execute_sql":
            return self._execute_sql_tool
        return self._tools.get(name)

    async def termination_node(self, state: OntologySubgraphState) -> dict[str, Any]:
        """Produce a clear message when max iterations is reached."""
        return {
            "messages": [
                AIMessage(
                    content=(
                        "I was unable to resolve the query after "
                        f"{state.iteration_count} SQL attempts. "
                        "Please try rephrasing the question or narrowing the scope."
                    )
                )
            ]
        }

    async def reminder_node(self, state: OntologySubgraphState) -> dict[str, Any]:
        """Ask a model that answered in text to finish with the finishing tool."""
        return {
            "messages": [
                HumanMessage(
                    content=(
                        f"Finish by calling {self._finish_tool}, naming the result "
                        "whose rows answer, or with status cannot_answer."
                    )
                )
            ],
            "reminded": True,
        }

    def router(self, state: OntologySubgraphState) -> str:
        """Route from ``inner_llm`` to tool, termination, a reminder, or END."""
        last = state.messages[-1] if state.messages else None
        if isinstance(last, AIMessage) and last.tool_calls:
            if state.iteration_count < self._max_iterations:
                return "inner_tool"
            return "termination"
        if self._finish_tool and not state.reminded:
            return "reminder"
        return END

    def tool_router(self, state: OntologySubgraphState) -> str:
        """Route from ``inner_tool``: short-circuit on success, retry on error.

        A successful execution ends the sub-graph so the outer agent reads the raw
        rows; a rejected statement loops back to ``inner_llm`` with the runtime's
        message so the model can correct it, within ``max_iterations``.
        """
        if self._stop_at_first_rows and state.last_tool_success:
            return END
        if self._finish_tool and state.finished:
            return END
        return "inner_llm"

    @staticmethod
    def create(
        llm: BaseChatModel,
        system_prompt: str,
        execute_sql_tool: BaseTool | None = None,
        max_iterations: int = 25,
        *,
        tools: Sequence[BaseTool] = (),
        stop_at_first_rows: bool = True,
        finish_tool: str | None = None,
    ) -> CompiledStateGraph[Any]:
        """Create and return a compiled ontology sub-graph."""
        return OntologyGraph(
            llm,
            system_prompt,
            execute_sql_tool,
            max_iterations,
            tools=tools,
            stop_at_first_rows=stop_at_first_rows,
            finish_tool=finish_tool,
        ).compiled_graph
