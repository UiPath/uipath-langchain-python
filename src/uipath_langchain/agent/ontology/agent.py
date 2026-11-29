"""The ontology agent: everything wired once per ontology, one graph for queries, investigations and
conversations.

    agent = await OntologyAgent.connect(client, model)            # graph loaded, indexed, tools built
    reply = await agent.ask("Which orders of Miller are late and why?", conversation="c-1")
    if reply.clarification:                                        # asked back in a conversation
        reply = await agent.reply("c-1", "2")

Hosted by the UiPath runtime (``uipath run``), ``agent.graph()`` is the graph to register: the
runtime supplies the checkpointer and resumes a clarification's interrupt itself.
"""

from __future__ import annotations

import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from uipath_langchain.agent.ontology import prompts
from uipath_langchain.agent.ontology.client import OntologyClient
from uipath_langchain.agent.ontology.flow import Clarification, QuestionFlow
from uipath_langchain.agent.ontology.framing import DecisionChain
from uipath_langchain.agent.ontology.graph.held import HeldOntology
from uipath_langchain.agent.ontology.graph.terms import ContextBuilder, TermIndex
from uipath_langchain.agent.ontology.investigation import (
    Check,
    HypothesisChecks,
    NeighbourhoodWalk,
    Verdict,
)
from uipath_langchain.agent.ontology.loop import Answer, ToolLoop
from uipath_langchain.agent.ontology.tools import OntologyToolkit


@dataclass(frozen=True)
class Step:
    """One request sent to the Ontology service while answering."""

    label: str
    body: dict[str, Any]
    accepted: bool
    detail: str = ""


@dataclass
class AgentReply:
    conversation: str
    text: str
    clarification: Clarification | None = None
    handling: str | None = None
    meaning: str | None = None
    rule: str | None = None
    route: str | None = None
    checks: list[Check] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)


_STEPS: ContextVar[list[Step] | None] = ContextVar("ontology_agent_steps", default=None)


def _record(label: str, body: dict[str, Any], accepted: bool, detail: str) -> None:
    steps = _STEPS.get()
    if steps is not None:
        steps.append(Step(label, body, accepted, detail))


class OntologyAgent:
    def __init__(
        self,
        client: OntologyClient,
        ontology: HeldOntology,
        model: Any,
        autonomous: bool = False,
        chain: DecisionChain | None = None,
        checkpointer: Any = None,
        query_calls: int = 20,
        check_calls: int = 12,
    ):
        # Every request is recorded against the question being answered (a context variable), so
        # one agent serves concurrent questions.
        self.client = client.observed(_record)
        self.ontology = ontology
        self.contexts = ContextBuilder(ontology, TermIndex(ontology))
        self.toolkit = OntologyToolkit(self.client, ontology, self.contexts)
        examples = prompts.examples(ontology)
        system = prompts.system(examples)
        tools = self.toolkit.tools()
        check_loop = ToolLoop(
            model,
            tools,
            system + "\n" + prompts.CHECK,
            Check,
            check_calls,
            raised=lambda text: Check(
                explanation="", verdict=Verdict.UNKNOWN, evidence=text
            ),
        )

        async def checker(question: str, explanation: str) -> Check:
            return await check_loop.run(
                f"Question: {question}\nExplanation to check: {explanation}"
            )

        self.flow = QuestionFlow(
            model,
            self.contexts,
            ToolLoop(
                model,
                tools,
                system,
                Answer,
                query_calls,
                raised=lambda text: Answer(answer=text),
            ),
            NeighbourhoodWalk(self.client, ontology, validator=self.toolkit.validator),
            HypothesisChecks(checker),
            examples,
            chain,
            autonomous,
        )
        if checkpointer is None:
            from langgraph.checkpoint.memory import InMemorySaver

            checkpointer = InMemorySaver()
        self._graph = self.flow.graph(checkpointer)

    @classmethod
    async def connect(
        cls, client: OntologyClient, model: Any, **options: Any
    ) -> "OntologyAgent":
        return cls(client, HeldOntology(await client.graph()), model, **options)

    def graph(self, checkpointer: Any = None) -> Any:
        """The flow as a graph for a host to run (``langgraph.json``); the host's checkpointer."""
        return self.flow.graph(checkpointer)

    async def ask(
        self,
        question: str,
        conversation: str | None = None,
        callbacks: list[Any] | None = None,
    ) -> AgentReply:
        """``callbacks`` see every model call made for this question (token usage, tracing)."""
        return await self._run(
            {"question": question}, conversation or str(uuid.uuid4()), callbacks
        )

    async def reply(
        self, conversation: str, text: str, callbacks: list[Any] | None = None
    ) -> AgentReply:
        """The caller's answer to a clarification: the suspended question resumes with it."""
        from langgraph.types import Command

        return await self._run(Command(resume=text), conversation, callbacks)

    async def _run(
        self, value: Any, conversation: str, callbacks: list[Any] | None
    ) -> AgentReply:
        steps: list[Step] = []
        token = _STEPS.set(steps)
        try:
            config = {
                "configurable": {"thread_id": conversation},
                "callbacks": callbacks or [],
            }
            state = await self._graph.ainvoke(value, config)
        finally:
            _STEPS.reset(token)
        pending = state.get("__interrupt__")
        if pending:
            asked = Clarification.model_validate(pending[0].value)
            decision = state.get("decision")
            return AgentReply(
                conversation,
                asked.question,
                clarification=asked,
                handling="ask",
                rule=decision.rule if decision else None,
                steps=steps,
            )
        decision = state.get("decision")
        return AgentReply(
            conversation,
            state.get("answer", ""),
            handling=decision.handling.value if decision else None,
            meaning=decision.meaning if decision else None,
            rule=decision.rule if decision else None,
            route=state.get("route"),
            checks=state.get("checks", []),
            steps=steps,
        )
