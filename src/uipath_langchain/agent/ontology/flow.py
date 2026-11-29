"""How one question is handled, as a LangGraph graph the UiPath runtime can host:

    understand -> clarify? -> query | investigate -> write

- ``understand``: the question's context from the held graph, the model's ``Frame`` (structured
  output), and the ``DecisionChain``'s decision to answer, assume or ask.
- ``clarify``: asking back is a LangGraph ``interrupt``. In a conversation the runtime suspends the
  run and resumes it with the caller's reply, resolved to one of the offered meanings; in
  autonomous mode the chain never asks.
- ``query``: one bounded tool loop (UiPath's agent graph) to a typed ``Answer``.
- ``investigate``: the anchor's neighbourhood read in code and explained, or, with no anchor,
  the explanations checked one by one.
- ``write``: the final answer without the working.

A conversation is the graph's thread: each turn's question and answer are kept by the checkpointer,
and the next question is read with the last turns and the records they were about.
"""

from __future__ import annotations

import json
import operator
import re
from typing import Annotated, Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from uipath_langchain.agent.ontology import prompts
from uipath_langchain.agent.ontology.framing import (
    Decision,
    DecisionChain,
    Frame,
    Handling,
    Mode,
    Places,
)
from uipath_langchain.agent.ontology.graph.terms import ContextBuilder, QuestionContext
from uipath_langchain.agent.ontology.investigation import (
    Check,
    Evidence,
    HypothesisChecks,
    NeighbourhoodWalk,
)
from uipath_langchain.agent.ontology.loop import Answer, ToolLoop
from uipath_langchain.agent.ontology.text import words

SHORT_ANSWER = 600
HISTORY_TURNS = 3
EVIDENCE_TEXT = 40_000
STATE_WORDS = frozenset({"status", "state", "stage"})
#: An investigation in the question's own words, whatever mode the frame chose.
INVESTIGATES = re.compile(
    r"\bwhy\b|\bwhat caused\b|\bholding (?:up|back)\b|\bstuck\b", re.I
)


class Turn(BaseModel):
    question: str
    answer: str
    focus: str | None = None  # the object the answer was about
    ids: list[str] = Field(default_factory=list)  # the records it was about


class Clarification(BaseModel):
    """A question asked back, with the meanings the caller may pick from."""

    question: str
    options: list[str] = Field(default_factory=list)
    assumption: str | None = None


class FlowState(TypedDict, total=False):
    question: str
    turns: Annotated[list[Turn], operator.add]
    context: QuestionContext
    frame: Frame
    decision: Decision
    evidence: Evidence | None
    checks: list[Check]
    draft: str
    answer: str
    route: str


def text_of(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict))


def resolve_reply(reply: str, clarification: Clarification) -> str:
    """The offered meaning the caller's reply picks: by its number ("2"), or by the option sharing
    most of its words; a reply that matches none is taken as the meaning itself."""
    text = str(reply).strip()
    if text.isdigit() and 1 <= int(text) <= len(clarification.options):
        return clarification.options[int(text) - 1]
    said = set(words(text))
    scored = [
        (len(said & set(words(option))), option) for option in clarification.options
    ]
    best = max(scored, default=(0, ""))
    return best[1] if best[0] else text


class QuestionFlow:
    def __init__(
        self,
        model: Any,
        contexts: ContextBuilder,
        query_loop: ToolLoop[Answer],
        walk: NeighbourhoodWalk,
        checks: HypothesisChecks,
        examples: prompts.Examples,
        chain: DecisionChain | None = None,
        autonomous: bool = False,
    ):
        self.model = model
        self.contexts = contexts
        self.query_loop = query_loop
        self.walk = walk
        self.checks = checks
        self.examples = examples
        self.chain = chain or DecisionChain()
        self.autonomous = autonomous
        self._framer = model.with_structured_output(Frame)

    def graph(self, checkpointer: Any = None) -> Any:
        from langgraph.graph import END, START, StateGraph

        builder = StateGraph(FlowState)
        builder.add_node("understand", self.understand)
        builder.add_node("clarify", self.clarify)
        builder.add_node("query", self.query)
        builder.add_node("investigate", self.investigate)
        builder.add_node("write", self.write)
        builder.add_edge(START, "understand")
        builder.add_conditional_edges(
            "understand", self._after_understanding, ["clarify", "query", "investigate"]
        )
        builder.add_conditional_edges("clarify", self._route, ["query", "investigate"])
        builder.add_conditional_edges(
            "investigate",
            lambda s: "query" if s.get("route") == "query" else "write",
            ["query", "write"],
        )
        builder.add_edge("query", "write")
        builder.add_edge("write", END)
        return builder.compile(checkpointer=checkpointer)

    # ---- nodes --------------------------------------------------------------------------------

    async def understand(self, state: FlowState) -> dict[str, Any]:
        question = state["question"]
        context = self.contexts.context(question)
        framed = await self._framer.ainvoke(
            [
                SystemMessage(content=prompts.frame(self.examples)),
                HumanMessage(
                    content=f"{self._history(state)}Question: {question}\n\nOntology context:\n{context.json_for_model()}"
                ),
            ]
        )
        frame = (
            framed if isinstance(framed, Frame) else Frame.model_validate(framed or {})
        )
        decision = self.chain.decide(frame, context, self.autonomous)
        return {
            "context": context,
            "frame": frame,
            "decision": decision,
            "evidence": None,
            "checks": [],
            "route": "",
        }

    async def clarify(self, state: FlowState) -> dict[str, Any]:
        from langgraph.types import interrupt

        decision, frame = state["decision"], state["frame"]
        offered = [
            option.meaning or option.ontology
            for option, _ in Places(state["context"]).held(frame.options)
        ]
        asked = Clarification(
            question=decision.question or "",
            options=offered,
            assumption=decision.meaning,
        )
        reply = interrupt(asked.model_dump())
        meaning = resolve_reply(reply, asked)
        return {"decision": Decision(Handling.ASSUME, meaning, decision.rule)}

    async def query(self, state: FlowState) -> dict[str, Any]:
        result = await self.query_loop.run(
            self._asked(state), self._context_text(state)
        )
        draft = result.answer + (
            "\n(The result was cut at a page limit.)" if result.partial else ""
        )
        return {"draft": draft, "route": "query"}

    async def investigate(self, state: FlowState) -> dict[str, Any]:
        frame, context = state["frame"], state["context"]
        evidence = await self.walk.gather(
            frame, prefer={o.name for o in context.objects}
        )
        if evidence:
            material = (
                f"Code meanings:\n{json.dumps(evidence.codes, ensure_ascii=False)}\n\n"
                f"Records and their neighbourhood:\n"
                f"{json.dumps({'records': evidence.records, 'related': evidence.related}, ensure_ascii=False, default=str)[:EVIDENCE_TEXT]}"
            )
            return {
                "evidence": evidence,
                "draft": await self._written(prompts.TRAVERSE, state, material),
                "route": "walk",
            }
        if frame.hypotheses and not self.walk.can_walk(frame):
            ledger = await self.checks.check(self._asked(state), frame)
            findings = json.dumps(
                [c.model_dump() for c in ledger], ensure_ascii=False, indent=1
            )
            return {
                "checks": ledger,
                "draft": await self._written(
                    prompts.CONCLUDE, state, f"Findings:\n{findings}"
                ),
                "route": "checks",
            }
        # Nothing to walk and nothing to check: one joined query answers it.
        return {"route": "query"}

    async def write(self, state: FlowState) -> dict[str, Any]:
        draft = state.get("draft", "")
        if state.get("route") == "query" and len(draft) > SHORT_ANSWER:
            draft = await self._written(prompts.ANSWER, state, f"Draft:\n{draft}")
        evidence = state.get("evidence")
        anchor = state["frame"].anchor if state.get("frame") else None
        turn = Turn(
            question=state["question"],
            answer=draft,
            focus=evidence.object if evidence else (anchor.object if anchor else None),
            ids=evidence.ids()[:50] if evidence else [],
        )
        return {"answer": draft, "turns": [turn]}

    # ---- routing ------------------------------------------------------------------------------

    def _after_understanding(self, state: FlowState) -> str:
        if state["decision"].handling is Handling.ASK:
            return "clarify"
        return self._route(state)

    def _route(self, state: FlowState) -> str:
        frame = state["frame"]
        state_of_record = bool(frame.named_record) and bool(
            STATE_WORDS & set(words(state["question"]))
        )
        asks_why = bool(INVESTIGATES.search(state["question"]))
        if (
            frame.mode is Mode.INVESTIGATE
            or asks_why
            or (state_of_record and self.walk.can_walk(frame))
        ):
            return "investigate"
        return "query"

    # ---- text ---------------------------------------------------------------------------------

    def _asked(self, state: FlowState) -> str:
        decision = state["decision"]
        asked = f"{self._history(state)}{state['question']}"
        if decision.handling is Handling.ASSUME and decision.meaning:
            asked += f"\n(Take it to mean: {decision.meaning}. Say so in one line of the answer.)"
        return asked

    def _context_text(self, state: FlowState) -> str:
        return state["context"].json_for_model()

    @staticmethod
    def _history(state: FlowState) -> str:
        """The last turns of the conversation, with the records each was about, so "those orders"
        and "why" after an answer are read against it."""
        turns = state.get("turns", [])[-HISTORY_TURNS:]
        if not turns:
            return ""
        lines = []
        for turn in turns:
            about = (
                f" [about {turn.focus}: {', '.join(turn.ids[:20])}]"
                if turn.focus and turn.ids
                else ""
            )
            lines.append(f"Q: {turn.question}\nA: {turn.answer[:800]}{about}")
        return "Conversation so far:\n" + "\n\n".join(lines) + "\n\n"

    async def _written(self, system: str, state: FlowState, material: str) -> str:
        reply = await self.model.ainvoke(
            [
                SystemMessage(content=system),
                HumanMessage(content=f"Question: {self._asked(state)}\n\n{material}"),
            ]
        )
        return text_of(reply)
