"""An agent that answers business questions from a UiPath ontology.

It holds the ontology's compiled graph in process, finds what a question's words mean,
reads data with the Records API (joins as field paths, counts, aggregates) through
uipath-platform's ``OntologyService``, investigates why-questions by walking a record's
neighbourhood, and holds conversations whose clarifications are LangGraph interrupts.

Install with the ``ontology`` extra (``uipath-langchain[ontology]``).

    agent = await OntologyAgent.connect(OntologyClient.signed_in(ontology_id, folder_key), model)
    reply = await agent.ask("Which orders of Miller Plumbing are late, and why?", conversation="c-1")
    if reply.clarification:
        reply = await agent.reply("c-1", "2")
"""

from .agent import AgentReply, OntologyAgent, Step
from .client import OntologyClient, OntologyRefused
from .flow import Clarification, QuestionFlow, Turn
from .framing import Decision, DecisionChain, DecisionRule, Frame, Handling
from .investigation import Check, Evidence, HypothesisChecks, NeighbourhoodWalk, Verdict
from .loop import Answer, ToolLoop
from .tools import AggregateAdjuster, EmptyReadRetry, OntologyToolkit

__all__ = [
    "AgentReply",
    "AggregateAdjuster",
    "Answer",
    "Check",
    "Clarification",
    "Decision",
    "DecisionChain",
    "DecisionRule",
    "EmptyReadRetry",
    "Evidence",
    "Frame",
    "Handling",
    "HypothesisChecks",
    "NeighbourhoodWalk",
    "OntologyAgent",
    "OntologyClient",
    "OntologyRefused",
    "OntologyToolkit",
    "QuestionFlow",
    "Step",
    "ToolLoop",
    "Turn",
    "Verdict",
]
