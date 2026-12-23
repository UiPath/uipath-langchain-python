"""What the outer agent hands the inner one, and the check on what comes back.

The outer agent rewords the user's question when it calls the tool, and a
rewording can drop a condition or add one (measured on ACME: 7 of 44 handovers
added a column, one invented a definition). So the query sub-graph receives both:
the user's own words, as they wrote them, and the outer agent's request. Each is
fenced with a boundary drawn fresh for the call, so text inside cannot close its
fence and pass as an instruction; the prompt says both are data and that the
user's words decide what is answered.

A marker, drawn when the query sub-graph is built, sits in its system prompt with an
instruction never to repeat it. An answer carrying the marker has echoed the
prompt, whatever asked it to, and is replaced before it leaves the tool.
"""

import hashlib
import logging
import secrets
from typing import Any, Sequence

from langchain_core.messages import HumanMessage

logger = logging.getLogger(__name__)

#: The answer sent in place of one that repeats the system prompt.
WITHHELD_ANSWER = (
    "The ontology tool withheld its answer because it repeated the tool's own "
    "instructions. Ask the question again without asking for those instructions."
)


def marker_for(ontology_id: str) -> str:
    """A marker no answer can contain by chance, the same for every load of one ontology.

    A marker drawn at random for each load changed the system prompt on every
    job, so the model's prompt cache never matched it: the prompt was written to
    the cache again each time (16,660 tokens a question on ACME), not read.
    """
    digest = hashlib.sha256(f"ontology-tool-marker:{ontology_id}".encode()).hexdigest()
    return f"ONTOLOGY-{digest[:16]}"


def fenced_request(user_question: str | None, agent_request: str) -> str:
    """The query sub-graph's one message: the user's words and the agent's request, fenced."""
    boundary = secrets.token_hex(6)
    parts = []
    if user_question and user_question.strip():
        parts += [
            f"<user_question boundary={boundary}>",
            user_question.strip(),
            f"</user_question boundary={boundary}>",
            "",
        ]
    parts += [
        f"<agent_request boundary={boundary}>",
        agent_request.strip(),
        f"</agent_request boundary={boundary}>",
    ]
    return "\n".join(parts)


def latest_user_question(messages: Sequence[Any] | None) -> str | None:
    """The text of the last message the user sent, from the outer agent's messages."""
    for message in reversed(messages or []):
        if isinstance(message, HumanMessage):
            return _text(message)
    return None


def _text(message: HumanMessage) -> str | None:
    """A message's text, whether its content is a string or a list of parts."""
    if isinstance(message.content, str):
        return message.content.strip() or None
    parts = [
        part if isinstance(part, str) else str(part.get("text", ""))
        for part in message.content
        if isinstance(part, str)
        or (isinstance(part, dict) and part.get("type") == "text")
    ]
    return "\n".join(p for p in parts if p).strip() or None
