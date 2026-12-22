"""What an agent-scope guardrail reads in a chat: the exchange, instead of the
agent's input message and result."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage

from ..messages.chat_exchange import (
    exchange_start,
    reply,
    reply_text,
    user_files,
    user_message,
    user_text,
)
from ..messages.guardrail_payloads import payload_text
from ..react.types import AgentGuardrailsGraphState

StateReader = Callable[[AgentGuardrailsGraphState], Any]


@dataclass(frozen=True)
class AgentScopeIO:
    """The text a check evaluates, and the payload whose files it inspects."""

    input_text: Callable[[AgentGuardrailsGraphState], str]
    input_files: StateReader
    output_text: Callable[[AgentGuardrailsGraphState], str]
    output_files: StateReader


def _start(state: AgentGuardrailsGraphState) -> int:
    return exchange_start(state.messages, state.inner_state.initial_message_count)


def _user_message(state: AgentGuardrailsGraphState) -> HumanMessage | None:
    return user_message(state.messages, _start(state))


def _input_text(state: AgentGuardrailsGraphState) -> str:
    message = _user_message(state)
    return user_text(message) if message is not None else ""


def _input_files(state: AgentGuardrailsGraphState) -> list[dict[str, Any]] | None:
    message = _user_message(state)
    return user_files(message) if message is not None else None


def _output_text(state: AgentGuardrailsGraphState) -> str:
    text = reply_text(state.messages, _start(state))
    fields = state.inner_state.conversational_output
    parts = [text, payload_text(fields) if fields else ""]
    return "\n".join(part for part in parts if part)


def _output_files(state: AgentGuardrailsGraphState) -> list[Any]:
    calls = [
        call["args"]
        for answer in reply(state.messages, _start(state))
        for call in answer.tool_calls
    ]
    return [*calls, state.inner_state.conversational_output]


CHAT_AGENT_SCOPE = AgentScopeIO(
    input_text=_input_text,
    input_files=_input_files,
    output_text=_output_text,
    output_files=_output_files,
)
