"""How a chat host asks the runtime to deliver a run guarded by guardrails."""

from dataclasses import dataclass
from enum import StrEnum


class ChatHoldBack(StrEnum):
    """When the text of an answer reaches the chat."""

    NONE = "none"
    """As it arrives."""
    TURN = "turn"
    """Once the step that produced it ends: the model's output checks passed."""
    EXCHANGE = "exchange"
    """When the run succeeds: the agent's output checks run last."""


@dataclass(frozen=True)
class ChatGuardrails:
    """Delivery of a guarded chat run.

    Tool calls are shown once their input checks passed and their results once
    their step ended. A run a guardrail ends reports on its error whether the
    exchange is to be reverted or is kept.
    """

    hold_back: ChatHoldBack = ChatHoldBack.NONE
    hold_results: bool = False
    """Whether a tool's result waits for the check of the model input it is part of."""
