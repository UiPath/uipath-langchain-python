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

    Turn it on together with ``AgentGraphConfig.conversational_guardrails``: without
    that, a block in a tool goes back to the model instead of ending the run.

    The error of a run a guardrail ended has two more attributes:

    - ``exchange_outcome``: ``"reverted"`` if the host is to delete the exchange,
      ``"kept"`` if it stays; the chat then already has a note saying what was blocked.
    - ``exchange_block_detail``: the kind of content, such as "PII (email)", or None.
      Unlike the error's ``detail``, it never quotes the content.

    The ``metaData`` of a tool call's events can have two marks:

    - ``traceHidden``: don't show the call's trace, which has content that wasn't
      checked or was blocked. On a start, it holds until the call's end.
    - ``resultReplaced``: this end replaces a result the chat already has. It is for
      the stored conversation, not for the chat.
    """

    hold_back: ChatHoldBack = ChatHoldBack.NONE
    hold_results: bool = False
    """Whether a tool's result waits for the check of the model input it is part of.
    No effect without a guardrail at LLM scope."""
