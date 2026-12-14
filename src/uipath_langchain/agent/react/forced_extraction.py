"""Get a tool call out of a model that answered a forced turn without one.

Anthropic won't honor a forced tool_choice while thinking is on, so a thinking model can
answer in plain text and never call end_execution. build_extraction_call retries that
turn with thinking off and the tool call forced, which every provider honors.

Other models honor forcing but can still stall: GPT-5.6 reasoning models sometimes
return a turn with only reasoning under tool_choice="required". build_tool_call_retry
re-asks those once, with a nudge to call a tool.
"""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

from uipath_langchain.chat.thinking import is_reasoning_block, strip_thinking

TOOL_CALL_NUDGE = (
    "Call a tool to continue. Terminal tool calls must contain the final output."
)


def _strip_reasoning_blocks(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Drop reasoning blocks from AI messages (keep text + tool calls).

    They can't be replayed on a thinking-off call — an orphaned thinking block 400s.
    """
    stripped: list[AnyMessage] = []
    for message in messages:
        if isinstance(message, AIMessage) and isinstance(message.content, list):
            kept = [block for block in message.content if not is_reasoning_block(block)]
            if len(kept) != len(message.content):
                # a turn that was only reasoning is now empty — drop it
                if not kept and not message.tool_calls:
                    continue
                message = message.model_copy(update={"content": kept})
        stripped.append(message)
    return stripped


def _ensure_trailing_user_turn(messages: list[AnyMessage]) -> list[AnyMessage]:
    if messages and isinstance(messages[-1], (HumanMessage, ToolMessage)):
        return messages
    return list(messages) + [HumanMessage(content=TOOL_CALL_NUDGE)]


def build_extraction_call(
    model: BaseChatModel, messages: list[AnyMessage]
) -> tuple[BaseChatModel, list[AnyMessage]]:
    """The (model, messages) for the extraction call: thinking off, reasoning blocks
    dropped, ending on a user turn — the caller then forces tool_choice."""
    return strip_thinking(model), _ensure_trailing_user_turn(
        _strip_reasoning_blocks(messages)
    )


def build_tool_call_retry(messages: list[AnyMessage]) -> list[AnyMessage]:
    """The messages to re-ask a model that honors forcing but stalled anyway.

    The stalled turn is dropped when it has no text (only reasoning), so the retry
    is the request that stalled plus the nudge, rather than that request with the
    empty turn replayed. A turn with text is kept, so the model can put that answer
    into the terminal tool call. Reasoning on earlier turns is kept: OpenAI rejects
    a continuation whose reasoning was removed.

    Args:
        messages: The history, ending on the tool-less turn.

    Returns:
        The messages for the retry, ending on the nudge.
    """
    history = list(messages)
    stalled = history[-1] if history else None
    if (
        isinstance(stalled, AIMessage)
        and not stalled.tool_calls
        and not stalled.text.strip()
    ):
        history.pop()
    return history + [HumanMessage(content=TOOL_CALL_NUDGE)]
