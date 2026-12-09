"""What an LLM-scope guardrail checks: the model's new input and its answer.

Low-code agents and the guardrail middleware build their LLM payloads here, and
write a reviewer's edit back through it, so both read and edit the same text.
"""

import json
import logging
from collections.abc import Sequence
from typing import Any, NamedTuple, TypeVar

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolCall

logger = logging.getLogger(__name__)

MessageT = TypeVar("MessageT", bound=BaseMessage)

# Files and media go to the guardrail as attachments; tool calls and reasoning
# are not the message's content.
# Files and media go to the guardrail as attachments.
_MEDIA = frozenset(
    {
        "image",
        "image_url",
        "input_image",
        "audio",
        "input_audio",
        "video",
        "file",
        "document",
        "media",
    }
)

# In the model's answer, tool calls and reasoning are not its content.
_NOT_ANSWER_TEXT = frozenset(
    {
        "tool_use",
        "tool_call",
        "tool_call_chunk",
        "server_tool_call",
        "server_tool_result",
        "function_call",
        "reasoning",
        "reasoning_content",
        "thinking",
        "redacted_thinking",
    }
)


class _Part(NamedTuple):
    message: BaseMessage
    position: int | None  # in a list content; None for a string content
    text: str
    editable: bool


def _parts(message: BaseMessage) -> list[_Part]:
    """The parts of the message a check reads, in order.

    A text part is read and can take an edit. Media is skipped, and so are an
    answer's tool calls and reasoning; any other part is read as its JSON and
    can't take an edit.
    """
    content = message.content
    if isinstance(content, str):
        return [_Part(message, None, content, True)]
    skipped = _MEDIA | _NOT_ANSWER_TEXT if isinstance(message, AIMessage) else _MEDIA
    parts: list[_Part] = []
    for index, part in enumerate(content):
        if isinstance(part, str):
            parts.append(_Part(message, index, part, True))
        elif isinstance(part, dict):
            kind = part.get("type")
            wrapped = part.get("value")
            if kind == "non_standard" and isinstance(wrapped, dict):
                kind = wrapped.get("type")
            if kind in skipped:
                continue
            text = part.get("text")
            if isinstance(text, str):
                parts.append(_Part(message, index, text, True))
            else:
                parts.append(
                    _Part(message, index, json.dumps(part, ensure_ascii=False), False)
                )
    return parts


def _read(messages: Sequence[BaseMessage]) -> list[_Part]:
    return [part for m in messages for part in _parts(m) if part.text]


def _joined(parts: Sequence[_Part]) -> str:
    return "\n".join(part.text for part in parts)


def message_text(message: BaseMessage) -> str:
    """The text a check reads in the message."""
    return _joined(_read([message]))


def _args_by_call(message: BaseMessage) -> list[tuple[int, dict[str, Any]]]:
    """Each tool call's position and arguments, for the calls whose arguments are an object.

    A JSON-string argument is parsed; an argument that isn't an object is skipped.
    """
    if not isinstance(message, AIMessage) or not message.tool_calls:
        return []
    result: list[tuple[int, dict[str, Any]]] = []
    for position, tool_call in enumerate(message.tool_calls):
        args = (
            tool_call.get("args")
            if isinstance(tool_call, dict)
            else getattr(tool_call, "args", None)
        )
        if isinstance(args, dict):
            result.append((position, args))
        elif isinstance(args, str):
            try:
                parsed = json.loads(args)
            except json.JSONDecodeError:
                logger.warning("Failed to parse tool args as JSON")
                continue
            if isinstance(parsed, dict):
                result.append((position, parsed))
    return result


def tool_call_args(message: BaseMessage) -> list[dict[str, Any]]:
    """The arguments of the message's tool calls, one object per call."""
    return [args for _, args in _args_by_call(message)]


def answer_payload(answer: AIMessage) -> str:
    """What the LLM output check reads: the answer's text, then its tool calls.

    The tool calls go as the JSON list of their arguments, on one line after the
    text, which comes first when there is any.
    """
    text = message_text(answer)
    args = tool_call_args(answer)
    if not args:
        return text
    calls = json.dumps(args, ensure_ascii=False)
    return f"{text}\n{calls}" if text else calls


def new_input(messages: Sequence[MessageT]) -> list[MessageT]:
    """The messages after the model's last answer, without system messages.

    Before the model's first answer that is the user's input; after it, the results
    of the tool calls the model made.
    """
    start = 0
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], AIMessage):
            start = index + 1
            break
    return [m for m in messages[start:] if not isinstance(m, SystemMessage)]


def input_payload(messages: Sequence[BaseMessage]) -> str:
    """What the LLM input check reads: the text of every new message, joined."""
    return _joined(_read(new_input(messages)))


def _edited_parts(parts: Sequence[_Part], edited: str) -> list[str] | None:
    """``edited``, the edit of the parts' joined text, split back into one text per part.

    A single part takes the whole edit; of several, each takes back as many lines
    as it had. None when the number of lines changed, or when a part that can't
    take an edit was changed.
    """
    if len(parts) == 1:
        if edited != parts[0].text and not parts[0].editable:
            return None
        return [edited]
    lines = edited.split("\n")
    sizes = [part.text.count("\n") + 1 for part in parts]
    if len(lines) != sum(sizes):
        return None
    texts: list[str] = []
    start = 0
    for part, size in zip(parts, sizes, strict=True):
        text = "\n".join(lines[start : start + size])
        start += size
        if text != part.text and not part.editable:
            return None
        texts.append(text)
    return texts


def _write(parts: Sequence[_Part], texts: Sequence[str]) -> None:
    for part, text in zip(parts, texts, strict=True):
        if text == part.text:
            continue
        message = part.message
        if part.position is None:
            message.content = text
            continue
        content = list(message.content)
        old = content[part.position]
        content[part.position] = text if isinstance(old, str) else {**old, "text": text}
        message.content = content


def apply_input_edit(messages: Sequence[BaseMessage], edited: str) -> bool:
    """Write an edit of ``input_payload(messages)`` back into the new messages.

    The edit is split by line: each text part takes back as many lines as it had.
    False, with the messages unchanged, when it can't be mapped back.
    """
    parts = _read(new_input(messages))
    if edited == _joined(parts):
        return True
    texts = _edited_parts(parts, edited)
    if texts is None:
        return False
    _write(parts, texts)
    return True


def apply_text_edit(message: MessageT, edited: str) -> MessageT | None:
    """A copy of the message with an edit of its text written back.

    The message itself when the edit changes nothing; None when it can't be
    mapped back (see ``_edited_parts``).
    """
    if edited == message_text(message):
        return message
    reviewed = message.model_copy(deep=True)
    parts = _read([reviewed])
    texts = _edited_parts(parts, edited)
    if texts is None:
        return None
    _write(parts, texts)
    return reviewed


_CALL_ARGS_KEY = {
    "tool_use": "input",
    "tool_call": "args",
    "function_call": "arguments",
}


def _block_with_args(block: Any, args: dict[str, dict[str, Any]]) -> Any:
    """A content block with the new arguments of its tool call; None if it's a
    call that matches none of them."""
    if not isinstance(block, dict):
        return block
    wrapped = block.get("value")
    if block.get("type") == "non_standard" and isinstance(wrapped, dict):
        inner = _block_with_args(wrapped, args)
        return None if inner is None else {**block, "value": inner}
    key = _CALL_ARGS_KEY.get(str(block.get("type")))
    if key is None:
        return block
    call_id = str(block.get("call_id") or block.get("id"))
    if call_id not in args:
        return None
    value = args[call_id]
    return {**block, key: json.dumps(value) if key == "arguments" else value}


def _raw_call_with_args(raw: Any, args: dict[str, dict[str, Any]]) -> Any:
    """An OpenAI chat tool call with its new arguments; None if it matches none."""
    if not isinstance(raw, dict) or str(raw.get("id")) not in args:
        return None
    function = raw.get("function")
    if not isinstance(function, dict):
        return None
    arguments = json.dumps(args[str(raw.get("id"))])
    return {**raw, "function": {**function, "arguments": arguments}}


def with_tool_calls(message: AIMessage, tool_calls: Sequence[ToolCall]) -> AIMessage:
    """The message with these tool calls, under the same id.

    When arguments changed, they are also written into the provider forms the
    next model call may be sent: Anthropic ``tool_use``, standard ``tool_call``
    and OpenAI Responses ``function_call`` content blocks, and OpenAI chat
    ``tool_calls`` in ``additional_kwargs``. A provider form that matches none
    of the calls is dropped, so no copy keeps the original arguments. The rest
    of the message is kept as it was.
    """
    if [call["args"] for call in tool_calls] == [
        call["args"] for call in message.tool_calls
    ]:
        return message.model_copy(update={"tool_calls": list(tool_calls)})
    args = {
        str(call["id"]): call["args"]
        for call in tool_calls
        if call.get("id") is not None
    }
    content: Any = message.content
    if isinstance(content, list):
        blocks = (_block_with_args(block, args) for block in content)
        content = [block for block in blocks if block is not None]
    kwargs = dict(message.additional_kwargs)
    kwargs.pop("function_call", None)
    raw_calls = kwargs.get("tool_calls")
    if isinstance(raw_calls, list):
        raws = (_raw_call_with_args(raw, args) for raw in raw_calls)
        kwargs["tool_calls"] = [raw for raw in raws if raw is not None]
    return message.model_copy(
        update={
            "tool_calls": list(tool_calls),
            "content": content,
            "additional_kwargs": kwargs,
        }
    )


def apply_answer_edit(answer: AIMessage, edited: str) -> AIMessage | None:
    """The answer with an edit of ``answer_payload(answer)`` written back.

    Without tool calls the edit is the answer's text. With them, its last line is
    the JSON list of the calls' arguments, one object per call in order, and the
    lines before it are the text. None when the edit can't be mapped back.
    """
    if edited == answer_payload(answer):
        return answer
    calls = _args_by_call(answer)
    if not calls:
        return apply_text_edit(answer, edited)
    *text_lines, args_line = edited.split("\n")
    try:
        args = json.loads(args_line)
    except json.JSONDecodeError:
        return None
    if (
        not isinstance(args, list)
        or len(args) != len(calls)
        or not all(isinstance(a, dict) for a in args)
    ):
        return None
    reviewed = apply_text_edit(answer, "\n".join(text_lines))
    if reviewed is None:
        return None
    tool_calls: list[ToolCall] = list(reviewed.tool_calls)
    for (position, original), new in zip(calls, args, strict=True):
        if new != original:
            tool_calls[position] = {**tool_calls[position], "args": new}
    if tool_calls == reviewed.tool_calls:
        return reviewed
    return with_tool_calls(reviewed, tool_calls)
