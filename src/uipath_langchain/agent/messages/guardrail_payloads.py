"""What an LLM-scope guardrail checks: the model's new input and its answer.

Low-code agents and the guardrail middleware build their LLM payloads here, and
write a reviewer's edit back through it, so both read and edit the same content.
A low-code agent's input check builds its payload here too: the system prompt
and the agent's input.

A payload is an object with one node per prompt, tool result, user message or
tool call, or, for an answer without tool calls, the answer's text. An edit maps
back by node.
"""

import json
import logging
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple, TypedDict, TypeVar

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)

from .message_utils import review_values_equal, tool_call_metadata

logger = logging.getLogger(__name__)

MessageT = TypeVar("MessageT", bound=BaseMessage)

NO_TEXT_PLACEHOLDER = "[no text content]"
"""What a check sends when it has no text: the guardrails API rejects an empty one."""

Payload = str | dict[str, Any]
"""An answer's text, or an object with one node per message or tool call."""

ANSWER_TEXT_NODE = "Answer"
USER_INPUT_NODE = "User prompt"
SYSTEM_PROMPT_NODE = "System prompt"

FORK_TASK_STATE_KEY = "uipath_fork_task"
"""The state key of a fork's ``ForkTask``, set only by the fork's own middleware."""


class ForkTask(TypedDict):
    """Where a fork's task message holds the parent's description, after deepagents'
    preamble and the fork's own instructions."""

    message_id: str
    start: int


def read_fork_task(state: Mapping[str, Any] | None) -> ForkTask | None:
    """The fork's task in the state, if the run is a fork that marked one."""
    task = state.get(FORK_TASK_STATE_KEY) if state is not None else None
    if not isinstance(task, dict):
        return None
    message_id, start = task.get("message_id"), task.get("start")
    if not isinstance(message_id, str) or type(start) is not int:
        return None
    return ForkTask(message_id=message_id, start=start)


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

# A copy of a text part's words, which an edit of the text would leave behind.
_TEXT_COPIES = ("citations", "annotations")


class _Part(NamedTuple):
    message: BaseMessage
    position: int | None  # in a list content; None for a string content
    text: str
    editable: bool
    key: str | None = None  # the part's key that holds the text
    prefix: str = ""  # kept ahead of the text: a fork's preamble and instructions


def _kind(part: dict[str, Any]) -> Any:
    wrapped = part.get("value")
    if part.get("type") == "non_standard" and isinstance(wrapped, dict):
        return wrapped.get("type")
    return part.get("type")


def _text_key(part: dict[str, Any], answer: bool) -> str | None:
    """The key of a text part's text; in an answer, a refusal's too."""
    if isinstance(part.get("text"), str):
        return "text"
    if (
        answer
        and part.get("type") == "refusal"
        and isinstance(part.get("refusal"), str)
    ):
        return "refusal"
    return None


def _task_start(message: BaseMessage, task: ForkTask | None) -> int | None:
    """Where the message holds the parent's description, if it is the fork's task."""
    if task is None or message.id != task["message_id"]:
        return None
    if not isinstance(message, HumanMessage) or not isinstance(message.content, str):
        return None
    start = task["start"]
    return start if 0 <= start <= len(message.content) else None


def _parts(message: BaseMessage, task_start: int | None = None) -> list[_Part]:
    """The parts of the message a check reads, in order.

    A text part is read and can take an edit, and media is skipped. In the model's
    answer only text and refusals are read. In any other message, a part that is
    neither text nor media is read as its JSON and can't take an edit. In a fork's
    task message only the parent's description is read.
    """
    content = message.content
    if isinstance(content, str):
        if task_start is not None:
            start = task_start
            return [_Part(message, None, content[start:], True, prefix=content[:start])]
        return [_Part(message, None, content, True)]
    answer = isinstance(message, AIMessage)
    parts: list[_Part] = []
    for index, part in enumerate(content):
        if isinstance(part, str):
            parts.append(_Part(message, index, part, True))
            continue
        if not isinstance(part, dict) or _kind(part) in _MEDIA:
            continue
        if answer and _kind(part) in _NOT_ANSWER_TEXT:
            continue
        key = _text_key(part, answer)
        if key is not None:
            parts.append(_Part(message, index, part[key], True, key))
        elif not answer:
            text = json.dumps(part, ensure_ascii=False)
            parts.append(_Part(message, index, text, False))
    return parts


def _read(messages: Sequence[BaseMessage], task: ForkTask | None = None) -> list[_Part]:
    return [
        part for m in messages for part in _parts(m, _task_start(m, task)) if part.text
    ]


def _joined(parts: Sequence[_Part]) -> str:
    return "\n".join(part.text for part in parts)


def message_text(message: BaseMessage) -> str:
    """The text a check reads in the message."""
    return _joined(_read([message]))


def payload_text(payload: Payload) -> str:
    """The text a guardrail evaluates for the payload: an object as its JSON."""
    if isinstance(payload, str):
        return payload
    return json.dumps(payload, ensure_ascii=False)


def _keyed(names: Sequence[str]) -> list[str]:
    """One node per name, a repeated name numbered: ``lookup``, ``lookup (2)``."""
    keys: list[str] = []
    used: set[str] = set()
    for name in names:
        key, number = name, 1
        while key in used:
            number += 1
            key = f"{name} ({number})"
        used.add(key)
        keys.append(key)
    return keys


def _call_args(tool_call: Any) -> tuple[Any, bool]:
    """A tool call's arguments, and whether they are an object.

    A JSON-string argument is parsed; arguments that aren't an object are kept as
    they are.
    """
    args = (
        tool_call.get("args")
        if isinstance(tool_call, dict)
        else getattr(tool_call, "args", None)
    )
    if isinstance(args, dict):
        return args, True
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except json.JSONDecodeError:
            logger.warning("Failed to parse tool args as JSON")
            return args, False
        if isinstance(parsed, dict):
            return parsed, True
    return args, False


def tool_call_args(message: BaseMessage) -> list[dict[str, Any]]:
    """The arguments of the message's tool calls, for the calls whose arguments are
    an object."""
    if not isinstance(message, AIMessage):
        return []
    read = (_call_args(call) for call in message.tool_calls)
    return [args for args, is_object in read if is_object]


class _CallNode(NamedTuple):
    key: str
    position: int
    args: Any
    editable: bool  # the arguments are an object


def _call_nodes(answer: AIMessage) -> list[_CallNode]:
    """Every tool call of the answer as a node, named after its tool."""
    names = [str(call.get("name")) for call in answer.tool_calls]
    keys = _keyed([ANSWER_TEXT_NODE, *names])[1:]
    return [
        _CallNode(key, position, *_call_args(call))
        for position, (key, call) in enumerate(
            zip(keys, answer.tool_calls, strict=True)
        )
    ]


def answer_payload(answer: AIMessage) -> Payload:
    """What the LLM output check reads in the model's answer.

    With tool calls, an object: the answer's text under ``Answer`` when it has any,
    then each call's arguments under the tool's name, as they are when they aren't
    an object. Without, the answer's text.
    """
    text = message_text(answer)
    nodes = _call_nodes(answer)
    if not nodes:
        return text
    payload: dict[str, Any] = {ANSWER_TEXT_NODE: text} if text else {}
    payload.update({node.key: node.args for node in nodes})
    return payload


def new_input(
    messages: Sequence[MessageT], task: ForkTask | None = None
) -> list[MessageT]:
    """The messages after the model's last answer, without system messages.

    Before the model's first answer that is the user's input; after it, the results
    of the tool calls the model made. Before a fork's first answer it is the fork's
    task message: the parent's conversation before it was the parent's to check.
    """
    start = 0
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], AIMessage):
            start = index + 1
            break
        if _task_start(messages[index], task) is not None:
            start = index
            break
    return [m for m in messages[start:] if not isinstance(m, SystemMessage)]


class _InputNode(NamedTuple):
    key: str
    parts: list[_Part]


def _node_name(message: BaseMessage, calls: Mapping[str, str]) -> str:
    if isinstance(message, ToolMessage):
        return message.name or calls.get(message.tool_call_id) or "tool"
    if isinstance(message, HumanMessage):
        return USER_INPUT_NODE
    if isinstance(message, SystemMessage):
        return SYSTEM_PROMPT_NODE
    return message.type


def _nodes(
    messages: Sequence[BaseMessage],
    calls: Mapping[str, str] | None = None,
    task: ForkTask | None = None,
) -> list[_InputNode]:
    """The messages that hold text, each a node named after its source."""
    read = [(m, _read([m], task)) for m in messages]
    read = [(m, parts) for m, parts in read if parts]
    keys = _keyed([_node_name(m, calls or {}) for m, _ in read])
    return [_InputNode(key, parts) for key, (_, parts) in zip(keys, read, strict=True)]


def _input_nodes(
    messages: Sequence[BaseMessage], task: ForkTask | None = None
) -> list[_InputNode]:
    """The new messages that hold text, each a node named after its source."""
    last = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    calls = {
        str(call["id"]): str(call["name"])
        for call in (last.tool_calls if last is not None else [])
    }
    return _nodes(new_input(messages, task), calls, task)


def input_payload(
    messages: Sequence[BaseMessage], task: ForkTask | None = None
) -> dict[str, str]:
    """What the LLM input check reads: each new message's text under its source.

    A tool result is under the tool's name, the user's message under ``User prompt``.
    In a fork, ``task`` limits its first check to the parent's description. Empty
    when nothing new holds text.
    """
    return {node.key: _joined(node.parts) for node in _input_nodes(messages, task)}


def agent_input(messages: Sequence[MessageT]) -> list[MessageT]:
    """The messages an agent input check reads: the system prompt, then the
    agent's input, which is the last message.

    Both prompts can carry the agent's input arguments, so both are read.
    """
    if not messages:
        return []
    *earlier, last = messages
    return [*(m for m in earlier if isinstance(m, SystemMessage)), last]


def agent_input_payload(messages: Sequence[BaseMessage]) -> dict[str, str]:
    """What the agent input check reads: the system prompt under ``System prompt``
    and the agent's input under ``User prompt``.

    Empty when neither holds text; whitespace alone is no text.
    """
    nodes = _nodes(agent_input(messages))
    payload = {node.key: _joined(node.parts) for node in nodes}
    return payload if any(text.strip() for text in payload.values()) else {}


def _edited_parts(parts: Sequence[_Part], edited: str) -> list[str] | None:
    """``edited``, the edit of one message's text, split back into its parts.

    A single part takes the whole edit. Several parts each take back as many
    lines as they had; when the number of lines changed and every part is text,
    the first takes the whole edit and the others are emptied. None when a part
    that can't take an edit would change.
    """
    if not parts:
        return [] if not edited else None
    if len(parts) == 1:
        if edited != parts[0].text and not parts[0].editable:
            return None
        return [edited]
    lines = edited.split("\n")
    sizes = [part.text.count("\n") + 1 for part in parts]
    if len(lines) != sum(sizes):
        if all(part.editable for part in parts):
            return [edited, *[""] * (len(parts) - 1)]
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
    """Write each part's new text; an emptied part of a list content is removed,
    and a list content left with nothing becomes an empty string.

    An edited text part loses its citations and annotations, which would keep
    the original words.
    """
    emptied: dict[int, tuple[BaseMessage, set[int]]] = {}
    for part, text in zip(parts, texts, strict=True):
        if text == part.text:
            continue
        message = part.message
        if part.position is None:
            message.content = part.prefix + text
            continue
        if not text:
            emptied.setdefault(id(message), (message, set()))[1].add(part.position)
            continue
        content = list(message.content)
        old = content[part.position]
        if isinstance(old, str):
            content[part.position] = text
        else:
            kept = {k: v for k, v in old.items() if k not in _TEXT_COPIES}
            content[part.position] = {**kept, part.key or "text": text}
        message.content = content
    for message, positions in emptied.values():
        remaining = [
            item for index, item in enumerate(message.content) if index not in positions
        ]
        message.content = remaining or ""


def apply_input_edit(
    messages: Sequence[BaseMessage], edited: Payload, task: ForkTask | None = None
) -> bool:
    """Write an edit of ``input_payload(messages)`` back into the new messages.

    The edit must keep every node; each changed node goes back to its message,
    and a null node leaves it as it was. False, with the messages unchanged, when
    it can't be mapped back.
    """
    return _apply_edit(_input_nodes(messages, task), edited)


def apply_agent_input_edit(messages: Sequence[BaseMessage], edited: Payload) -> bool:
    """Write an edit of ``agent_input_payload(messages)`` back into its messages.

    The same rules as ``apply_input_edit``.
    """
    return _apply_edit(_nodes(agent_input(messages)), edited)


def _apply_edit(nodes: Sequence[_InputNode], edited: Payload) -> bool:
    """Write an edit of the nodes' payload back into their messages.

    False, with the messages unchanged, when it can't be mapped back.
    """
    current = {node.key: _joined(node.parts) for node in nodes}
    if edited == current:
        return True
    if not isinstance(edited, dict) or edited.keys() != current.keys():
        return False
    writes: list[tuple[list[_Part], list[str]]] = []
    for node in nodes:
        value = edited[node.key]
        if value is None or value == current[node.key]:
            continue
        if not isinstance(value, str):
            return False
        texts = _edited_parts(node.parts, value)
        if texts is None:
            return False
        writes.append((node.parts, texts))
    for parts, texts in writes:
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
    if review_values_equal(
        message,
        [call["args"] for call in tool_calls],
        [call["args"] for call in message.tool_calls],
    ):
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
    kwargs = tool_call_metadata(message, tool_calls)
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


def _with_answer_text_edit(
    answer: AIMessage, current: dict[str, Any], edited: dict[str, Any]
) -> AIMessage | None:
    """The answer with the edit of its ``Answer`` node; None if it can't be applied."""
    text = edited.get(ANSWER_TEXT_NODE)
    if ANSWER_TEXT_NODE not in current or text is None:
        return answer
    if not isinstance(text, str):
        return None
    return apply_text_edit(answer, text)


def _edited_tool_calls(
    answer: AIMessage, nodes: Sequence[_CallNode], edited: dict[str, Any]
) -> list[ToolCall] | None:
    """The answer's tool calls with the edits of their nodes; None if one can't be
    applied."""
    tool_calls: list[ToolCall] = list(answer.tool_calls)
    for node in nodes:
        new = edited[node.key]
        if new is None or review_values_equal(answer, new, node.args):
            continue
        if not node.editable or not isinstance(new, dict):
            return None
        tool_calls[node.position] = {**tool_calls[node.position], "args": new}
    return tool_calls


def apply_answer_edit(answer: AIMessage, edited: Payload) -> AIMessage | None:
    """The answer with an edit of ``answer_payload(answer)`` written back.

    Without tool calls the edit is the answer's text. With them it is an object
    with the same nodes: ``Answer`` goes back to the answer's text, and each call's
    node, an object, to that call's arguments; a null node leaves the text or the
    call as it was. None when the edit can't be mapped back.
    """
    current = answer_payload(answer)
    if review_values_equal(answer, edited, current):
        return answer
    nodes = _call_nodes(answer)
    if not nodes:
        return apply_text_edit(answer, edited) if isinstance(edited, str) else None
    if not isinstance(edited, dict) or not isinstance(current, dict):
        return None
    if edited.keys() != current.keys():
        return None
    reviewed = _with_answer_text_edit(answer, current, edited)
    if reviewed is None:
        return None
    tool_calls = _edited_tool_calls(reviewed, nodes, edited)
    if tool_calls is None:
        return None
    if review_values_equal(reviewed, tool_calls, reviewed.tool_calls):
        return reviewed
    return with_tool_calls(reviewed, tool_calls)
