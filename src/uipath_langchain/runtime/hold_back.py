"""The answers a run keeps from its chat until the output checks covering them pass."""

from collections.abc import Iterable, Sequence
from typing import Any

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    messages_from_dict,
    messages_to_dict,
)


class HeldMessages:
    """The answers held back from the chat, one per id, in the order they arrived."""

    def __init__(self) -> None:
        self._messages: list[BaseMessage] = []
        self._releasable = 0

    def hold(self, message: AIMessage) -> None:
        """Hold an answer: a chunk extends it, a full message replaces it."""
        index = self._index(message.id)
        if index is None:
            # An envelope chunk has no content, and its id never gets any.
            if (
                isinstance(message, AIMessageChunk)
                and message.chunk_position != "last"
                and not (message.content or message.tool_calls)
            ):
                return
            self._messages.append(message)
            return
        held = self._messages[index]
        if isinstance(message, AIMessageChunk) and isinstance(held, AIMessageChunk):
            self._messages[index] = held + message
        else:
            self._messages[index] = message

    def update(self, messages: Iterable[Any]) -> None:
        """Take a node's new versions of held answers, such as an edit."""
        for message in messages:
            if isinstance(message, AIMessage):
                index = self._index(message.id)
                if index is not None:
                    self._messages[index] = message

    def _index(self, message_id: str | None) -> int | None:
        if message_id is None:
            return None
        for index, held in enumerate(self._messages):
            if held.id == message_id:
                return index
        return None

    def step_ended(self) -> None:
        """A step ended cleanly: what it produced passed the checks inside it."""
        self._releasable = len(self._messages)

    def release(self) -> list[BaseMessage]:
        """The answers whose steps ended cleanly, no longer held."""
        released = self._messages[: self._releasable]
        self._messages = self._messages[self._releasable :]
        self._releasable = 0
        return released

    def release_all(self) -> list[BaseMessage]:
        """Every held answer, no longer held."""
        self.step_ended()
        return self.release()

    def dump(self) -> list[dict[str, Any]]:
        return messages_to_dict(self._messages)

    def load(self, saved: list[dict[str, Any]]) -> None:
        self._messages = list(messages_from_dict(saved))
        self._releasable = 0


def messages_in_update(update: Any) -> Sequence[Any]:
    """The messages a node's state update writes."""
    if not isinstance(update, dict):
        return []
    messages = update.get("messages")
    value = getattr(messages, "value", messages)
    if isinstance(value, BaseMessage):
        return [value]
    return value if isinstance(value, list) else []
