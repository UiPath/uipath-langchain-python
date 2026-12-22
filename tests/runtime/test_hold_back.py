from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from uipath_langchain.runtime.hold_back import HeldMessages, messages_in_update


def _texts(held: HeldMessages) -> list[tuple[str | None, object]]:
    return [(message.id, message.content) for message in held.release_all()]


def test_chunks_of_an_answer_are_held_as_one() -> None:
    held = HeldMessages()

    held.hold(AIMessageChunk(content="Hel", id="a"))
    held.hold(AIMessageChunk(content="lo", id="a", chunk_position="last"))

    assert _texts(held) == [("a", "Hello")]


def test_an_envelope_chunk_is_not_an_answer() -> None:
    held = HeldMessages()

    held.hold(AIMessageChunk(content=[], id="resp"))

    assert _texts(held) == []


def test_a_later_version_replaces_the_held_answer() -> None:
    held = HeldMessages()
    held.hold(AIMessageChunk(content="jane@example.com", id="a"))

    held.update([AIMessage("***", id="a"), AIMessage("other", id="b")])
    held.update([ToolMessage("t", tool_call_id="c", id="a")])

    assert _texts(held) == [("a", "***")]


def test_only_answers_of_ended_steps_are_released() -> None:
    held = HeldMessages()
    held.hold(AIMessage("one", id="a"))
    held.step_ended()
    held.hold(AIMessage("two", id="b"))

    assert [message.id for message in held.release()] == ["a"]
    assert _texts(held) == [("b", "two")]


def test_held_answers_survive_being_saved() -> None:
    held = HeldMessages()
    held.hold(AIMessage("one", id="a"))
    restored = HeldMessages()

    restored.load(held.dump())

    assert restored.release() == []
    assert _texts(restored) == [("a", "one")]


def test_messages_in_update() -> None:
    message = AIMessage("a")

    assert messages_in_update({"messages": message}) == [message]
    assert messages_in_update({"messages": [message]}) == [message]
    assert messages_in_update({"other": 1}) == []
    assert messages_in_update(None) == []
