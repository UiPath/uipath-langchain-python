from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

from uipath_langchain.agent.contracts.tool_call_streaming import (
    streams_tool_calls,
    without_tool_call_streaming,
)


def test_marks_a_copy_and_keeps_its_metadata() -> None:
    model = GenericFakeChatModel(messages=iter([]), metadata={"ls_provider": "x"})
    before = dict(model.metadata or {})

    marked = without_tool_call_streaming(model)

    assert marked is not model
    assert model.metadata == before
    assert marked.metadata is not None
    assert before.items() <= marked.metadata.items()
    assert streams_tool_calls(model.metadata)
    assert not streams_tool_calls(marked.metadata)


def test_unmarked_messages_stream_their_tool_calls() -> None:
    assert streams_tool_calls(None)
    assert streams_tool_calls({})
    assert streams_tool_calls({"langgraph_node": "model"})
