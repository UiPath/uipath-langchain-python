"""The mark for a model call whose tool calls the chat stream must not announce."""

from collections.abc import Mapping
from typing import Any

from langchain_core.language_models import BaseChatModel

DISABLE_TOOL_CALL_STREAMING_METADATA_KEY = "uipath_disable_tool_call_streaming"


def without_tool_call_streaming(model: BaseChatModel) -> BaseChatModel:
    """A copy of the model, with a metadata mark that its tool calls
    should not be streamed as events to the chat service.

    Args:
        model: The model to mark.

    Returns:
        A copy of ``model`` carrying the metadata key.
    """
    metadata = {
        **(model.metadata or {}),
        DISABLE_TOOL_CALL_STREAMING_METADATA_KEY: True,
    }
    return model.model_copy(update={"metadata": metadata})


def streams_tool_calls(metadata: Mapping[str, Any] | None) -> bool:
    """Whether a streamed message's tool calls should be sent as chat events.

    Args:
        metadata: LangGraph's stream metadata for the message.

    Returns:
        False if the message came from a model marked by
        ``without_tool_call_streaming``, True otherwise.
    """
    return not (metadata and metadata.get(DISABLE_TOOL_CALL_STREAMING_METADATA_KEY))
