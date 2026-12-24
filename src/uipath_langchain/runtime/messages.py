import asyncio
import json
import logging
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any, cast

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    AnyMessage,
    BaseMessage,
    ContentBlock,
    HumanMessage,
    TextContentBlock,
    ToolCall,
    ToolMessage,
)
from langchain_core.messages.content import create_text_block
from pydantic import ValidationError
from uipath.core.chat import (
    UiPathConversationContentPartChunkEvent,
    UiPathConversationContentPartData,
    UiPathConversationContentPartEndEvent,
    UiPathConversationContentPartEvent,
    UiPathConversationContentPartStartEvent,
    UiPathConversationExecutingToolCallEvent,
    UiPathConversationLocalExecution,
    UiPathConversationMessage,
    UiPathConversationMessageData,
    UiPathConversationMessageEndEvent,
    UiPathConversationMessageEvent,
    UiPathConversationMessageStartEvent,
    UiPathConversationToolCallData,
    UiPathConversationToolCallEndEvent,
    UiPathConversationToolCallEvent,
    UiPathConversationToolCallResult,
    UiPathConversationToolCallStartEvent,
    UiPathExternalValue,
    UiPathInlineValue,
)
from uipath.runtime import UiPathRuntimeStorageProtocol

from uipath_langchain._utils._attachments import render_attachments_block
from uipath_langchain.agent.contracts.client_side_tools import ClientSideToolInfo
from uipath_langchain.agent.contracts.tool_call_streaming import streams_tool_calls
from uipath_langchain.agent.tools.local_robot import (
    LocalRobotProcess,
    local_execution_details,
    server_fallback_tool_call_id,
)
from uipath_langchain.chat.hitl import IS_CONVERSATIONAL_CLIENT_SIDE_TOOL

from ._citations import (
    CitationStreamProcessor,
    extract_citations_from_text,
    reconstruct_text_with_citations,
)

logger = logging.getLogger(__name__)

STORAGE_NAMESPACE_EVENT_MAPPER = "chat-event-mapper"
STORAGE_KEY_TOOL_CALL_ID_TO_MESSAGE_ID_MAP = "tool_call_map"
STORAGE_KEY_LOCAL_ROBOT_PROCESSES = "local_robot_processes"
# Local tool call id -> the server call id that replaced it after the client couldn't run it.
STORAGE_KEY_SERVER_FALLBACK_CALLS = "server_fallback_calls"


class UiPathChatMessagesMapper:
    """Stateful mapper that converts LangChain messages to UiPath message events.

    Maintains state across multiple message conversions to properly track:
    - The AI message ID associated with each tool call for proper correlation with ToolMessage
    """

    def __init__(self, runtime_id: str, storage: UiPathRuntimeStorageProtocol | None):
        """Initialize the mapper with empty state."""
        self.runtime_id = runtime_id
        self.storage = storage
        self.current_message: AIMessageChunk | AIMessage
        self.tools_requiring_confirmation: dict[str, Any] = {}
        # Calls the user is asked about though their tool may not ask.
        self.calls_requiring_confirmation: set[str] = set()
        self.client_side_tools: dict[str, ClientSideToolInfo] = {}
        self.registered_tool_names: frozenset[str] = frozenset()
        # Set by a runtime that sends each tool call itself, when the tool starts.
        self.defers_tool_calls = False
        # Process tools the client runs on the user's local robot this exchange, by tool name.
        self.local_robot_processes: dict[str, LocalRobotProcess] = {}
        self.seen_message_ids: set[str] = set()
        self._attachment_metadata: dict[str, dict[str, str]] = {}
        self._storage_lock = asyncio.Lock()
        self._citation_stream_processor = CitationStreamProcessor()

    def _enrich_tool_call_input(self, args: Any) -> Any:
        """Enrich attachment objects in tool call args with stored metadata.

        Walks one level into the args dict, looking for values that are either
        a single attachment dict ({"ID": "..."}) or a list of them, and merges
        in FullName / MimeType so the conversation event carries the same
        enriched data the C# Agents backend provided.
        """
        if not self._attachment_metadata or not isinstance(args, dict):
            return args
        result = dict(args)
        for key, value in result.items():
            if isinstance(value, dict) and "ID" in value:
                att_id = str(value["ID"]).lower()
                if att_id in self._attachment_metadata:
                    result[key] = {**value, **self._attachment_metadata[att_id]}
            elif isinstance(value, list):
                result[key] = [
                    {**item, **self._attachment_metadata[str(item["ID"]).lower()]}
                    if isinstance(item, dict)
                    and "ID" in item
                    and str(item["ID"]).lower() in self._attachment_metadata
                    else item
                    for item in value
                ]
        return result

    @staticmethod
    def _extract_text(content: Any) -> str:
        """Normalize LangGraph message.content to plain text."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        return str(content or "")

    def map_messages(self, messages: list[Any]) -> list[Any]:
        """Normalize any 'messages' list into LangChain messages.

        - If already BaseMessage instances: return as-is.
        - If UiPathConversationMessage: convert to LangChain message
        """
        if not isinstance(messages, list):
            raise TypeError("messages must be a list")

        self._attachment_metadata.clear()

        if not messages:
            return []

        first = messages[0]

        # Case 1: already LangChain messages
        if isinstance(first, BaseMessage):
            return cast(list[BaseMessage], messages)

        # Case 2: UiPath messages -> convert to HumanMessage
        if isinstance(first, UiPathConversationMessage):
            if not all(isinstance(m, UiPathConversationMessage) for m in messages):
                raise TypeError("Mixed message types not supported")
            return self._map_messages_internal(
                cast(list[UiPathConversationMessage], messages)
            )
        # Case3: List[dict] -> parse to List[UiPathConversationMessage]
        if isinstance(first, dict):
            try:
                parsed_messages = [
                    UiPathConversationMessage.model_validate(message)
                    for message in messages
                ]
                return self._map_messages_internal(parsed_messages)
            except ValidationError:
                pass

        # Fallback: unknown type – just pass through
        return messages

    def _map_messages_internal(
        self, messages: list[UiPathConversationMessage]
    ) -> list[BaseMessage]:
        """
        Converts UiPathConversationMessage list to LangChain messages (UserMessage/AIMessage/ToolMessage list).
        - All content parts are combined into content_blocks
        - Tool calls are converted to LangChain ToolCall format, with results stored as ToolMessage
        - Metadata includes message_id, role, timestamps
        """
        converted_messages: list[BaseMessage] = []

        for uipath_message in messages:
            content_blocks: list[ContentBlock] = []
            attachments: list[dict[str, Any]] = []

            # Convert content_parts to content_blocks
            if uipath_message.content_parts:
                for uipath_content_part in uipath_message.content_parts:
                    data = uipath_content_part.data
                    if uipath_content_part.mime_type.startswith("text/") and isinstance(
                        data, UiPathInlineValue
                    ):
                        text = str(data.inline)
                        if text:
                            text = reconstruct_text_with_citations(
                                text, uipath_content_part.citations
                            )
                            content_blocks.append(
                                create_text_block(
                                    text, id=uipath_content_part.content_part_id
                                )
                            )
                    elif isinstance(data, UiPathExternalValue):
                        attachment_id = self.parse_attachment_id_from_content_part_uri(
                            data.uri
                        )
                        if attachment_id:
                            resolved_name = uipath_content_part.name or "attachment"
                            attachments.append(
                                {
                                    "id": attachment_id,
                                    "full_name": resolved_name,
                                    "mime_type": uipath_content_part.mime_type,
                                }
                            )
                            self._attachment_metadata[attachment_id] = {
                                "FullName": resolved_name,
                                "MimeType": uipath_content_part.mime_type,
                            }

            # Add attachment references as a text block for LLM visibility
            if attachments:
                content_blocks.append(
                    create_text_block(render_attachments_block(attachments))
                )

            # Metadata for the user/assistant message
            metadata: dict[str, Any] = {
                "message_id": uipath_message.message_id,
                "created_at": uipath_message.created_at,
                "updated_at": uipath_message.updated_at,
            }
            if attachments:
                metadata["attachments"] = attachments

            role = uipath_message.role
            if role == "user" or role == "service":
                converted_messages.append(
                    HumanMessage(
                        id=uipath_message.message_id,
                        content_blocks=content_blocks,
                        additional_kwargs=metadata,
                    )
                )

            elif role == "assistant":
                # Convert tool calls to LangChain format
                tool_calls: list[ToolCall] = []
                tool_messages: list[ToolMessage] = []
                if uipath_message.tool_calls:
                    from uipath_langchain.agent.tools.utils import (
                        to_replayable_tool_name,
                    )

                    for uipath_tool_call in uipath_message.tool_calls:
                        replay_name = (
                            uipath_tool_call.name
                            if uipath_tool_call.name in self.registered_tool_names
                            else to_replayable_tool_name(
                                uipath_tool_call.name, self.registered_tool_names
                            )
                        )
                        tool_call = ToolCall(
                            name=replay_name,
                            args=uipath_tool_call.input or {},
                            id=uipath_tool_call.tool_call_id,
                        )
                        tool_calls.append(tool_call)

                        tool_call_output = (
                            uipath_tool_call.result.output
                            if uipath_tool_call.result
                            else None
                        )
                        tool_call_status = (
                            "success"
                            if uipath_tool_call.result
                            and not uipath_tool_call.result.is_error
                            else "error"
                        )

                        # Serialize output to string if needed
                        if tool_call_output is None:
                            content = ""
                        elif isinstance(tool_call_output, str):
                            content = tool_call_output
                        else:
                            content = json.dumps(tool_call_output)

                        tool_messages.append(
                            ToolMessage(
                                content=content,
                                status=tool_call_status,
                                tool_call_id=uipath_tool_call.tool_call_id,
                            )
                        )

                # Ideally we pass in content_blocks here rather than string content, but when doing so, OpenAI errors unless a msg_ prefix is used for content-block IDs.
                # When needed, we can switch to content_blocks but need to work out a common ID strategy across models for the content-block IDs.
                converted_messages.append(
                    AIMessage(
                        id=uipath_message.message_id,
                        # content_blocks=content_blocks,
                        content=UiPathChatMessagesMapper._extract_text(content_blocks)
                        if content_blocks
                        else "",
                        tool_calls=tool_calls,
                        additional_kwargs=metadata,
                    )
                )
                converted_messages.extend(tool_messages)

        return converted_messages

    async def map_event(
        self,
        message: BaseMessage,
        metadata: Mapping[str, Any] | None = None,
    ) -> list[UiPathConversationMessageEvent] | None:
        """Convert LangGraph BaseMessage (chunk or full) into a UiPathConversationMessageEvent.

        Args:
            message: The LangChain message to convert
            metadata: LangGraph's stream metadata for the message.

        Returns:
            A UiPathConversationMessageEvent if the message should be emitted, None otherwise.
        """
        stream_tool_calls = streams_tool_calls(metadata)

        # --- Streaming AIMessageChunk (check before AIMessage since it's a subclass) ---
        if isinstance(message, AIMessageChunk):
            return await self.map_ai_message_chunk_to_events(message, stream_tool_calls)

        # --- Full AIMessage (e.g. when PII-masking is enabled) ---
        if isinstance(message, AIMessage):
            return await self.map_ai_message_to_events(message, stream_tool_calls)

        # --- ToolMessage ---
        if isinstance(message, ToolMessage):
            return await self.map_tool_message_to_events(message)

        # Don't send events for system or user messages. Agent messages are handled above.
        return None

    def get_timestamp(self):
        """Format current time as ISO 8601 UTC with milliseconds: 2025-01-04T10:30:00.123Z"""
        return (
            datetime.now(timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )

    def get_content_part_id(self, message_id: str) -> str:
        return f"chunk-{message_id}-0"

    def parse_attachment_id_from_content_part_uri(self, uri: str) -> str | None:
        """Parse attachment ID from a URI.

        Extracts the UUID from URIs like:
        "urn:uipath:cas:file:orchestrator:a940a416-b97b-4146-3089-08de5f4d0a87"

        Args:
            uri: The URI to parse

        Returns:
            The attachment ID if found, None otherwise
        """
        if not uri:
            return None

        # The UUID is the last segment after the final colon
        parts = uri.rsplit(":", 1)
        if len(parts) != 2:
            return None

        potential_uuid = parts[1]
        if not potential_uuid:
            return None

        # Validate it's a proper UUID and normalize to lowercase
        try:
            return str(uuid.UUID(potential_uuid))
        except (ValueError, AttributeError):
            return None

    async def map_ai_message_chunk_to_events(
        self, message: AIMessageChunk, stream_tool_calls: bool = True
    ) -> list[UiPathConversationMessageEvent]:
        if message.id is None:  # Should we throw instead?
            return []

        events: list[UiPathConversationMessageEvent] = []

        # For every new message_id, start a new message
        if message.id not in self.seen_message_ids:
            # Edge-case: OpenAI Responses API (e.g. gpt-5.4) emits an initial envelope chunk
            # of type `response.created` (id=`resp_...`) before any actual content;
            # LangChain then streams the content under a different id (`lc_run--...`).
            # This guard prevents emitting phantom startMessage/startContentPart events
            # for envelope events like this. The `chunk_position != "last"` clause preserves the
            # rare single-empty-chunk case (e.g. a refusal) so we still emit start + end.
            if (
                not message.content_blocks
                and not message.tool_calls
                and not (isinstance(message.content, str) and message.content)
                and message.chunk_position != "last"
            ):
                return []

            self.current_message = message
            self.seen_message_ids.add(message.id)
            self._citation_stream_processor = CitationStreamProcessor()
            events.append(self.map_to_message_start_event(message.id))

        if message.content_blocks:
            # Generate events for each chunk
            for block in message.content_blocks:
                block_type = block.get("type")
                match block_type:
                    case "text":
                        text = cast(TextContentBlock, block)["text"]
                        for chunk in self._citation_stream_processor.add_chunk(text):
                            events.append(
                                self._chunk_to_message_event(message.id, chunk)
                            )
                    case "tool_call_chunk":
                        # Skip self-merge: OpenAI's chunk #1 carries the tool name, and adding
                        # a chunk to itself doubles string fields ("search_web" -> "search_websearch_web").
                        if (
                            stream_tool_calls
                            and isinstance(self.current_message, AIMessageChunk)
                            and self.current_message is not message
                        ):
                            self.current_message = self.current_message + message

        elif isinstance(message.content, str) and message.content:
            # Fallback: raw string content on the chunk (rare when using content_blocks)
            for chunk in self._citation_stream_processor.add_chunk(message.content):
                events.append(self._chunk_to_message_event(message.id, chunk))

        # Check if this is the last chunk by examining chunk_position, send end message event only if there are no pending tool calls
        if message.chunk_position == "last":
            # Flush remaining text
            for chunk in self._citation_stream_processor.finalize():
                events.append(self._chunk_to_message_event(message.id, chunk))
            self._citation_stream_processor = CitationStreamProcessor()

            events.append(self.map_to_content_part_end_event(message.id))
            if (
                stream_tool_calls
                and self.current_message.tool_calls is not None
                and len(self.current_message.tool_calls) > 0
            ):
                events.extend(
                    await self.map_current_message_to_start_tool_call_events()
                )
            else:
                events.append(self.map_to_message_end_event(message.id))

        return events

    async def map_ai_message_to_events(
        self, message: AIMessage, stream_tool_calls: bool = True
    ) -> list[UiPathConversationMessageEvent]:
        """Handle a full AIMessage (non-streaming)."""
        if message.id is None or message.id in self.seen_message_ids:
            return []

        self.seen_message_ids.add(message.id)
        self.current_message = message
        self._citation_stream_processor = CitationStreamProcessor()

        events: list[UiPathConversationMessageEvent] = []
        events.append(self.map_to_message_start_event(message.id))

        events.extend(
            self.map_text_to_events(message.id, self._extract_text(message.content))
        )

        events.append(self.map_to_content_part_end_event(message.id))
        if stream_tool_calls and message.tool_calls:
            events.extend(await self.map_current_message_to_start_tool_call_events())
        else:
            events.append(self.map_to_message_end_event(message.id))

        return events

    async def map_current_message_to_start_tool_call_events(self):
        events: list[UiPathConversationMessageEvent] = []
        if self.defers_tool_calls:
            return events
        if (
            self.current_message
            and self.current_message.id is not None
            and self.current_message.tool_calls
        ):
            async with self._storage_lock:
                if self.storage is not None:
                    tool_call_id_to_message_id_map: dict[
                        str, str
                    ] = await self.storage.get_value(
                        self.runtime_id,
                        STORAGE_NAMESPACE_EVENT_MAPPER,
                        STORAGE_KEY_TOOL_CALL_ID_TO_MESSAGE_ID_MAP,
                    )

                    if tool_call_id_to_message_id_map is None:
                        tool_call_id_to_message_id_map = {}
                else:
                    tool_call_id_to_message_id_map = {}

                for tool_call in self.current_message.tool_calls:
                    tool_call_id = tool_call["id"]
                    if tool_call_id is not None:
                        tool_call_id_to_message_id_map[tool_call_id] = (
                            self.current_message.id
                        )
                        events.extend(
                            self.map_tool_call_to_events(
                                self.current_message.id, tool_call
                            )
                        )

                if self.storage is not None:
                    await self.storage.set_value(
                        self.runtime_id,
                        STORAGE_NAMESPACE_EVENT_MAPPER,
                        STORAGE_KEY_TOOL_CALL_ID_TO_MESSAGE_ID_MAP,
                        tool_call_id_to_message_id_map,
                    )

        return events

    def map_tool_call_to_events(
        self,
        message_id: str,
        tool_call: ToolCall,
        confirmation_schema: dict[str, Any] | None = None,
    ) -> list[UiPathConversationMessageEvent]:
        """The events announcing a tool call.

        ``confirmation_schema`` is the tool's input schema when this call needs to be
        confirmed, though its tool may not.
        """
        tool_name = tool_call["name"]
        require_confirmation = (
            confirmation_schema is not None
            or tool_name in self.tools_requiring_confirmation
        )
        input_schema = (
            confirmation_schema
            if confirmation_schema is not None
            else self.tools_requiring_confirmation.get(tool_name)
        )
        local_process = self.local_robot_processes.get(tool_name)
        is_client_side = (
            tool_name in self.client_side_tools or local_process is not None
        )
        output_schema = (
            self.client_side_tools[tool_name].get("output_schema")
            if tool_name in self.client_side_tools
            else None
        )
        if local_process is not None:
            logger.info(
                "[local-robot] Marking tool call %s (%s) client-side for the local robot, release %s",
                tool_call["id"],
                tool_name,
                local_process["releaseKey"],
            )
        events = [
            self.map_tool_call_to_tool_call_start_event(
                message_id,
                tool_call,
                require_confirmation=require_confirmation or None,
                input_schema=input_schema,
                is_client_side_tool=is_client_side or None,
                output_schema=output_schema,
                local_execution=local_execution_details(local_process)
                if local_process is not None
                else None,
            )
        ]

        # Emit executingToolCall for tools that don't need a deferred execution signal.
        # Confirmed tools get executingToolCall from the runtime loop after confirmation resumes.
        # Local robot tools get executingToolCall from the runtime when the graph suspends at
        # wait_for_local_robot (after guardrails).
        if not require_confirmation and local_process is None:
            events.append(
                UiPathConversationMessageEvent(
                    message_id=message_id,
                    tool_call=UiPathConversationToolCallEvent(
                        tool_call_id=tool_call["id"],
                        executing=UiPathConversationExecutingToolCallEvent(
                            input=tool_call["args"],
                        ),
                    ),
                )
            )
        return events

    def map_tool_result_to_event(
        self, message_id: str, tool_call_id: str, content: Any, is_error: bool
    ) -> UiPathConversationMessageEvent:
        """The event ending a tool call with its result."""
        if isinstance(content, str):
            try:
                content = json.loads(content)
            except (json.JSONDecodeError, TypeError):
                # Keep as string if not valid JSON
                pass
        return UiPathConversationMessageEvent(
            message_id=message_id,
            tool_call=UiPathConversationToolCallEvent(
                tool_call_id=tool_call_id,
                end=UiPathConversationToolCallEndEvent(
                    timestamp=self.get_timestamp(),
                    output=content,
                    is_error=is_error,
                ),
            ),
        )

    def map_text_to_events(
        self, message_id: str, text: str
    ) -> list[UiPathConversationMessageEvent]:
        """The chunk events of a whole answer's text, citations included."""
        if not text:
            return []
        processor = CitationStreamProcessor()
        return [
            self._chunk_to_message_event(message_id, chunk)
            for chunk in [*processor.add_chunk(text), *processor.finalize()]
        ]

    async def map_tool_message_to_events(
        self, message: ToolMessage
    ) -> list[UiPathConversationMessageEvent]:
        # Look up the AI message ID using the tool_call_id
        message_id, is_last_tool_call = await self.get_message_id_for_tool_call(
            message.tool_call_id
        )
        if message_id is None:
            logger.warning(
                f"Tool message {message.tool_call_id} has no associated AI message ID. Skipping."
            )
            return []

        # Suppress endToolCall for client-side tools — the client already has the result (it produced it).
        is_client_side = message.response_metadata.get(
            IS_CONVERSATIONAL_CLIENT_SIDE_TOOL, False
        )
        events: list[UiPathConversationMessageEvent] = []

        if not is_client_side:
            # The client already ended a local call it couldn't run; the server result ends the
            # server call that replaced it. Only exchanges with local robot tools can have one.
            end_tool_call_id = message.tool_call_id
            if self.local_robot_processes:
                end_tool_call_id = (
                    await self.get_server_fallback_call(message.tool_call_id)
                    or end_tool_call_id
                )
            events.append(
                self.map_tool_result_to_event(
                    message_id,
                    end_tool_call_id,
                    message.content,
                    message.status == "error",
                )
            )

        if is_last_tool_call:
            events.append(self.map_to_message_end_event(message_id))

        return events

    async def set_local_robot_processes(
        self, processes: dict[str, LocalRobotProcess]
    ) -> None:
        """Record this exchange's local robot tools, and keep them across job resumes."""
        self.local_robot_processes = processes
        if self.storage is not None:
            await self.storage.set_value(
                self.runtime_id,
                STORAGE_NAMESPACE_EVENT_MAPPER,
                STORAGE_KEY_LOCAL_ROBOT_PROCESSES,
                processes,
            )

    async def load_local_robot_processes(self) -> None:
        """Restore the exchange's local robot tools after the job resumes."""
        if self.storage is None:
            return
        processes = await self.storage.get_value(
            self.runtime_id,
            STORAGE_NAMESPACE_EVENT_MAPPER,
            STORAGE_KEY_LOCAL_ROBOT_PROCESSES,
        )
        self.local_robot_processes = processes if isinstance(processes, dict) else {}

    async def map_server_fallback_start_events(
        self, local_tool_call_id: str, tool_name: str, tool_input: Any
    ) -> tuple[str, list[UiPathConversationMessageEvent]] | None:
        """startToolCall and executingToolCall for the server call that replaces a local call.

        Returns None when the server call was already started (the job replayed the resume) or
        the local call's message is unknown. The caller records the server call with
        ``record_server_fallback_call`` once it has sent these events.
        """
        if self.storage is None:
            return None
        if await self.get_server_fallback_call(local_tool_call_id) is not None:
            logger.info(
                "[local-robot] Server call for %s already started; not starting it again",
                local_tool_call_id,
            )
            return None
        message_id = await self.peek_message_id_for_tool_call(local_tool_call_id)
        if message_id is None:
            logger.warning(
                "[local-robot] No message for local tool call %s; not starting its server call",
                local_tool_call_id,
            )
            return None

        server_tool_call_id = server_fallback_tool_call_id(local_tool_call_id)
        server_tool_call = ToolCall(
            name=tool_name, args=tool_input or {}, id=server_tool_call_id
        )
        events = [
            self.map_tool_call_to_tool_call_start_event(message_id, server_tool_call),
            UiPathConversationMessageEvent(
                message_id=message_id,
                tool_call=UiPathConversationToolCallEvent(
                    tool_call_id=server_tool_call_id,
                    executing=UiPathConversationExecutingToolCallEvent(
                        input=tool_input,
                    ),
                ),
            ),
        ]
        return server_tool_call_id, events

    async def record_server_fallback_call(
        self, local_tool_call_id: str, server_tool_call_id: str
    ) -> None:
        """Remember the server call so its result ends it, and so it isn't started twice."""
        if self.storage is None:
            return
        async with self._storage_lock:
            calls = await self._get_server_fallback_calls()
            calls[local_tool_call_id] = server_tool_call_id
            await self.storage.set_value(
                self.runtime_id,
                STORAGE_NAMESPACE_EVENT_MAPPER,
                STORAGE_KEY_SERVER_FALLBACK_CALLS,
                calls,
            )

    async def get_server_fallback_call(self, local_tool_call_id: str) -> str | None:
        """The server call that replaced this local call, if the client couldn't run it."""
        if self.storage is None:
            return None
        return (await self._get_server_fallback_calls()).get(local_tool_call_id)

    async def _get_server_fallback_calls(self) -> dict[str, str]:
        assert self.storage is not None
        calls = await self.storage.get_value(
            self.runtime_id,
            STORAGE_NAMESPACE_EVENT_MAPPER,
            STORAGE_KEY_SERVER_FALLBACK_CALLS,
        )
        return dict(calls) if isinstance(calls, dict) else {}

    async def set_message_ids_for_tool_calls(self, message_ids: dict[str, str]) -> None:
        """Record the messages of the open tool calls, for a runtime that sends them itself."""
        if self.storage is None:
            return
        async with self._storage_lock:
            await self.storage.set_value(
                self.runtime_id,
                STORAGE_NAMESPACE_EVENT_MAPPER,
                STORAGE_KEY_TOOL_CALL_ID_TO_MESSAGE_ID_MAP,
                message_ids,
            )

    async def peek_message_id_for_tool_call(self, tool_call_id: str) -> str | None:
        """Look up the message ID for a tool call without removing it from storage.

        Used by ConversationalLocalRobot.executing_events, which needs the message ID to emit
        executingToolCall but must leave the mapping intact for the final tool completion.
        """
        if self.storage is None:
            return None
        async with self._storage_lock:
            tool_call_id_to_message_id_map: dict[
                str, str
            ] = await self.storage.get_value(
                self.runtime_id,
                STORAGE_NAMESPACE_EVENT_MAPPER,
                STORAGE_KEY_TOOL_CALL_ID_TO_MESSAGE_ID_MAP,
            )
            if tool_call_id_to_message_id_map is None:
                return None
            return tool_call_id_to_message_id_map.get(tool_call_id)

    async def get_message_id_for_tool_call(
        self, tool_call_id: str
    ) -> tuple[str | None, bool]:
        if self.storage is None:
            logger.error(
                f"attempt to lookup tool call id {tool_call_id} when no storage provided"
            )
            return None, False

        async with self._storage_lock:
            tool_call_id_to_message_id_map: dict[
                str, str
            ] = await self.storage.get_value(
                self.runtime_id,
                STORAGE_NAMESPACE_EVENT_MAPPER,
                STORAGE_KEY_TOOL_CALL_ID_TO_MESSAGE_ID_MAP,
            )

            if tool_call_id_to_message_id_map is None:
                logger.error(
                    f"attempt to lookup tool call id {tool_call_id} when no map present in storage"
                )
                return None, False

            message_id = tool_call_id_to_message_id_map.get(tool_call_id)
            if message_id is None:
                logger.error(
                    f"tool call to message map does not contain tool call id {tool_call_id}"
                )
                return None, False

            del tool_call_id_to_message_id_map[tool_call_id]

            await self.storage.set_value(
                self.runtime_id,
                STORAGE_NAMESPACE_EVENT_MAPPER,
                STORAGE_KEY_TOOL_CALL_ID_TO_MESSAGE_ID_MAP,
                tool_call_id_to_message_id_map,
            )

            is_last = message_id not in tool_call_id_to_message_id_map.values()

        return message_id, is_last

    def map_tool_call_to_tool_call_start_event(
        self,
        message_id: str,
        tool_call: ToolCall,
        *,
        require_confirmation: bool | None = None,
        input_schema: Any | None = None,
        is_client_side_tool: bool | None = None,
        output_schema: Any | None = None,
        local_execution: UiPathConversationLocalExecution | None = None,
    ) -> UiPathConversationMessageEvent:
        return UiPathConversationMessageEvent(
            message_id=message_id,
            tool_call=UiPathConversationToolCallEvent(
                tool_call_id=tool_call["id"],
                start=UiPathConversationToolCallStartEvent(
                    tool_name=tool_call["name"],
                    timestamp=self.get_timestamp(),
                    input=self._enrich_tool_call_input(tool_call["args"]),
                    require_confirmation=require_confirmation,
                    input_schema=input_schema,
                    is_client_side_tool=is_client_side_tool,
                    output_schema=output_schema,
                    local_execution=local_execution,
                ),
            ),
        )

    def _chunk_to_message_event(
        self, message_id: str, chunk: UiPathConversationContentPartChunkEvent
    ) -> UiPathConversationMessageEvent:
        return UiPathConversationMessageEvent(
            message_id=message_id,
            content_part=UiPathConversationContentPartEvent(
                content_part_id=self.get_content_part_id(message_id),
                chunk=chunk,
            ),
        )

    def map_to_message_start_event(
        self, message_id: str
    ) -> UiPathConversationMessageEvent:
        return UiPathConversationMessageEvent(
            message_id=message_id,
            start=UiPathConversationMessageStartEvent(
                role="assistant", timestamp=self.get_timestamp()
            ),
            content_part=UiPathConversationContentPartEvent(
                content_part_id=self.get_content_part_id(message_id),
                start=UiPathConversationContentPartStartEvent(
                    mime_type="text/markdown"
                ),
            ),
        )

    def map_to_message_end_event(
        self, message_id: str
    ) -> UiPathConversationMessageEvent:
        return UiPathConversationMessageEvent(
            message_id=message_id,
            end=UiPathConversationMessageEndEvent(),
        )

    def map_to_content_part_end_event(
        self, message_id: str
    ) -> UiPathConversationMessageEvent:
        return UiPathConversationMessageEvent(
            message_id=message_id,
            content_part=UiPathConversationContentPartEvent(
                content_part_id=self.get_content_part_id(message_id),
                end=UiPathConversationContentPartEndEvent(),
            ),
        )

    # Static methods for mapping langchain messages to uipath message types

    @staticmethod
    def map_langchain_messages_to_uipath_message_data_list(
        messages: list[AnyMessage], include_tool_results: bool = True
    ) -> list[UiPathConversationMessageData]:
        """Convert LangChain messages to UiPathConversationMessageData format. include_tool_results controls whether to include tool call results from ToolMessage instances in the output agent-messages."""

        # Build map of tool_call_id -> ToolMessage lookup, if tool-results should be included
        tool_messages_map = (
            UiPathChatMessagesMapper._build_langchain_tool_messages_map(messages)
            if include_tool_results
            else None
        )

        converted_messages: list[UiPathConversationMessageData] = []

        for message in messages:
            if isinstance(message, HumanMessage):
                converted_messages.append(
                    UiPathChatMessagesMapper._map_langchain_human_message_to_uipath_message_data(
                        message
                    )
                )
            elif isinstance(message, AIMessage):
                converted_messages.append(
                    UiPathChatMessagesMapper._map_langchain_ai_message_to_uipath_message_data(
                        message, tool_messages_map
                    )
                )

        return converted_messages

    @staticmethod
    def _build_langchain_tool_messages_map(
        messages: list[AnyMessage],
    ) -> dict[str, ToolMessage]:
        """Create mapping of tool_call_id -> ToolMessage for efficient lookup."""
        tool_map: dict[str, ToolMessage] = {}
        for msg in messages:
            if isinstance(msg, ToolMessage) and msg.tool_call_id:
                tool_map[msg.tool_call_id] = msg
        return tool_map

    @staticmethod
    def _parse_langchain_tool_result(content: Any) -> Any:
        """Attempt to parse JSON result back to dict (reverse of json.dumps)."""
        if not content or not isinstance(content, str):
            return content

        try:
            return json.loads(content)
        except (json.JSONDecodeError, TypeError):
            # Not valid JSON, return as string
            return content

    @staticmethod
    def _map_langchain_human_message_to_uipath_message_data(
        message: HumanMessage,
    ) -> UiPathConversationMessageData:
        """Convert HumanMessage to UiPathConversationMessageData."""

        text_content = UiPathChatMessagesMapper._extract_text(message.content)
        content_parts: list[UiPathConversationContentPartData] = []
        if text_content:
            content_parts.append(
                UiPathConversationContentPartData(
                    mime_type="text/plain",
                    data=UiPathInlineValue(inline=text_content),
                    citations=[],
                )
            )

        return UiPathConversationMessageData(
            role="user", content_parts=content_parts, tool_calls=[]
        )

    @staticmethod
    def _map_langchain_ai_message_to_uipath_message_data(
        message: AIMessage, tool_message_map: dict[str, ToolMessage] | None
    ) -> UiPathConversationMessageData:
        """Convert AIMessage to UiPathConversationMessageData with embedded tool-calls. When tool_message_map is passed in, tool results are matched by tool-call ID and included."""

        content_parts: list[UiPathConversationContentPartData] = []
        text_content = UiPathChatMessagesMapper._extract_text(message.content)
        if text_content:
            cleaned_text, citations = extract_citations_from_text(text_content)
            content_parts.append(
                UiPathConversationContentPartData(
                    mime_type="text/markdown",
                    data=UiPathInlineValue(inline=cleaned_text),
                    citations=citations,
                )
            )

        # Convert tool_calls
        uipath_tool_calls: list[UiPathConversationToolCallData] = []
        if message.tool_calls:
            for tool_call in message.tool_calls:
                uipath_tool_call = UiPathConversationToolCallData(
                    name=tool_call["name"], input=tool_call.get("args", {})
                )

                if tool_message_map and tool_call["id"]:
                    # Find corresponding ToolMessage and build tool-call result if found
                    tool_message = tool_message_map.get(tool_call["id"])
                    result = None
                    if tool_message:
                        # Parse JSON result back to dict
                        output = UiPathChatMessagesMapper._parse_langchain_tool_result(
                            tool_message.content
                        )
                        result = UiPathConversationToolCallResult(
                            output=output,
                            is_error=tool_message.status == "error",
                        )
                        uipath_tool_call.result = result

                uipath_tool_calls.append(uipath_tool_call)

        return UiPathConversationMessageData(
            role="assistant",
            content_parts=content_parts,
            tool_calls=uipath_tool_calls,
        )


__all__ = ["UiPathChatMessagesMapper"]
