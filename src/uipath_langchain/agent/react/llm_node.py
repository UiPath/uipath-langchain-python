"""LLM node for ReAct Agent graph."""

from abc import ABC, abstractmethod
from collections.abc import Container
from copy import deepcopy
from typing import Generic, Literal, NamedTuple, Sequence, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    ToolCall,
)
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import BaseModel
from uipath.agent.react import END_EXECUTION_TOOL, RAISE_ERROR_TOOL
from uipath.llm_client import UiPathAPIError, UiPathError
from uipath.llm_client.utils.exceptions import as_uipath_error
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.contracts.tool_call_streaming import (
    without_tool_call_streaming,
)
from uipath_langchain.chat.handlers import GeminiPayloadHandler, get_payload_handler
from uipath_langchain.chat.handlers.base import ModelPayloadHandler, ToolChoice
from uipath_langchain.chat.thinking import thinking_rejects_forced_tool_choice

from ..exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    max_iterations_error,
)
from ..exceptions.llm import (
    raise_for_llm_client_error,
    raise_for_provider_http_error,
)
from ..messages.message_utils import (
    GEMINI_ORIGINAL_ARGS,
    has_gemini_call_signature,
    json_values_equal,
    replace_tool_calls,
)
from ..tools.static_args import StaticArgsHandler, StaticArgsResolution
from .constants import DEFAULT_MAX_LLM_MESSAGES
from .conversational_forced_answer import with_answer_request
from .forced_extraction import build_extraction_call
from .no_forced_tool_choice import (
    finish_without_forcing,
    finishing_tool_call,
    output_fields,
    should_skip_forced_tool_choice,
)
from .types import FLOW_CONTROL_TOOLS, AgentGraphState
from .utils import (
    count_consecutive_tool_less_turns,
    should_defer_control_calls,
)


def filter_control_flow_tool_calls(
    tool_calls: list[ToolCall],
    tool_names: Container[str],
) -> list[ToolCall]:
    """Remove control flow tool calls only when regular tool calls exist alongside them.

    Control flow calls the model was not given are dropped first, unless that
    leaves no call. When only control flow tool calls are present and raise_error
    is among them, keep only the first raise_error (takes precedence over
    end_execution).

    Args:
        tool_calls: The tool calls of the model response.
        tool_names: The names of the tools given to the model.

    Returns:
        The tool calls to keep.
    """
    if len(tool_calls) <= 1:
        return tool_calls

    given_tool_calls = [
        tc
        for tc in tool_calls
        if tc.get("name") not in FLOW_CONTROL_TOOLS or tc.get("name") in tool_names
    ]
    # A turn with only unadvertised flow control calls still routes to UNKNOWN_TOOL.
    tool_calls = given_tool_calls or tool_calls

    non_control_flow_tool_calls = [
        tc for tc in tool_calls if tc.get("name") not in FLOW_CONTROL_TOOLS
    ]
    if not non_control_flow_tool_calls:
        raise_error_calls = [
            tc for tc in tool_calls if tc.get("name") == RAISE_ERROR_TOOL.name
        ]
        return raise_error_calls[:1] if raise_error_calls else tool_calls

    return non_control_flow_tool_calls


def _omit_invalid_tool_calls(message: AIMessage) -> AIMessage:
    """Drop malformed calls that the graph cannot answer."""
    content = message.content
    if isinstance(content, list):
        invalid_ids = {call["id"] for call in message.invalid_tool_calls} - {None}
        # OpenAI Responses also replays raw function calls from content.
        content = [
            block
            for block in content
            if not (
                isinstance(block, dict)
                and block.get("type") in ("function_call", "invalid_tool_call")
                and block.get("call_id", block.get("id")) in invalid_ids
            )
        ]
    return message.model_copy(update={"content": content, "invalid_tool_calls": []})


def _bind_gemini_batch(
    message: AIMessage, static_args: StaticArgsResolution
) -> AIMessage:
    """Bind execution inputs while retaining only arguments changed by binding."""
    # JSONPath bindings can update nested objects in place.
    bound = deepcopy(message.tool_calls)
    static_args.apply_to_response(bound)
    originals = {
        call["id"]: call["args"]
        for call, applied in zip(message.tool_calls, bound, strict=True)
        if call["id"] is not None
        and not json_values_equal(call["args"], applied["args"])
    }
    kwargs = message.additional_kwargs
    if originals:
        kwargs = {**kwargs, GEMINI_ORIGINAL_ARGS: originals}
    return message.model_copy(update={"tool_calls": bound, "additional_kwargs": kwargs})


def _gemini_replay(message: AnyMessage) -> AnyMessage:
    """Send Gemini its original call parts without changing graph state."""
    if (
        not isinstance(message, AIMessage)
        or GEMINI_ORIGINAL_ARGS not in message.additional_kwargs
    ):
        return message
    kwargs = dict(message.additional_kwargs)
    originals = kwargs.pop(GEMINI_ORIGINAL_ARGS)
    calls = [
        {**call, "args": originals[call["id"]]} if call["id"] in originals else call
        for call in message.tool_calls
    ]
    return message.model_copy(update={"tool_calls": calls, "additional_kwargs": kwargs})


async def _ainvoke(
    llm: Runnable[Sequence[AnyMessage], BaseMessage], messages: Sequence[AnyMessage]
) -> BaseMessage:
    try:
        return await llm.ainvoke(messages)
    except UiPathAPIError as e:
        # New LLM clients surface provider HTTP errors as a normalized UiPathAPIError directly.
        raise_for_provider_http_error(e)
    except UiPathError as e:
        raise_for_llm_client_error(e)
        raise
    except Exception as e:
        # Other chat models raise raw provider SDK exceptions.
        # Normalize via as_uipath_error and apply the same mapping when the error is HTTP-shaped; non-HTTP errors propagate.
        uipath_error = as_uipath_error(e)
        if isinstance(uipath_error, UiPathAPIError):
            raise_for_provider_http_error(uipath_error)
        raise


def _no_finishing_tool_call_error() -> AgentRuntimeError:
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.THINKING_LIMIT_EXCEEDED,
        title="Agent responded without calling a tool.",
        detail="The model answered without calling "
        + END_EXECUTION_TOOL.name
        + " or "
        + RAISE_ERROR_TOOL.name
        + ".",
        category=UiPathErrorCategory.SYSTEM,
    )


def _tool_less_turns_error() -> AgentRuntimeError:
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.THINKING_LIMIT_EXCEEDED,
        title="Agent kept responding without calling a tool.",
        detail="The model produced consecutive responses without tool calls "
        "even after the forced extraction retry. If you are using a BYOM "
        "configuration, verify your model deployment respects tool_choice.",
        category=UiPathErrorCategory.SYSTEM,
    )


StateT = TypeVar("StateT", bound=AgentGraphState)
InputT = TypeVar("InputT", bound=BaseModel)


class LLMCall(NamedTuple):
    """How a turn calls the model."""

    model: BaseChatModel
    messages: list[AnyMessage]
    handler: ModelPayloadHandler
    tool_choice: ToolChoice
    cacheable: bool = True


class LLMNode(ABC, Generic[StateT]):
    """One LLM turn. Subclasses decide the tool_choice."""

    defer_control_calls = True

    def __init__(
        self,
        model: BaseChatModel,
        tools: Sequence[BaseTool],
        input_schema: type[BaseModel] | None = None,
        llm_messages_limit: int = DEFAULT_MAX_LLM_MESSAGES,
        parallel_tool_calls: bool = True,
        strict_mode: bool = False,
        prompt_caching: bool = False,
    ):
        self.model = model
        self.tools = list(tools) if tools else []
        self.input_schema = input_schema
        self.llm_messages_limit = llm_messages_limit
        self.parallel_tool_calls = parallel_tool_calls
        self.strict_mode = strict_mode
        self.prompt_caching = prompt_caching
        self.payload_handler = get_payload_handler(model)
        self.static_args_handler = StaticArgsHandler()

    async def __call__(self, state: StateT) -> dict[str, list[AIMessage]]:
        messages: list[AnyMessage] = state.messages
        initial_count = state.inner_state.initial_message_count or 0
        agent_ai_messages = sum(
            1 for msg in messages[initial_count:] if isinstance(msg, AIMessage)
        )
        static_args = self.static_args_handler.resolution_from_state(
            state, self.input_schema or type(state)
        )

        preserve_gemini_args = self.defer_control_calls and isinstance(
            self.payload_handler, GeminiPayloadHandler
        )
        if preserve_gemini_args:
            messages = [_gemini_replay(message) for message in messages]
        tools = static_args.pin(self.tools)

        if agent_ai_messages > self.llm_messages_limit:
            raise max_iterations_error(self.llm_messages_limit)

        if agent_ai_messages == self.llm_messages_limit:
            return await self._on_max_iterations_reached(messages, tools)

        response = await self.get_response(messages, tools)

        defer_control_calls = self.defer_control_calls and should_defer_control_calls(
            response
        )
        response = self._filter_response_tool_calls(
            response, defer_control_calls=defer_control_calls
        )

        if preserve_gemini_args and (
            defer_control_calls or has_gemini_call_signature(response)
        ):
            response = _bind_gemini_batch(response, static_args)
        else:
            static_args.apply_to_response(response.tool_calls)
        return {"messages": [response]}

    def _filter_response_tool_calls(
        self, response: AIMessage, *, defer_control_calls: bool
    ) -> AIMessage:
        """Filter tool calls while preserving every valid call in deferred batches."""
        if defer_control_calls:
            if response.invalid_tool_calls:
                return _omit_invalid_tool_calls(response)
        elif response.tool_calls:
            filtered_tool_calls = filter_control_flow_tool_calls(
                response.tool_calls, {tool.name for tool in self.tools}
            )
            if len(filtered_tool_calls) != len(response.tool_calls):
                return replace_tool_calls(response, filtered_tool_calls)
        return response

    async def get_response(
        self, messages: list[AnyMessage], tools: Sequence[BaseTool]
    ) -> AIMessage:
        """The model's response for this turn."""
        return await self._invoke_model(self.prepare_call(messages), tools)

    async def _invoke_model(
        self, call: LLMCall, tools: Sequence[BaseTool]
    ) -> AIMessage:
        binding_kwargs = call.handler.get_tool_binding_kwargs(
            tools=tools,
            tool_choice=call.tool_choice,
            parallel_tool_calls=self.parallel_tool_calls,
            strict_mode=self.strict_mode,
        )
        messages = call.messages
        if self.prompt_caching and call.cacheable:
            messages, caching_kwargs = call.handler.apply_prompt_caching(messages)
            binding_kwargs.update(caching_kwargs)
        llm = call.model.bind_tools(tools, **binding_kwargs)

        response = await _ainvoke(llm, messages)
        if not isinstance(response, AIMessage):
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.LLM_INVALID_RESPONSE,
                title=f"LLM returned {type(response).__name__} invalid response.",
                detail="The language model returned an unexpected response type."
                "If you are using a BYOM configuration, verify your model deployment.",
                category=UiPathErrorCategory.SYSTEM,
            )

        self.payload_handler.check_stop_reason(response)
        return response

    async def _on_max_iterations_reached(
        self, messages: list[AnyMessage], tools: Sequence[BaseTool]
    ) -> dict[str, list[AIMessage]]:
        """What a turn does on reaching the max-iteration limit. Defaults to throwing an error."""
        raise max_iterations_error(self.llm_messages_limit)

    @abstractmethod
    def prepare_call(self, messages: list[AnyMessage]) -> LLMCall:
        """Model, messages, handler and tool_choice for this turn."""


class ConfigurableToolChoiceLLMNode(LLMNode[StateT]):
    """Allows configurable tool-choice. Used for autonomous agents without tools."""

    defer_control_calls = False

    def __init__(
        self,
        model: BaseChatModel,
        tools: Sequence[BaseTool],
        input_schema: type[BaseModel] | None = None,
        llm_messages_limit: int = DEFAULT_MAX_LLM_MESSAGES,
        parallel_tool_calls: bool = True,
        strict_mode: bool = False,
        tool_choice: Literal["auto", "any"] = "auto",
        prompt_caching: bool = False,
    ):
        super().__init__(
            model,
            tools,
            input_schema=input_schema,
            llm_messages_limit=llm_messages_limit,
            parallel_tool_calls=parallel_tool_calls,
            strict_mode=strict_mode,
            prompt_caching=prompt_caching,
        )
        self.tool_choice: Literal["auto", "any"] = tool_choice

    def prepare_call(self, messages: list[AnyMessage]) -> LLMCall:
        return LLMCall(
            self.model, messages, self.payload_handler, tool_choice=self.tool_choice
        )


class ConversationalLLMNode(LLMNode[StateT]):
    """Auto-decided tool-calling. When max-iterations are reached, forces a non-tool-calling response."""

    defer_control_calls = False

    def prepare_call(self, messages: list[AnyMessage]) -> LLMCall:
        return LLMCall(self.model, messages, self.payload_handler, tool_choice="auto")

    async def _on_max_iterations_reached(
        self, messages: list[AnyMessage], tools: Sequence[BaseTool]
    ) -> dict[str, list[AIMessage]]:
        """One uncounted call for a reply, with the tools bound but not callable."""

        # Pass both tool_choice="none" and also mark that any potential tool-calls should not
        # be streamed to the chat. This is extra insurance for models without tool_choice="none" support.
        call = LLMCall(
            without_tool_call_streaming(self.model),
            with_answer_request(messages),
            self.payload_handler,
            tool_choice="none",
        )
        reply = await self._invoke_model(call, tools)
        # Drop any potential tool-calls (some handlers may not support tool_choice "none").
        # Works in conjunction with `without_tool_call_streaming`, which prevents tool-call events
        # from being streamed as chat events.
        if reply.tool_calls:
            reply = replace_tool_calls(reply, [])
        return {"messages": [reply]}


class ForcedToolChoiceLLMNode(LLMNode[StateT]):
    """Forces tool_choice any every turn.

    Thinking models retry one stall with thinking off; a second stall fails the run.
    """

    def prepare_call(self, messages: list[AnyMessage]) -> LLMCall:
        consecutive_tool_less = count_consecutive_tool_less_turns(messages)
        if consecutive_tool_less > 1:
            raise _tool_less_turns_error()
        if thinking_rejects_forced_tool_choice(self.model) and consecutive_tool_less:
            call_model, call_messages = build_extraction_call(self.model, messages)
            return LLMCall(
                call_model,
                call_messages,
                get_payload_handler(call_model),
                tool_choice="any",
                cacheable=False,
            )
        return LLMCall(self.model, messages, self.payload_handler, tool_choice="any")


class AutoToolChoiceLLMNode(LLMNode[StateT]):
    """For models whose discovery details say shouldSkipForcedToolChoice: true.

    Runs on auto. A text answer gets one finish call; any other stall fails the run.
    The finish call doesn't count against llm_messages_limit: it belongs to the same
    turn and ends the run, so it can't loop.
    """

    def __init__(
        self,
        model: BaseChatModel,
        tools: Sequence[BaseTool],
        input_schema: type[BaseModel] | None = None,
        llm_messages_limit: int = DEFAULT_MAX_LLM_MESSAGES,
        parallel_tool_calls: bool = True,
        strict_mode: bool = False,
        prompt_caching: bool = False,
    ):
        super().__init__(
            model,
            tools,
            input_schema=input_schema,
            llm_messages_limit=llm_messages_limit,
            parallel_tool_calls=parallel_tool_calls,
            strict_mode=strict_mode,
            prompt_caching=prompt_caching,
        )
        self.output_fields = output_fields(self.tools)

    def prepare_call(self, messages: list[AnyMessage]) -> LLMCall:
        if count_consecutive_tool_less_turns(messages) > 0:
            raise _no_finishing_tool_call_error()
        return LLMCall(self.model, messages, self.payload_handler, tool_choice="auto")

    async def get_response(
        self, messages: list[AnyMessage], tools: Sequence[BaseTool]
    ) -> AIMessage:
        response = await super().get_response(messages, tools)
        if self.output_fields is None or response.tool_calls or not response.text:
            return response
        finishing_tools, finish_messages = finish_without_forcing(
            tools, messages, response
        )
        finish_call = LLMCall(
            self.model,
            finish_messages,
            self.payload_handler,
            tool_choice="auto",
            cacheable=False,
        )
        reply = await self._invoke_model(finish_call, finishing_tools)
        final = finishing_tool_call(reply, self.output_fields)
        if final is None:
            raise _no_finishing_tool_call_error()
        return final


def create_llm_node(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    input_schema: type[InputT] | None = None,
    is_conversational: bool = False,
    llm_messages_limit: int = DEFAULT_MAX_LLM_MESSAGES,
    tool_choice: Literal["auto", "any"] = "auto",
    parallel_tool_calls: bool = True,
    strict_mode: bool = False,
    prompt_caching: bool = False,
) -> LLMNode[AgentGraphState]:
    """Pick the LLM node for the agent and model.

    Conversational: ConversationalLLMNode. No tools, so nothing to force:
    ConfigurableToolChoiceLLMNode. Discovery says shouldSkipForcedToolChoice: true:
    AutoToolChoiceLLMNode. Otherwise: ForcedToolChoiceLLMNode.

    Args:
        model: The chat model to use
        tools: Available tools to bind
        input_schema: Agent input schema
        is_conversational: Whether this is a conversational agent
        llm_messages_limit: Maximum number of LLM turns allowed per execution; the
            AutoToolChoiceLLMNode's finish call and the ConversationalLLMNode's
            answer are part of their turn
        tool_choice: Tool choice for the ConfigurableToolChoiceLLMNode
        parallel_tool_calls: Allow parallel tool calls
        strict_mode: Validate tool call arguments
        prompt_caching: Mark the prompt prefix for provider caching
    """
    if is_conversational:
        return ConversationalLLMNode(
            model,
            tools,
            input_schema=input_schema,
            llm_messages_limit=llm_messages_limit,
            parallel_tool_calls=parallel_tool_calls,
            strict_mode=strict_mode,
            prompt_caching=prompt_caching,
        )
    if not tools:
        return ConfigurableToolChoiceLLMNode(
            model,
            tools,
            input_schema=input_schema,
            llm_messages_limit=llm_messages_limit,
            parallel_tool_calls=parallel_tool_calls,
            strict_mode=strict_mode,
            tool_choice=tool_choice,
            prompt_caching=prompt_caching,
        )
    if should_skip_forced_tool_choice(model):
        return AutoToolChoiceLLMNode(
            model,
            tools,
            input_schema=input_schema,
            llm_messages_limit=llm_messages_limit,
            parallel_tool_calls=parallel_tool_calls,
            strict_mode=strict_mode,
            prompt_caching=prompt_caching,
        )
    return ForcedToolChoiceLLMNode(
        model,
        tools,
        input_schema=input_schema,
        llm_messages_limit=llm_messages_limit,
        parallel_tool_calls=parallel_tool_calls,
        strict_mode=strict_mode,
        prompt_caching=prompt_caching,
    )
