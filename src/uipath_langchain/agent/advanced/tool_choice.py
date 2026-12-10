"""Structured output for the advanced main agent on models that reject forcing.

create_agent binds tool_choice="any" on every call that carries a ToolStrategy,
and some models (Opus 5.5, Sonnet 5.5) answer any forced tool choice with a 400.
Claude with thinking on can't take one either: Bedrock answers it with a 400 and
langchain_anthropic drops it. For those, the call goes out with no response_format
and the output tool bound as a plain tool on "auto", and the structured response
is built here the way create_agent builds it for a ToolStrategy
(langchain.agents.factory, the ToolStrategy branch of the model node's output
handling).

Only that path's default behavior is mirrored: JSON-schema dict schemas, which
parse without validation, and handle_errors=True for several output calls.

A thinking model's reply that ends without a tool call is retried with thinking
off and forced, like the standard agent's llm node. When the retry answers, the
text reply stays in the history before the retry's answer, so the loop step counts
as two iterations the way the standard agent counts it. A thinking reply cut off by
a faulty stop reason fails with that error instead of being retried.
"""

from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents import factory as langchain_factory
from langchain.agents.factory import STRUCTURED_OUTPUT_ERROR_TEMPLATE
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
)
from langchain.agents.structured_output import (
    AutoStrategy,
    MultipleStructuredOutputsError,
    OutputToolBinding,
    ToolStrategy,
)
from langchain_core.messages import AIMessage, ToolCall, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from uipath_langchain.agent.react.forced_extraction import build_extraction_call
from uipath_langchain.agent.react.no_forced_tool_choice import (
    should_skip_forced_tool_choice,
)
from uipath_langchain.chat.handlers import get_payload_handler
from uipath_langchain.chat.thinking import thinking_rejects_forced_tool_choice


def _auto_strategy_uses_a_tool(request: ModelRequest[Any]) -> bool:
    """Whether create_agent turns this request's AutoStrategy into a ToolStrategy.

    Asks langchain's private ``_supports_provider_strategy``. If a langchain
    release removes it or changes its signature, the AutoStrategy is left as it
    is, as before ToolChoiceMiddleware handled it.
    """
    supports_provider_strategy = getattr(
        langchain_factory, "_supports_provider_strategy", None
    )
    if supports_provider_strategy is None:
        return False
    try:
        return not supports_provider_strategy(request.model, tools=request.tools)
    except TypeError:
        return False


def _tool_messages(calls: list[ToolCall], content: str) -> list[ToolMessage]:
    return [
        ToolMessage(content=content, tool_call_id=call["id"], name=call["name"])
        for call in calls
    ]


class ToolChoiceMiddleware(AgentMiddleware[AgentState[Any], Any]):
    """Send a structured-output call unforced when the model rejects forcing.

    ``skip_forced`` covers models whose discovery details say
    ``shouldSkipForcedToolChoice``; ``thinking`` covers models with thinking on,
    whose text reply gets one forced retry with thinking off. A
    ``shouldSkipForcedToolChoice`` model never gets that retry, even with thinking
    on, and stays forced when ``skip_forced`` is off.

    An ``AutoStrategy``, which the code interpreter's ``task()`` passes, counts as
    the ``ToolStrategy`` create_agent would turn it into when the model has no
    provider structured output.

    Sits inside ``_PayloadHandlerMiddleware``, so that middleware still sees the
    ToolStrategy and nudges a loop step that still ends without the output tool;
    the calls of its retry then replace this one's in the history. A loop step can
    so make up to four model calls under one iteration budget check, and the
    history keeps, and the budget counts, at most two of its AI messages (see
    ``create_advanced_agent`` on ``max_iterations``). Needs the graph to be built
    with the ToolStrategy: create_agent's routing and its structured_response
    state come from it, and this only rewrites each call.
    """

    def __init__(self, *, skip_forced: bool = True, thinking: bool = False) -> None:
        self.skip_forced = skip_forced
        self.thinking = thinking

    def _bindings(
        self, request: ModelRequest[Any]
    ) -> tuple[ToolStrategy[Any], dict[str, OutputToolBinding[Any]], bool] | None:
        strategy = request.response_format
        if isinstance(strategy, AutoStrategy) and _auto_strategy_uses_a_tool(request):
            strategy = ToolStrategy(schema=strategy.schema)
        if not isinstance(strategy, ToolStrategy):
            return None
        if should_skip_forced_tool_choice(request.model):
            if not self.skip_forced:
                return None
            retry_forced = False
        elif self.thinking and thinking_rejects_forced_tool_choice(request.model):
            retry_forced = True
        else:
            return None
        return (
            strategy,
            {
                spec.name: OutputToolBinding.from_schema_spec(spec)
                for spec in strategy.schema_specs
            },
            retry_forced,
        )

    @staticmethod
    def _unforced(
        request: ModelRequest[Any], bindings: dict[str, OutputToolBinding[Any]]
    ) -> ModelRequest[Any]:
        output_tools = [convert_to_openai_tool(b.tool) for b in bindings.values()]
        return request.override(
            response_format=None,
            tools=[*output_tools, *request.tools],
            tool_choice="auto",
        )

    @staticmethod
    def _stalled(response: ModelResponse[Any]) -> bool:
        reply = next(
            (m for m in reversed(response.result) if isinstance(m, AIMessage)), None
        )
        return reply is not None and not reply.tool_calls

    @staticmethod
    def _check_stop_reason(
        request: ModelRequest[Any], response: ModelResponse[Any]
    ) -> None:
        handler = get_payload_handler(request.model)
        for message in response.result:
            if isinstance(message, AIMessage):
                handler.check_stop_reason(message)

    @classmethod
    def _forced_retry(
        cls,
        request: ModelRequest[Any],
        bindings: dict[str, OutputToolBinding[Any]],
        response: ModelResponse[Any],
    ) -> ModelRequest[Any]:
        replies = [m for m in response.result if isinstance(m, AIMessage)]
        model, messages = build_extraction_call(
            request.model, [*request.messages, *replies]
        )
        return cls._unforced(
            request.override(model=model, messages=messages), bindings
        ).override(tool_choice="any")

    @staticmethod
    def _after_stall(
        stalled: ModelResponse[Any], retried: ModelResponse[Any]
    ) -> ModelResponse[Any]:
        return ModelResponse(
            result=[*stalled.result, *retried.result],
            structured_response=retried.structured_response,
        )

    @staticmethod
    def _structured(
        response: ModelResponse[Any],
        strategy: ToolStrategy[Any],
        bindings: dict[str, OutputToolBinding[Any]],
    ) -> ModelResponse[Any]:
        output = next(
            (m for m in reversed(response.result) if isinstance(m, AIMessage)), None
        )
        calls = (
            [c for c in output.tool_calls if c["name"] in bindings] if output else []
        )
        if not output or not calls:
            return response
        if len(calls) > 1:
            error = MultipleStructuredOutputsError([c["name"] for c in calls], output)
            content = STRUCTURED_OUTPUT_ERROR_TEMPLATE.format(error=str(error))
            return ModelResponse(
                result=[*response.result, *_tool_messages(calls, content)]
            )
        structured = bindings[calls[0]["name"]].parse(calls[0]["args"])
        content = (
            strategy.tool_message_content
            or f"Returning structured response: {structured}"
        )
        return ModelResponse(
            result=[*response.result, *_tool_messages(calls, content)],
            structured_response=structured,
        )

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        found = self._bindings(request)
        if found is None:
            return handler(request)
        strategy, bindings, retry_forced = found
        response = handler(self._unforced(request, bindings))
        if retry_forced and self._stalled(response):
            self._check_stop_reason(request, response)
            retried = handler(self._forced_retry(request, bindings, response))
            response = self._after_stall(response, retried)
        return self._structured(response, strategy, bindings)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        found = self._bindings(request)
        if found is None:
            return await handler(request)
        strategy, bindings, retry_forced = found
        response = await handler(self._unforced(request, bindings))
        if retry_forced and self._stalled(response):
            self._check_stop_reason(request, response)
            retried = await handler(self._forced_retry(request, bindings, response))
            response = self._after_stall(response, retried)
        return self._structured(response, strategy, bindings)
