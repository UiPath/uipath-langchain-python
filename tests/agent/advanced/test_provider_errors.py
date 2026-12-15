"""Model-call errors on the advanced agent map the way the standard agent maps them."""

import asyncio
from collections.abc import Iterator
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import httpx
import openai
import pytest
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain.agents.structured_output import (
    AutoStrategy,
    OutputToolBinding,
    ToolStrategy,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langchain_google_genai import ChatGoogleGenerativeAI
from uipath.llm_client import UiPathAPIError, UiPathError, UiPathLLMErrorCode
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.advanced.agent import (
    _ProviderErrorMiddleware,
    create_advanced_agent,
)
from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)
from uipath_langchain.chat.vertex import UiPathChatGoogleGenerativeAI

OUTPUT_SCHEMA = {
    "title": "end_execution",
    "description": "Return the final output.",
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}

PROVIDER_MESSAGE = (
    "The model returned the following errors: \\u0060temperature\\u0060 may only "
    "be set to 1 when thinking is enabled."
)


def _http_400() -> httpx.Response:
    """The gateway's 400 for thinking with temperature 0.5, backticks escaped."""
    return httpx.Response(
        400,
        request=httpx.Request("POST", "http://gateway/"),
        text='{"message":"' + PROVIDER_MESSAGE + '"}',
        headers={"content-type": "application/json"},
    )


class _ScriptedModel(GenericFakeChatModel):
    """Replies from a script whose items may be exceptions to raise instead."""

    script: Iterator[AIMessage | BaseException]
    calls: list[list[BaseMessage]] = []

    def bind_tools(self, tools: Any, **kwargs: Any) -> BaseChatModel:
        return self

    def _generate(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> ChatResult:
        self.calls.append(list(messages))
        item = next(self.script)
        if isinstance(item, BaseException):
            raise item
        return ChatResult(generations=[ChatGeneration(message=item)])


def _model(*script: AIMessage | BaseException) -> _ScriptedModel:
    return _ScriptedModel(messages=iter([]), script=iter(script), calls=[])


def _run(model: BaseChatModel, *, map_provider_errors: bool = True) -> dict[str, Any]:
    graph = create_advanced_agent(
        model=model,
        response_format=ToolStrategy(OUTPUT_SCHEMA),
        map_provider_errors=map_provider_errors,
    )
    return asyncio.run(graph.ainvoke({"messages": [{"role": "user", "content": "go"}]}))


def _end(answer: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": "end_execution", "args": {"answer": answer}, "id": "e"}],
    )


def _delegate() -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "task",
                "args": {"description": "work", "subagent_type": "general-purpose"},
                "id": "delegate",
            }
        ],
    )


def test_a_provider_400_is_a_user_error_without_the_provider_body() -> None:
    with pytest.raises(AgentRuntimeError) as error:
        _run(_model(UiPathAPIError.from_response(_http_400())))

    info = error.value.error_info
    assert info.code.endswith(AgentRuntimeErrorCode.LLM_PROVIDER_BAD_REQUEST.value)
    assert info.category == UiPathErrorCategory.USER
    assert info.status == 400
    assert "u0060" not in info.detail


def test_a_raw_provider_sdk_400_is_mapped_too() -> None:
    raw = openai.BadRequestError(
        "Bad Request", response=_http_400(), body={"message": PROVIDER_MESSAGE}
    )

    with pytest.raises(AgentRuntimeError) as error:
        _run(_model(raw))

    assert error.value.error_info.code.endswith(
        AgentRuntimeErrorCode.LLM_PROVIDER_BAD_REQUEST.value
    )


def test_a_subagent_400_reaches_the_main_agent_mapped() -> None:
    model = _model(_delegate(), UiPathAPIError.from_response(_http_400()), _end("done"))

    result = _run(model)

    assert result["structured_response"] == {"answer": "done"}
    report = next(
        m for m in model.calls[2] if isinstance(m, ToolMessage) and m.name == "task"
    )
    assert "Review the agent's model settings" in str(report.content)
    assert "u0060" not in str(report.content)


def test_an_unmapped_error_propagates_unchanged() -> None:
    with pytest.raises(ValueError, match="boom"):
        _run(_model(ValueError("boom")))


def _guardrail_block() -> UiPathAPIError:
    """The gateway's AI Trust Layer block: a 400 with error code 3040."""
    return UiPathAPIError.from_response(
        httpx.Response(
            400,
            request=httpx.Request("POST", "http://gateway/"),
            json={"message": "Request rejected due to Centralized guardrails"},
            headers={"X-UiPath-LlmGateway-ErrorCode": "3040"},
        )
    )


def test_a_guardrail_block_ends_the_run_as_a_violation() -> None:
    with pytest.raises(AgentRuntimeError) as error:
        _run(_model(_guardrail_block()))

    assert error.value.error_info.code.endswith(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION.value
    )


def test_a_guardrail_block_in_a_subagent_ends_the_run_too() -> None:
    """Like the standard agent: the main model does not get to work around it."""
    model = _model(_delegate(), _guardrail_block(), _end("done"))

    with pytest.raises(AgentRuntimeError) as error:
        _run(model)

    assert error.value.error_info.code.endswith(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION.value
    )
    assert len(model.calls) == 2


def test_an_unsupported_attachment_is_a_file_error() -> None:
    with pytest.raises(AgentRuntimeError) as error:
        _run(
            _model(
                UiPathError(
                    error_code=UiPathLLMErrorCode.UNSUPPORTED_MIME_TYPE,
                    detail="Unsupported MIME type: application/x-foo",
                )
            )
        )

    assert error.value.error_info.code.endswith(AgentRuntimeErrorCode.FILE_ERROR.value)


def test_an_error_already_mapped_below_is_not_mapped_again() -> None:
    mapped = AgentRuntimeError(
        code=AgentRuntimeErrorCode.LLM_INVALID_RESPONSE,
        title="The model did not return a final answer.",
        detail="detail",
    )
    mapped.__cause__ = UiPathAPIError.from_response(_http_400())

    with pytest.raises(AgentRuntimeError) as error:
        _run(_model(mapped))

    assert error.value is mapped


def _nested_schema(depth: int) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "string"}
    for i in range(depth):
        schema = {"type": "object", "properties": {f"group{i}": schema}}
    return schema


@pytest.mark.parametrize("strategy", [ToolStrategy, AutoStrategy])
@pytest.mark.parametrize("unforced", [False, True])
@pytest.mark.parametrize("include_record", [False, True])
async def test_gemini_400_includes_bound_output_tools(
    unforced: bool,
    include_record: bool,
    strategy: type[ToolStrategy[Any]] | type[AutoStrategy[Any]],
) -> None:
    model = UiPathChatGoogleGenerativeAI.model_construct(
        model="gemini-2.5-pro",
        model_name="gemini-2.5-pro",
        model_details={"shouldSkipForcedToolChoice": unforced},
        client_settings=Mock(),
    )
    record = StructuredTool(
        name="Insert_Record",
        description="Insert a record.",
        args_schema=_nested_schema(9),
    )
    graph = create_advanced_agent(
        model=model,
        tools=[record] if include_record else [],
        response_format=strategy({"title": "end_execution", **_nested_schema(6)}),
        unforced_tool_choice=unforced,
        map_provider_errors=True,
    )
    with (
        patch.object(
            type(model),
            "ainvoke",
            side_effect=UiPathAPIError.from_response(_http_400()),
        ) as invoke,
        pytest.raises(AgentRuntimeError) as error,
    ):
        await graph.ainvoke({"messages": [{"role": "user", "content": "go"}]})

    invoke.assert_awaited_once()
    kwargs = invoke.call_args.kwargs
    assert kwargs["tool_choice"] == ("auto" if unforced else "any")
    names = [tool["function"]["name"] for tool in kwargs["tools"]]
    detail = error.value.error_info.detail
    assert names.count("end_execution") == 1
    assert detail.count("'end_execution'") == 1
    if include_record:
        assert "'Insert_Record' (9 levels)" in detail
        assert "'end_execution' (6 levels)" in detail
        assert (detail.index("Insert_Record") < detail.index("end_execution")) == (
            names.index("Insert_Record") < names.index("end_execution")
        )
    else:
        assert "'end_execution' is nested 6 levels deep" in detail


async def test_auto_strategy_native_output_is_not_a_gemini_tool() -> None:
    model = UiPathChatGoogleGenerativeAI.model_construct(
        model="gemini-3.1-pro-preview",
        model_name="gemini-3.1-pro-preview",
        profile={"structured_output": True},
        client_settings=Mock(),
    )
    graph = create_advanced_agent(
        model=model,
        response_format=AutoStrategy({"title": "end_execution", **_nested_schema(6)}),
        map_provider_errors=True,
    )
    with (
        patch.object(
            type(model),
            "ainvoke",
            side_effect=UiPathAPIError.from_response(_http_400()),
        ) as invoke,
        pytest.raises(AgentRuntimeError) as error,
    ):
        await graph.ainvoke({"messages": [{"role": "user", "content": "go"}]})

    invoke.assert_awaited_once()
    kwargs = invoke.call_args.kwargs
    assert "response_format" in kwargs
    assert all(t["function"]["name"] != "end_execution" for t in kwargs["tools"])
    assert "Review the agent's model settings" in error.value.error_info.detail


def test_auto_strategy_does_not_invent_a_tool_name_for_untitled_output() -> None:
    request = ModelRequest(
        model=ChatGoogleGenerativeAI.model_construct(model="gemini-2.5-pro"),
        messages=[],
        tools=[
            StructuredTool(
                name="Insert_Record",
                description="Insert a record.",
                args_schema=_nested_schema(9),
            )
        ],
        response_format=AutoStrategy(_nested_schema(6)),
    )
    middleware = _ProviderErrorMiddleware()
    handler = Mock(side_effect=UiPathAPIError.from_response(_http_400()))
    with pytest.raises(AgentRuntimeError) as error:
        middleware.wrap_model_call(request, handler)
    assert "'Insert_Record' is nested 9 levels deep" in error.value.error_info.detail
    assert "response_format_" not in error.value.error_info.detail


def test_specific_gemini_400_does_not_rebuild_output_tools() -> None:
    request = ModelRequest(
        model=ChatGoogleGenerativeAI.model_construct(model="gemini-2.5-pro"),
        messages=[],
        response_format=ToolStrategy(OUTPUT_SCHEMA),
    )
    middleware = _ProviderErrorMiddleware()
    handler = Mock(side_effect=_guardrail_block())
    with (
        patch.object(OutputToolBinding, "from_schema_spec") as bind,
        pytest.raises(AgentRuntimeError) as error,
    ):
        middleware.wrap_model_call(request, handler)

    bind.assert_not_called()
    assert error.value.error_info.code.endswith(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION.value
    )


@pytest.mark.parametrize("sync", [True, False])
async def test_gemini_400_names_the_offered_tool(sync: bool) -> None:
    schema = _nested_schema(9)
    request = ModelRequest(
        model=ChatGoogleGenerativeAI.model_construct(model="gemini-2.5-pro"),
        messages=[],
        tools=[
            {
                "type": "function",
                "function": {"name": "Insert_Record", "parameters": schema},
            }
        ],
    )
    middleware = _ProviderErrorMiddleware()
    response = _http_400()
    if sync:
        handler = Mock(side_effect=UiPathAPIError.from_response(response))
        with pytest.raises(AgentRuntimeError) as error:
            middleware.wrap_model_call(request, handler)
    else:
        raw = httpx.HTTPStatusError(
            "Bad Request", request=response.request, response=response
        )
        async_handler = AsyncMock(side_effect=raw)
        with pytest.raises(AgentRuntimeError) as error:
            await middleware.awrap_model_call(request, async_handler)

    assert "'Insert_Record' is nested 9 levels deep" in error.value.error_info.detail
    assert "u0060" not in error.value.error_info.detail


def test_the_sync_path_maps_too() -> None:
    def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
        raise UiPathAPIError.from_response(_http_400())

    request = ModelRequest(model=_model(), messages=[], tools=[])

    with pytest.raises(AgentRuntimeError) as error:
        _ProviderErrorMiddleware().wrap_model_call(request, handler)

    assert error.value.error_info.code.endswith(
        AgentRuntimeErrorCode.LLM_PROVIDER_BAD_REQUEST.value
    )


def test_without_the_flag_errors_reach_the_runtime_unmapped_as_before() -> None:
    """Existing advanced agents keep today's errors until the feature flag is on."""
    with pytest.raises(UiPathAPIError):
        _run(
            _model(UiPathAPIError.from_response(_http_400())), map_provider_errors=False
        )


def test_without_the_flag_a_subagent_guardrail_block_goes_back_to_the_model() -> None:
    model = _model(_delegate(), _guardrail_block(), _end("done"))

    result = _run(model, map_provider_errors=False)

    assert result["structured_response"] == {"answer": "done"}
