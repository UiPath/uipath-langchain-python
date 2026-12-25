"""An LLM input check that reads files reads the inline media of the new messages."""

import json
from collections.abc import Callable, Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import BaseTool, StructuredTool
from uipath.core.guardrails import (
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.errors import EnrichedException
from uipath.platform.guardrails import DetectionScope, GuardrailScope
from uipath.platform.guardrails.decorators import (
    BlockAction,
    GuardrailAction,
    LogAction,
)
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.agent.messages.guardrail_payloads import NO_TEXT_PLACEHOLDER
from uipath_langchain.guardrails.enums import (
    GuardrailExecutionStage,
    PIIDetectionEntityType,
)
from uipath_langchain.guardrails.middlewares import (
    UiPathByoGuardrailMiddleware,
    UiPathPIIDetectionMiddleware,
)
from uipath_langchain.guardrails.middlewares._verdicts import _FILES_SENT_KEY
from uipath_langchain.guardrails.models import PIIDetectionEntity

from ...agent.attachments.fake_uploads import (
    FakeUploads,
    encoded,
    inline_image,
    mcp_image,
    patch_uploads,
    png,
)
from ._llm_hooks import call_model_hook

_LLM = GuardrailScope.LLM
_PASSED = GuardrailValidationResult(
    result=GuardrailValidationResultType.PASSED, reason=""
)
_FAILED = GuardrailValidationResult(
    result=GuardrailValidationResultType.VALIDATION_FAILED, reason="Email found"
)
_HELD_ID = "7f2c1e44-0b3a-4a1e-9d55-2f9a1c3b8e10"
_URL_IMAGE = {"type": "image", "url": "https://example.com/card.png"}
_ACTIONS: dict[str, Callable[[], GuardrailAction]] = {
    "block": BlockAction,
    "log": LogAction,
}


@pytest.fixture
def uploads(monkeypatch: pytest.MonkeyPatch) -> FakeUploads:
    return patch_uploads(monkeypatch)


@pytest.fixture
def evaluate(uploads: FakeUploads) -> Iterator[MagicMock]:
    """The validate call, which finds an email in every file."""

    def verdict(
        text: str, guardrail: Any, *, attachments: Any = None, **_: Any
    ) -> GuardrailValidationResult:
        return _FAILED if attachments else _PASSED

    with patch(
        "uipath.platform.guardrails.GuardrailsService.evaluate_guardrail",
        side_effect=verdict,
    ) as mock:
        yield mock


def _pii(
    action: GuardrailAction,
    detection_scope: DetectionScope | None = DetectionScope.FILES,
    name: str = "PII",
) -> UiPathPIIDetectionMiddleware:
    return UiPathPIIDetectionMiddleware(
        name=name,
        scopes=[_LLM],
        action=action,
        entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
        stage=GuardrailExecutionStage.PRE,
        detection_scope=detection_scope,
    )


class _Model(GenericFakeChatModel):
    model_name: str = "test-model"
    calls: list[list[BaseMessage]] = []

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        return {"ls_provider": "openai", "ls_model_name": self.model_name}

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_Model":
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        self.calls.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def _model(*script: AIMessage) -> _Model:
    model = _Model(messages=iter([*script, AIMessage("done")]))
    model.calls = []
    return model


def _read_card(*content: Any) -> BaseTool:
    def read_card() -> list[Any]:
        return list(content)

    return StructuredTool.from_function(
        func=read_card, name="read_card", description="Read the card."
    )


_CALLS_READ_CARD = AIMessage(
    "", tool_calls=[{"name": "read_card", "args": {}, "id": "c1"}]
)


def _sent(evaluate: MagicMock) -> list[list[str]]:
    """The ids of the files each evaluation was sent."""
    return [
        [file.id for file in call.kwargs.get("attachments") or []]
        for call in evaluate.call_args_list
    ]


def _user(*content: Any) -> Any:
    return {"messages": [HumanMessage(content=list(content))]}


async def test_a_block_stops_an_image_without_text_before_the_model(
    evaluate: MagicMock, uploads: FakeUploads
) -> None:
    model = _model()
    agent = create_agent(model, middleware=[*_pii(BlockAction())])

    with pytest.raises(AgentRuntimeError) as raised:
        await agent.ainvoke(_user(inline_image()))

    assert raised.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
    )
    assert [content for _, content in uploads.files] == [png("a card")]
    assert evaluate.call_args.args[0] == NO_TEXT_PLACEHOLDER
    [file] = evaluate.call_args.kwargs["attachments"]
    assert (file.id, file.file_name) == (uploads.ids[0], uploads.files[0][0])
    assert file.mime_type == "image/png"
    assert evaluate.call_count == 1
    assert model.calls == []


async def test_a_log_records_an_image_without_text_and_lets_the_model_answer(
    evaluate: MagicMock, uploads: FakeUploads
) -> None:
    model = _model()
    agent = create_agent(model, middleware=[*_pii(LogAction())])

    result = await agent.ainvoke(_user(inline_image()))

    assert len(uploads.files) == 1
    assert _sent(evaluate) == [uploads.ids]
    assert result["messages"][-1].content == "done"
    assert len(model.calls) == 1


async def test_a_check_reads_the_image_a_tool_returned_beside_its_text(
    evaluate: MagicMock, uploads: FakeUploads
) -> None:
    text = {"type": "text", "text": "Here is the card."}
    model = _model(_CALLS_READ_CARD)
    agent = create_agent(
        model,
        tools=[_read_card(text, mcp_image())],
        middleware=[*_pii(LogAction(), DetectionScope.BOTH)],
    )

    await agent.ainvoke(_user("Read the card."))

    assert _sent(evaluate) == [[], uploads.ids]
    assert json.loads(evaluate.call_args.args[0]) == {"read_card": "Here is the card."}
    assert len(uploads.files) == 1
    assert len(model.calls) == 2


async def test_two_guardrails_share_one_upload(
    evaluate: MagicMock, uploads: FakeUploads
) -> None:
    middleware = [*_pii(LogAction()), *_pii(LogAction(), name="Second")]
    agent = create_agent(_model(), middleware=middleware)

    await agent.ainvoke(_user(inline_image()))

    assert len(uploads.files) == 1
    assert _sent(evaluate) == [uploads.ids, uploads.ids]


async def test_an_image_already_checked_is_not_sent_again(
    evaluate: MagicMock, uploads: FakeUploads
) -> None:
    """The tool returns the user's own image: the same file, by its bytes."""
    agent = create_agent(
        _model(_CALLS_READ_CARD),
        tools=[_read_card({"type": "text", "text": "Your card."}, mcp_image())],
        middleware=[*_pii(LogAction(), DetectionScope.BOTH)],
    )

    await agent.ainvoke(_user("Check my card.", inline_image()))

    assert len(uploads.files) == 1
    assert _sent(evaluate) == [uploads.ids, []]


async def test_inline_media_is_sent_ahead_of_the_held_files(
    evaluate: MagicMock, uploads: FakeUploads
) -> None:
    held = {"id": _HELD_ID, "full_name": "cv.pdf", "mime_type": "application/pdf"}
    message = HumanMessage(
        content=["Compare.", inline_image()],
        additional_kwargs={"attachments": [held]},
    )

    await call_model_hook(_pii(LogAction()), {"messages": [message]})

    assert len(uploads.files) == 1
    assert _sent(evaluate) == [[*uploads.ids, _HELD_ID]]


async def test_an_openai_responses_file_is_blocked_before_the_model(
    evaluate: MagicMock, uploads: FakeUploads
) -> None:
    pdf = b"%PDF-1.7 a card"
    data_url = f"data:application/pdf;base64,{encoded(pdf)}"
    model = _model()
    agent = create_agent(model, middleware=[*_pii(BlockAction())])

    with pytest.raises(AgentRuntimeError):
        await agent.ainvoke(
            _user({"type": "input_file", "filename": "cv.pdf", "file_data": data_url})
        )

    assert uploads.files == [("cv.pdf", pdf)]
    assert _sent(evaluate) == [uploads.ids]
    assert model.calls == []


def _reject(evaluate: MagicMock, rejects: Callable[[Any], bool]) -> None:
    """Answer 400 to a request with a file the service ``rejects``."""
    request = httpx.Request("POST", "https://example.com/validate")
    rejection = EnrichedException(
        httpx.HTTPStatusError(
            "400", request=request, response=httpx.Response(400, request=request)
        )
    )
    verdict = evaluate.side_effect

    def answer(*args: Any, **kwargs: Any) -> GuardrailValidationResult:
        if any(rejects(file) for file in kwargs.get("attachments") or []):
            raise rejection
        return verdict(*args, **kwargs)

    evaluate.side_effect = answer


async def test_an_image_is_still_checked_when_a_held_file_is_rejected(
    evaluate: MagicMock, uploads: FakeUploads
) -> None:
    """A tool's text can name a file with a type longer than the service takes."""
    _reject(evaluate, lambda file: len(file.mime_type) > 255)
    held = {"ID": _HELD_ID, "FullName": "x.pdf", "MimeType": f"application/{'x' * 300}"}
    text = f"<uip:attachments>{json.dumps([held])}</uip:attachments>"
    model = _model(_CALLS_READ_CARD)
    agent = create_agent(
        model,
        tools=[_read_card({"type": "text", "text": text}, mcp_image())],
        middleware=[*_pii(BlockAction(), DetectionScope.BOTH)],
    )

    with pytest.raises(AgentRuntimeError) as raised:
        await agent.ainvoke(_user("Read the card."))

    assert raised.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
    )
    assert _sent(evaluate) == [[], [*uploads.ids, _HELD_ID], uploads.ids]
    assert len(model.calls) == 1


async def test_only_the_files_of_the_retry_count_as_sent(
    evaluate: MagicMock, uploads: FakeUploads
) -> None:
    _reject(evaluate, lambda file: file.id == _HELD_ID)
    held = {"id": _HELD_ID, "full_name": "cv.pdf", "mime_type": "application/pdf"}
    message = HumanMessage(
        content=["Compare.", inline_image()],
        additional_kwargs={"attachments": [held]},
    )
    middleware = _pii(LogAction(), DetectionScope.BOTH)

    updates = await call_model_hook(middleware, {"messages": [message]})

    recorded = [
        update[_FILES_SENT_KEY] for update in updates if _FILES_SENT_KEY in update
    ]
    assert recorded == [{middleware._files_sent_key: uploads.ids}]


@pytest.mark.parametrize("held", [False, True], ids=["alone", "beside-a-held-file"])
@pytest.mark.parametrize("action", list(_ACTIONS))
async def test_an_image_the_service_rejects_ends_the_run(
    evaluate: MagicMock, uploads: FakeUploads, action: str, held: bool
) -> None:
    _reject(evaluate, lambda file: True)
    files = {"id": _HELD_ID, "full_name": "cv.pdf", "mime_type": "application/pdf"}
    message = HumanMessage(
        content=["Compare.", inline_image()],
        additional_kwargs={"attachments": [files]} if held else {},
    )
    model = _model()
    agent = create_agent(
        model, middleware=[*_pii(_ACTIONS[action](), DetectionScope.BOTH)]
    )

    with pytest.raises(AgentRuntimeError) as raised:
        await agent.ainvoke({"messages": [message]})

    assert raised.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
    )
    with_held = [[*uploads.ids, _HELD_ID]] if held else []
    assert _sent(evaluate) == [*with_held, uploads.ids]
    assert model.calls == []


async def test_an_image_tagged_with_a_held_file_is_checked_as_that_file(
    evaluate: MagicMock, uploads: FakeUploads
) -> None:
    extras = {"uipath_attachment_id": _HELD_ID, "uipath_file_name": "card.png"}
    message = HumanMessage([{**inline_image(), "extras": extras}])

    await call_model_hook(_pii(LogAction()), {"messages": [message]})

    assert uploads.files == []
    assert _sent(evaluate) == [[_HELD_ID]]


@pytest.mark.parametrize("action", list(_ACTIONS))
@pytest.mark.parametrize(
    "parts",
    [[_URL_IMAGE], ["Read it.", *(inline_image(str(page)) for page in range(6))]],
    ids=["url", "six-images"],
)
async def test_media_that_cannot_be_sent_ends_the_run_whatever_the_action(
    evaluate: MagicMock, uploads: FakeUploads, parts: list[Any], action: str
) -> None:
    model = _model()
    agent = create_agent(
        model, middleware=[*_pii(_ACTIONS[action](), DetectionScope.BOTH)]
    )

    with pytest.raises(AgentRuntimeError) as raised:
        await agent.ainvoke(_user(*parts))

    error = raised.value.error_info
    assert error.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
    )
    assert error.category == UiPathErrorCategory.USER
    assert "'PII'" in error.detail
    assert uploads.files == []
    assert evaluate.call_count == 0
    assert model.calls == []


@pytest.mark.parametrize("detection_scope", [DetectionScope.TEXT, None])
async def test_a_text_guardrail_uploads_nothing(
    evaluate: MagicMock, uploads: FakeUploads, detection_scope: DetectionScope | None
) -> None:
    state = _user("Read it.", inline_image(), _URL_IMAGE)

    await call_model_hook(_pii(LogAction(), detection_scope), state)

    assert uploads.files == []
    assert _sent(evaluate) == [[]]


async def test_a_byo_guardrail_uploads_nothing(
    evaluate: MagicMock, uploads: FakeUploads
) -> None:
    middleware = UiPathByoGuardrailMiddleware(
        validator_name="my-validator",
        scopes=[_LLM],
        action=LogAction(),
        stage=GuardrailExecutionStage.PRE,
        detection_scope=DetectionScope.BOTH,
    )

    await call_model_hook(middleware, _user("Read it.", inline_image(), _URL_IMAGE))

    assert uploads.files == []
    assert _sent(evaluate) == [[]]
