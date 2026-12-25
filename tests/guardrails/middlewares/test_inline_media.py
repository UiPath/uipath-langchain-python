"""An LLM input check that reads files gets the inline media of the new messages."""

from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from uipath.core.guardrails import (
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.guardrails import DetectionScope, GuardrailScope
from uipath.platform.guardrails.decorators import (
    BlockAction,
    GuardrailAction,
    LogAction,
)

from tests.agent.attachments.fake_uploads import (
    UNSENDABLE,
    FakeUploads,
    b64,
    image_block,
    patch_uploads,
    png,
)
from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.guardrails import render_attachments_block
from uipath_langchain.guardrails.enums import (
    GuardrailExecutionStage,
    PIIDetectionEntityType,
)
from uipath_langchain.guardrails.middlewares import (
    UiPathByoGuardrailMiddleware,
    UiPathPIIDetectionMiddleware,
    _base,
)
from uipath_langchain.guardrails.middlewares._verdicts import _FILES_SENT_KEY
from uipath_langchain.guardrails.models import PIIDetectionEntity

from ._llm_hooks import call_model_hook

_PASSED = GuardrailValidationResult(
    result=GuardrailValidationResultType.PASSED, reason=""
)
# A Log check runs in the model call, a Block one in the node before it.
_ACTIONS: list[Any] = [LogAction(), BlockAction()]


@pytest.fixture
def orchestrator(monkeypatch: pytest.MonkeyPatch) -> FakeUploads:
    return patch_uploads(monkeypatch)


@pytest.fixture
def evaluate(orchestrator: FakeUploads) -> Iterator[MagicMock]:
    with patch(
        "uipath.platform.guardrails.GuardrailsService.evaluate_guardrail",
        return_value=_PASSED,
    ) as mock:
        yield mock


def _pii(
    action: GuardrailAction,
    detection_scope: DetectionScope = DetectionScope.FILES,
    name: str = "Files check",
) -> UiPathPIIDetectionMiddleware:
    return UiPathPIIDetectionMiddleware(
        name=name,
        scopes=[GuardrailScope.LLM],
        action=action,
        entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
        stage=GuardrailExecutionStage.PRE,
        detection_scope=detection_scope,
    )


def _byo(action: GuardrailAction) -> UiPathByoGuardrailMiddleware:
    return UiPathByoGuardrailMiddleware(
        validator_name="mine",
        scopes=[GuardrailScope.LLM],
        action=action,
        stage=GuardrailExecutionStage.PRE,
        detection_scope=DetectionScope.FILES,
    )


def _user(*parts: Any) -> dict[str, Any]:
    return {"messages": [HumanMessage(content=list(parts))]}


def _sent(call: Any) -> list[str]:
    return [a.id for a in call.kwargs.get("attachments") or []]


def _held(*ids: str) -> dict[str, str]:
    files = [
        {"id": key, "full_name": "cv.pdf", "mime_type": "application/pdf"}
        for key in ids
    ]
    return {"type": "text", "text": render_attachments_block(files)}


async def _error(middleware: Any, state: dict[str, Any]) -> AgentRuntimeError:
    with pytest.raises(AgentRuntimeError) as raised:
        await call_model_hook(middleware, state)
    assert raised.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
    )
    return raised.value


@pytest.mark.parametrize("action", _ACTIONS, ids=["log", "block"])
class TestBothChecks:
    async def test_an_image_beside_a_tool_results_text_is_checked(
        self, orchestrator: FakeUploads, evaluate: MagicMock, action: Any
    ) -> None:
        image = {"type": "image", "data": b64(png()), "mimeType": "image/png"}
        call = {"name": "read_card", "args": {}, "id": "c1"}
        text = {"type": "text", "text": "The card."}
        messages = [
            HumanMessage("Read the card."),
            AIMessage(content="", tool_calls=[call]),
            ToolMessage(content=[text, image], name="read_card", tool_call_id="c1"),
        ]

        updates = await call_model_hook(_pii(action), {"messages": messages})

        [evaluated] = evaluate.call_args_list
        assert evaluated.args[0] == '{"read_card": "The card."}'
        assert _sent(evaluated) == orchestrator.ids
        assert len(orchestrator.uploads) == 1
        [record] = [u[_FILES_SENT_KEY] for u in updates if _FILES_SENT_KEY in u]
        assert list(record.values()) == [orchestrator.ids]

    @pytest.mark.parametrize(
        "image",
        [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64(png())}"},
                "cache_control": {"type": "ephemeral"},
            },
            {**image_block(png()), "base64": "", "data": b64(png())},
        ],
        ids=["openai-chat-with-extra-keys", "empty-base64-beside-data"],
    )
    async def test_an_image_the_model_can_read_is_checked(
        self,
        orchestrator: FakeUploads,
        evaluate: MagicMock,
        action: Any,
        image: dict[str, Any],
    ) -> None:
        await call_model_hook(_pii(action), _user(image))

        assert [upload.content for upload in orchestrator.uploads] == [png()]
        assert _sent(evaluate.call_args) == orchestrator.ids

    @pytest.mark.parametrize("media", UNSENDABLE.values(), ids=UNSENDABLE.keys())
    async def test_media_without_bytes_ends_the_run_of_a_files_check_only(
        self,
        orchestrator: FakeUploads,
        evaluate: MagicMock,
        action: Any,
        media: dict[str, Any],
    ) -> None:
        state = _user({"type": "text", "text": "Read this."}, media)

        error = await _error(_pii(action), state)

        assert "'Files check'" in error.error_info.detail
        assert "secret" not in str(error.error_info)
        evaluate.assert_not_called()
        await call_model_hook(_pii(action, DetectionScope.TEXT), state)
        await call_model_hook(_byo(action), state)
        assert [_sent(call) for call in evaluate.call_args_list] == [[], []]
        assert orchestrator.uploads == []

    async def test_six_images_end_the_run(
        self, orchestrator: FakeUploads, evaluate: MagicMock, action: Any
    ) -> None:
        images = [image_block(png(str(number))) for number in range(6)]

        await _error(_pii(action), _user(*images))

        evaluate.assert_not_called()
        assert orchestrator.uploads == []

    async def test_a_failed_upload_ends_the_run(
        self, orchestrator: FakeUploads, evaluate: MagicMock, action: Any
    ) -> None:
        orchestrator.upload_error = RuntimeError("storage is down")

        error = await _error(_pii(action), _user(image_block(png())))

        assert error.__cause__ is orchestrator.upload_error
        evaluate.assert_not_called()

    async def test_only_the_image_of_a_held_file_is_sent_without_an_upload(
        self, orchestrator: FakeUploads, evaluate: MagicMock, action: Any
    ) -> None:
        held = str(uuid4())
        tagged = image_block(
            png("held"), uipath_attachment_id=held, uipath_file_name="held.png"
        )

        await call_model_hook(_pii(action), _user(tagged, image_block(png("untagged"))))

        assert [u.content for u in orchestrator.uploads] == [png("untagged")]
        assert _sent(evaluate.call_args) == [*orchestrator.ids, held]

    async def test_inline_media_goes_ahead_of_the_held_files(
        self, orchestrator: FakeUploads, evaluate: MagicMock, action: Any
    ) -> None:
        held = [str(uuid4()) for _ in range(5)]
        middleware = _pii(action)
        state = _user(_held(*held), image_block(png()))

        updates = await call_model_hook(middleware, state)
        [record] = [u[_FILES_SENT_KEY] for u in updates if _FILES_SENT_KEY in u]
        await call_model_hook(middleware, {**state, _FILES_SENT_KEY: record})

        first, second = evaluate.call_args_list
        assert _sent(first) == [*orchestrator.ids, *held[:4]]
        assert _sent(second) == [held[4]]
        assert len(orchestrator.uploads) == 1

    async def test_inline_media_is_sent_when_the_held_files_cannot_be_read(
        self, orchestrator: FakeUploads, evaluate: MagicMock, action: Any
    ) -> None:
        with patch.object(_base, "build_registry", side_effect=RuntimeError("bad")):
            await call_model_hook(_pii(action), _user(image_block(png())))

        assert len(orchestrator.uploads) == 1
        assert _sent(evaluate.call_args) == orchestrator.ids


async def test_two_guardrails_share_one_upload_within_a_job(
    orchestrator: FakeUploads, evaluate: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _user(image_block(png()))

    await call_model_hook(_pii(BlockAction()), state)
    await call_model_hook(_pii(LogAction(), name="Other"), state)
    shared = list(orchestrator.ids)
    monkeypatch.setenv("UIPATH_JOB_KEY", str(uuid4()))
    await call_model_hook(_pii(BlockAction()), state)

    assert len(shared) == 1
    first, second, other_job = map(_sent, evaluate.call_args_list)
    assert first == second == shared
    assert other_job == orchestrator.ids[1:]
    assert len(orchestrator.uploads) == 2


async def test_only_the_input_check_of_the_model_gets_the_inline_media(
    orchestrator: FakeUploads, evaluate: MagicMock
) -> None:
    middleware = UiPathPIIDetectionMiddleware(
        scopes=[GuardrailScope.AGENT, GuardrailScope.LLM],
        action=LogAction(),
        entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
        detection_scope=DetectionScope.BOTH,
    )
    agent = create_agent(
        GenericFakeChatModel(messages=iter([AIMessage("A card.")])),
        middleware=list(middleware),
    )
    text = {"type": "text", "text": "Describe it."}

    await agent.ainvoke({"messages": [HumanMessage([text, image_block(png())])]})

    checks = {
        (call.kwargs["scope"], call.kwargs["execution_stage"]): _sent(call)
        for call in evaluate.call_args_list
    }
    assert len(orchestrator.uploads) == 1
    assert checks == {
        (GuardrailScope.AGENT, "preExecution"): [],
        (GuardrailScope.LLM, "preExecution"): orchestrator.ids,
        (GuardrailScope.LLM, "postExecution"): [],
        (GuardrailScope.AGENT, "postExecution"): [],
    }
