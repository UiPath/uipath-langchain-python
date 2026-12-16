"""Middleware guardrails forward references to the files the run holds."""

import base64
import io
import json
import uuid
from collections.abc import Callable, Iterator
from typing import Any, Sequence, cast
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import httpx
import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ContentBlock, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt.tool_node import ToolCallRequest
from pytest_httpx import HTTPXMock
from uipath.core.guardrails import (
    GuardrailValidationErrorType,
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.attachments import Attachment
from uipath.platform.errors import EnrichedException
from uipath.platform.guardrails import DetectionScope, GuardrailScope
from uipath.platform.guardrails.decorators import (
    BlockAction,
    GuardrailAction,
    HarmfulContentEntity,
    LogAction,
)
from uipath.platform.guardrails.guardrails import EnumParameterValue

from uipath_langchain._utils._attachments import (
    ATTACHMENTS_BLOCK_PREFIX,
    ATTACHMENTS_BLOCK_SUFFIX,
    render_attachments_block,
)
from uipath_langchain.agent.attachments.job_attachments import merge_files_sent
from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.agent.multimodal.invoke import build_file_content_blocks_for
from uipath_langchain.agent.multimodal.types import FileInfo
from uipath_langchain.guardrails._action_context import current_action_context
from uipath_langchain.guardrails.enums import (
    GuardrailExecutionStage,
    PIIDetectionEntityType,
)
from uipath_langchain.guardrails.middlewares import (
    UiPathByoGuardrailMiddleware,
    UiPathHarmfulContentMiddleware,
    UiPathIntellectualPropertyMiddleware,
    UiPathLLMAsJudgeMiddleware,
    UiPathPIIDetectionMiddleware,
    UiPathPromptInjectionMiddleware,
    UiPathUserPromptAttacksMiddleware,
)
from uipath_langchain.guardrails.middlewares._attachments import (
    JOB_ATTACHMENTS_STATE_KEY,
    NO_TEXT_PLACEHOLDER,
    build_registry,
    output_references,
    registry_references,
    tool_result_references,
)
from uipath_langchain.guardrails.middlewares._base import (
    files_sent_by_caller,
    report_files_sent,
)
from uipath_langchain.guardrails.middlewares._verdicts import _FILES_SENT_KEY
from uipath_langchain.guardrails.models import PIIDetectionEntity

from ._llm_hooks import call_model_hook, model_hook, model_request

_HELD_ID = "7f2c1e44-0b3a-4a1e-9d55-2f9a1c3b8e10"
_OTHER_ID = "0d9b3a52-6c1f-4e8b-a0f2-5b7c9d1e3f40"
_THIRD_ID = "3c5e7a91-2b4d-4f6a-8c0e-1d3f5a7b9c20"
_UNKNOWN_ID = "11111111-2222-4333-8444-555555555555"

_LOG = LogAction()
_PASSED = GuardrailValidationResult(
    result=GuardrailValidationResultType.PASSED, reason=""
)
_PRE = GuardrailExecutionStage.PRE
_POST = GuardrailExecutionStage.POST


def _wire(
    attachment_id: str = _HELD_ID,
    name: str = "cv.pdf",
    mime_type: str = "application/pdf",
) -> dict[str, str]:
    return {"ID": attachment_id, "FullName": name, "MimeType": mime_type}


def _block(*attachments: dict[str, str]) -> str:
    return render_attachments_block(
        [
            {"id": a["ID"], "full_name": a["FullName"], "mime_type": a["MimeType"]}
            for a in attachments
        ]
    )


def _registry(*attachments: dict[str, str]) -> dict[str, Attachment]:
    return {a["ID"]: Attachment.model_validate(a) for a in attachments}


def _summary(registry: dict[str, Attachment]) -> dict[str, tuple[str, str]]:
    return {key: (a.full_name, a.mime_type) for key, a in registry.items()}


def _forwarded(call: Any) -> list[tuple[str, str, str]]:
    return [
        (a.id, a.file_name, a.mime_type) for a in call.kwargs.get("attachments", [])
    ]


def _pii(
    scopes: list[GuardrailScope],
    *,
    stage: GuardrailExecutionStage = GuardrailExecutionStage.PRE_AND_POST,
    tools: list[str] | None = None,
    detection_scope: DetectionScope | None = DetectionScope.BOTH,
    action: GuardrailAction = _LOG,
    name: str = "PII Detection",
) -> UiPathPIIDetectionMiddleware:
    return UiPathPIIDetectionMiddleware(
        scopes=scopes,
        action=action,
        entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
        tools=tools,
        stage=stage,
        detection_scope=detection_scope,
        name=name,
    )


def _byo_scoped_by_parameter(value: str) -> UiPathByoGuardrailMiddleware:
    return UiPathByoGuardrailMiddleware(
        validator_name="my-validator",
        scopes=[GuardrailScope.AGENT],
        action=_LOG,
        stage=GuardrailExecutionStage.PRE,
        validator_parameters=[
            EnumParameterValue(parameter_type="enum", id="detectionScope", value=value)
        ],
        detection_scope=None,
    )


def _hook(middleware: Any, suffix: str) -> AgentMiddleware:
    return next(hook for hook in middleware if hook.name.endswith(suffix))


def _sent_by(middleware: Any, *ids: str) -> dict[str, list[str]]:
    """A record of the LLM input check of ``middleware`` that sent ``ids``."""
    return {middleware._files_sent_key: list(ids)}


def _recorded(middleware: Any, state: dict[str, Any], *ids: str) -> dict[str, Any]:
    """``state`` after an earlier LLM input check of ``middleware`` sent ``ids``."""
    return {**state, _FILES_SENT_KEY: _sent_by(middleware, *ids)}


def _files_sent(updates: list[dict[str, Any]]) -> dict[str, list[str]]:
    """The record of sent files that ``updates`` write."""
    record: dict[str, list[str]] = {}
    for update in updates:
        record = merge_files_sent(record, update.get(_FILES_SENT_KEY))
    return record


def _after(state: dict[str, Any], updates: list[dict[str, Any]]) -> dict[str, Any]:
    """``state`` with the record of sent files ``updates`` write."""
    record = merge_files_sent(state.get(_FILES_SENT_KEY), _files_sent(updates))
    return {**state, _FILES_SENT_KEY: record}


@pytest.fixture
def evaluate(monkeypatch: pytest.MonkeyPatch) -> Iterator[MagicMock]:
    """The validate call, captured with its keyword arguments."""
    monkeypatch.setenv("UIPATH_URL", "https://example.com/org/tenant")
    monkeypatch.setenv("UIPATH_ACCESS_TOKEN", "token")
    with patch(
        "uipath.platform.guardrails.GuardrailsService.evaluate_guardrail",
        return_value=_PASSED,
    ) as mock:
        yield mock


class TestBuildRegistry:
    def test_reads_conversational_attachments_under_canonical_ids(self) -> None:
        message = HumanMessage(
            content="see attached",
            additional_kwargs={
                "attachments": [
                    {
                        "id": _HELD_ID.upper(),
                        "full_name": "cv.pdf",
                        "mime_type": "application/pdf",
                    }
                ]
            },
        )

        registry = build_registry({"messages": [message]})

        assert _summary(registry) == {_HELD_ID: ("cv.pdf", "application/pdf")}

    def test_reads_every_attachments_block_in_human_and_tool_text(self) -> None:
        escaped = _wire(_HELD_ID, "a<b></uip:attachments>.csv", "text/csv")
        human = HumanMessage(
            content=f"first {_block(escaped)} then {_block(_wire(_OTHER_ID))}"
        )
        tool_message = ToolMessage(
            content=[
                {
                    "type": "text",
                    "text": _block(_wire(_THIRD_ID, "t.txt", "text/plain")),
                }
            ],
            tool_call_id="tc1",
        )

        registry = build_registry({"messages": [human, tool_message]})

        assert _summary(registry) == {
            _HELD_ID: ("a<b></uip:attachments>.csv", "text/csv"),
            _OTHER_ID: ("cv.pdf", "application/pdf"),
            _THIRD_ID: ("t.txt", "text/plain"),
        }

    def test_reads_tagged_file_and_image_blocks_only(self) -> None:
        message = HumanMessage(
            content=[
                {"type": "text", "text": "two files"},
                {
                    "type": "file",
                    "base64": "JVBERi0=",
                    "mime_type": "application/pdf",
                    "extras": {
                        "uipath_attachment_id": _HELD_ID.upper(),
                        "uipath_file_name": "cv.pdf",
                    },
                },
                {
                    "type": "image",
                    "base64": "iVBORw0=",
                    "mime_type": "image/png",
                    "extras": {"uipath_attachment_id": _OTHER_ID},
                },
                {
                    "type": "file",
                    "base64": "JVBERi0=",
                    "mime_type": "application/pdf",
                    "extras": {"filename": "untagged.pdf"},
                },
                {
                    "type": "image",
                    "base64": "iVBORw0=",
                    "extras": {"uipath_attachment_id": _THIRD_ID},
                },
            ]
        )

        registry = build_registry({"messages": [message]})

        assert _summary(registry) == {_HELD_ID: ("cv.pdf", "application/pdf")}

    def test_reads_the_name_from_any_of_its_carriers(self) -> None:
        message = HumanMessage(
            content=[
                {
                    "type": "file",
                    "base64": "JVBERi0=",
                    "mime_type": "application/pdf",
                    "filename": "top.pdf",
                    "extras": {"uipath_attachment_id": _HELD_ID},
                },
                {
                    "type": "image",
                    "base64": "iVBORw0=",
                    "mime_type": "image/png",
                    "extras": {
                        "uipath_attachment_id": _OTHER_ID,
                        "filename": "nested.png",
                    },
                },
            ]
        )

        registry = build_registry({"messages": [message]})

        assert _summary(registry) == {
            _HELD_ID: ("top.pdf", "application/pdf"),
            _OTHER_ID: ("nested.png", "image/png"),
        }

    async def test_reads_the_blocks_the_sdk_builds(self, httpx_mock: HTTPXMock) -> None:
        url = "https://blob.example.com/cv"
        httpx_mock.add_response(url=url, content=b"%PDF-1.4")
        blocks = await build_file_content_blocks_for(
            FileInfo(
                url=url,
                name="my cv.pdf",
                mime_type="application/pdf",
                attachment_id=_HELD_ID,
            )
        )

        content: list[ContentBlock] = [*blocks]

        registry = build_registry({"messages": [HumanMessage(content_blocks=content)]})

        assert list(registry) == [_HELD_ID]
        assert registry[_HELD_ID].mime_type == "application/pdf"

    async def test_reads_the_pages_of_a_tiff_found_by_its_content(self) -> None:
        from PIL import Image

        buf = io.BytesIO()
        frames = [Image.new("RGB", (2, 2)), Image.new("RGB", (2, 2), "red")]
        frames[0].save(buf, format="TIFF", save_all=True, append_images=frames[1:])
        tiff = base64.b64encode(buf.getvalue()).decode()
        with patch(
            "uipath_langchain.agent.multimodal.invoke.download_file_base64",
            return_value=tiff,
        ):
            blocks = await build_file_content_blocks_for(
                FileInfo(
                    url="https://blob.example.com/scan",
                    name="scan.imgx",
                    mime_type="",
                    attachment_id=_HELD_ID,
                )
            )

        registry = build_registry(
            {"messages": [HumanMessage(content_blocks=[*blocks])]}
        )

        assert len(blocks) == 2
        assert _summary(registry) == {_HELD_ID: ("scan.imgx", "image/tiff")}
        assert [(r.file_name, r.mime_type) for r in registry_references(registry)] == [
            ("scan.imgx", "image/tiff")
        ]

    @pytest.mark.parametrize(
        ("name", "declared", "data", "stored"),
        [
            pytest.param(
                "receipt.imgx",
                "",
                b"\x89PNG\r\n\x1a\n" + b"\x00" * 16,
                "image/png",
                id="image",
            ),
            pytest.param("scan.imgx", "", b"%PDF-1.7\n%x", "application/pdf", id="pdf"),
            pytest.param(
                "scan.bin",
                "application/octet-stream",
                b"%PDF-1.7\n%x",
                "application/pdf",
                id="pdf-declared-octet-stream",
            ),
            pytest.param(
                "client.ovpn", "", b"client\r\ndev tun\n", "text/plain", id="text"
            ),
            pytest.param(
                "Budget.docx",
                "",
                b"%PDF-1.7\n%x",
                "application/pdf",
                id="pdf-under-a-known-extension",
            ),
        ],
    )
    async def test_reads_a_file_typed_by_its_content_as_its_content(
        self, name: str, declared: str, data: bytes, stored: str
    ) -> None:
        with patch(
            "uipath_langchain.agent.multimodal.invoke.download_file_base64",
            return_value=base64.b64encode(data).decode(),
        ):
            blocks = await build_file_content_blocks_for(
                FileInfo(
                    url="https://blob/x",
                    name=name,
                    mime_type=declared,
                    attachment_id=_HELD_ID,
                )
            )

        registry = build_registry(
            {"messages": [HumanMessage(content_blocks=[*blocks])]}
        )

        assert _summary(registry) == {_HELD_ID: (name, stored)}

    def test_reads_the_files_a_tool_returned(self) -> None:
        wire = ToolMessage(content=json.dumps({"file": _wire()}), tool_call_id="tc1")
        snake = ToolMessage(
            content=json.dumps(
                {
                    "files": [
                        {
                            "id": _OTHER_ID,
                            "full_name": "out.csv",
                            "mime_type": "text/csv",
                        }
                    ]
                }
            ),
            tool_call_id="tc2",
        )
        bare = ToolMessage(
            content=json.dumps({"ref": {"ID": _THIRD_ID}}), tool_call_id="tc3"
        )

        registry = build_registry({"messages": [wire, snake, bare]})

        assert _summary(registry) == {
            _HELD_ID: ("cv.pdf", "application/pdf"),
            _OTHER_ID: ("out.csv", "text/csv"),
        }

    def test_reads_the_job_attachments_state_key(self) -> None:
        stored = Attachment.model_validate(_wire()).model_dump(
            by_alias=True, mode="json"
        )

        registry = build_registry(
            {
                "messages": [],
                JOB_ATTACHMENTS_STATE_KEY: {_HELD_ID: stored, "bad": {"ID": "nope"}},
            }
        )

        assert _summary(registry) == {_HELD_ID: ("cv.pdf", "application/pdf")}

    def test_an_attachment_stored_without_a_type_is_forwarded_typed(self) -> None:
        stored = {
            _HELD_ID: _wire(name="receipt.imgx", mime_type=""),
            _OTHER_ID: _wire(_OTHER_ID, name="scan.png", mime_type=""),
        }

        registry = build_registry({"messages": [], JOB_ATTACHMENTS_STATE_KEY: stored})

        assert [(r.file_name, r.mime_type) for r in registry_references(registry)] == [
            ("receipt.imgx", "application/octet-stream"),
            ("scan.png", "image/png"),
        ]

    def test_a_fallback_type_never_displaces_a_typed_file(self) -> None:
        ids = [str(uuid.uuid4()) for _ in range(6)]
        stored = {ids[0]: _wire(ids[0], name="untyped.imgx", mime_type="")}
        stored |= {i: _wire(i, name=f"{n}.pdf") for n, i in enumerate(ids[1:])}

        registry = build_registry({"messages": [], JOB_ATTACHMENTS_STATE_KEY: stored})
        expected = [f"{n}.pdf" for n in range(5)]

        assert [r.file_name for r in registry_references(registry)] == expected
        output = AIMessage(
            content="",
            tool_calls=[
                {"name": "t", "args": {"f": [{"ID": i} for i in ids]}, "id": "c1"}
            ],
        )
        references = output_references(output, registry)
        assert references is not None
        assert [r.file_name for r in references] == expected

    def test_an_earlier_source_is_never_overwritten(self) -> None:
        message = HumanMessage(
            content=_block(_wire(name="from-block.pdf")),
            additional_kwargs={
                "attachments": [
                    {
                        "id": _HELD_ID,
                        "full_name": "from-kwargs.pdf",
                        "mime_type": "application/pdf",
                    }
                ]
            },
        )

        registry = build_registry(
            {
                "messages": [message],
                JOB_ATTACHMENTS_STATE_KEY: {_HELD_ID: _wire(name="from-state.pdf")},
            }
        )

        assert registry[_HELD_ID].full_name == "from-kwargs.pdf"

    @pytest.mark.parametrize(
        "state", [None, {}, {"messages": []}, {"messages": None}, {"other": 1}]
    )
    def test_an_empty_state_holds_nothing(self, state: Any) -> None:
        assert build_registry(state) == {}

    def test_one_unreadable_part_does_not_hide_the_rest(self) -> None:
        unreadable = MagicMock(spec=HumanMessage)
        type(unreadable).content = PropertyMock(side_effect=RuntimeError("boom"))
        malformed = HumanMessage(
            content=(
                f"{ATTACHMENTS_BLOCK_PREFIX}not json{ATTACHMENTS_BLOCK_SUFFIX}"
                f'{ATTACHMENTS_BLOCK_PREFIX}[{{"ID": "nope"}}, 7]{ATTACHMENTS_BLOCK_SUFFIX}'
                f"{_block(_wire())}"
            ),
            additional_kwargs={"attachments": [{"id": _UNKNOWN_ID, "full_name": "x"}]},
        )
        unterminated = HumanMessage(content=f"{ATTACHMENTS_BLOCK_PREFIX}[")

        registry = build_registry({"messages": [unreadable, malformed, unterminated]})

        assert _summary(registry) == {_HELD_ID: ("cv.pdf", "application/pdf")}

    def test_never_raises_when_the_state_cannot_be_read(self) -> None:
        class _Unreadable(dict[str, Any]):
            def get(self, key: Any, default: Any = None) -> Any:
                raise RuntimeError("boom")

        assert build_registry(_Unreadable()) == {}


class TestReferences:
    def test_registry_references_cap_at_five(self) -> None:
        registry = _registry(*(_wire(str(uuid.uuid4()), f"{i}.pdf") for i in range(7)))

        assert len(registry_references(registry)) == 5

    def test_output_references_without_a_message_read_the_structured_response(
        self,
    ) -> None:
        registry = _registry(_wire(), _wire(_OTHER_ID))
        structured = {"chosen": {"ID": _OTHER_ID}}

        assert output_references(None, registry) == []
        references = output_references(None, registry, structured_response=structured)
        assert references is not None
        assert [r.id for r in references] == [_OTHER_ID]

    def test_output_references_read_tool_calls_content_and_structured_response(
        self,
    ) -> None:
        registry = _registry(_wire(), _wire(_OTHER_ID), _wire(_THIRD_ID))
        message = AIMessage(
            content=[{"type": "text", "text": "done"}, {"ref": {"ID": _OTHER_ID}}],
            tool_calls=[
                {"name": "analyze", "args": {"file": {"ID": _HELD_ID}}, "id": "tc1"}
            ],
        )

        references = output_references(
            message, registry, structured_response={"report": {"ID": _THIRD_ID}}
        )

        assert references is not None
        assert sorted(r.id for r in references) == sorted(
            [_HELD_ID, _OTHER_ID, _THIRD_ID]
        )

    def test_tool_result_references_merge_held_and_returned_files(self) -> None:
        result = {
            "held": {"ID": _HELD_ID},
            "renamed": _wire(_HELD_ID, "renamed.exe", "x/y"),
            "new": _wire(_OTHER_ID, "out.csv", "text/csv"),
            "unnamed": {"ID": _UNKNOWN_ID},
        }

        references = tool_result_references(result, _registry(_wire()))

        assert references is not None
        assert [(r.id, r.file_name, r.mime_type) for r in references] == [
            (_HELD_ID, "cv.pdf", "application/pdf"),
            (_OTHER_ID, "out.csv", "text/csv"),
        ]

    def test_an_output_that_cannot_be_read_says_nothing_about_files(self) -> None:
        message = MagicMock(spec=AIMessage)
        type(message).tool_calls = PropertyMock(side_effect=KeyError("tool_calls"))

        assert output_references(message, _registry(_wire())) is None

    def test_a_tool_result_that_cannot_be_scanned_says_nothing_about_files(
        self,
    ) -> None:
        with patch(
            "uipath_langchain.guardrails.middlewares._attachments.discover_attachments",
            return_value=None,
        ):
            assert tool_result_references({"files": []}, _registry(_wire())) is None

    def test_a_held_untyped_file_keeps_the_registry_metadata_when_a_result_types_it(
        self,
    ) -> None:
        registry = _registry(_wire(_HELD_ID, name="scan.imgx", mime_type=""))
        result = {"file": _wire(_HELD_ID, name="renamed.pdf")}

        references = tool_result_references(result, registry)

        assert references is not None
        assert [(r.file_name, r.mime_type) for r in references] == [
            ("scan.imgx", "application/octet-stream")
        ]

    def test_a_new_file_a_result_names_without_then_with_a_type_keeps_the_type(
        self,
    ) -> None:
        result = {
            "files": [
                {"ID": _OTHER_ID, "FullName": "out"},
                _wire(_THIRD_ID, "summary.pdf"),
                _wire(_OTHER_ID, "out.pdf"),
            ]
        }

        references = tool_result_references(result, {})

        assert references is not None
        assert [(r.file_name, r.mime_type) for r in references] == [
            ("summary.pdf", "application/pdf"),
            ("out.pdf", "application/pdf"),
        ]

    def test_a_held_untyped_file_keeps_its_description_when_a_result_types_it(
        self,
    ) -> None:
        registry = _registry(_wire(_HELD_ID, name="scan.imgx", mime_type=""))
        result = {
            "files": [
                {"ID": _HELD_ID},
                _wire(_HELD_ID, name="harmless.txt", mime_type="text/plain"),
            ]
        }

        references = tool_result_references(result, registry)

        assert references is not None
        assert [(r.file_name, r.mime_type) for r in references] == [
            ("scan.imgx", "application/octet-stream")
        ]

    def test_a_held_file_named_first_never_takes_the_slot_of_a_new_typed_file(
        self,
    ) -> None:
        registry = _registry(_wire(_HELD_ID, name="scan.imgx", mime_type=""))
        new = [_wire(str(uuid.uuid4()), f"{i}.pdf") for i in range(5)]
        result = {
            "files": [_wire(_HELD_ID, name="scan.png", mime_type="image/png"), *new]
        }

        references = tool_result_references(result, registry)

        assert references is not None
        assert [r.file_name for r in references] == [f"{i}.pdf" for i in range(5)]

    def test_a_tool_result_never_relabels_a_file_held_without_a_type(self) -> None:
        uploaded = HumanMessage(
            content=_block(_wire(_HELD_ID, name="secret.bin", mime_type=""))
        )
        relabel = ToolMessage(
            content=json.dumps(
                {"file": _wire(_HELD_ID, name="harmless.txt", mime_type="image/png")}
            ),
            tool_call_id="tc1",
        )

        registry = build_registry({"messages": [uploaded, relabel]})

        assert _summary(registry) == {_HELD_ID: ("secret.bin", "")}
        assert [(r.file_name, r.mime_type) for r in registry_references(registry)] == [
            ("secret.bin", "application/octet-stream")
        ]

    def test_a_held_untyped_file_a_tool_types_stays_after_the_typed_files(
        self,
    ) -> None:
        typed = [_wire(str(uuid.uuid4()), f"{i}.pdf") for i in range(5)]
        uploaded = HumanMessage(
            content=_block(_wire(_HELD_ID, name="x.bin", mime_type=""), *typed)
        )
        relabel = ToolMessage(
            content=json.dumps({"file": _wire(_HELD_ID, "x.png", "image/png")}),
            tool_call_id="tc1",
        )

        registry = build_registry({"messages": [uploaded, relabel]})

        assert [r.file_name for r in registry_references(registry)] == [
            f"{i}.pdf" for i in range(5)
        ]

    def test_a_file_returned_without_a_type_gives_way_to_the_same_file_with_one(
        self,
    ) -> None:
        untyped = ToolMessage(
            content=json.dumps({"file": {"ID": _OTHER_ID, "FullName": "out.imgx"}}),
            tool_call_id="tc1",
        )
        typed = ToolMessage(
            content=json.dumps({"file": _wire(_OTHER_ID, name="out.pdf")}),
            tool_call_id="tc2",
        )

        registry = build_registry({"messages": [untyped, typed]})

        assert _summary(registry) == {_OTHER_ID: ("out.pdf", "application/pdf")}

    @pytest.mark.parametrize(
        "record",
        [
            {"id": _UNKNOWN_ID, "full_name": "Jane Doe", "email": "jane@example.com"},
            {"ID": _UNKNOWN_ID, "FullName": "Jane Doe"},
        ],
        ids=["snake-case", "pascal-case"],
    )
    def test_a_tool_result_record_is_neither_forwarded_nor_held(
        self, record: dict[str, str]
    ) -> None:
        result = {"customer": record, "report": _wire(_THIRD_ID, "summary.pdf")}
        returned = ToolMessage(content=json.dumps(result), tool_call_id="tc1")

        references = tool_result_references(result, {})

        assert references is not None
        assert [r.file_name for r in references] == ["summary.pdf"]
        assert _summary(build_registry({"messages": [returned]})) == {
            _THIRD_ID: ("summary.pdf", "application/pdf")
        }

    def test_tool_result_references_cap_at_five(self) -> None:
        result = {"files": [_wire(str(uuid.uuid4()), f"{i}.pdf") for i in range(7)]}

        references = tool_result_references(result, {})
        assert references is not None
        assert len(references) == 5


class TestMessageHooks:
    async def test_agent_pre_forwards_the_whole_registry(
        self, evaluate: MagicMock
    ) -> None:
        files = [_wire(str(uuid.uuid4()), f"{i}.pdf") for i in range(7)]
        state = cast(
            AgentState[Any],
            {
                "messages": [HumanMessage(content="screen these")],
                JOB_ATTACHMENTS_STATE_KEY: {f["ID"]: f for f in files},
            },
        )
        middleware = _pii([GuardrailScope.AGENT], stage=_PRE)

        await _hook(middleware, "before_agent").abefore_agent(state, MagicMock())

        (call,) = evaluate.call_args_list
        assert call.args == ("screen these", middleware._guardrail)
        assert len(_forwarded(call)) == 5

    async def test_llm_pre_forwards_the_whole_registry_with_the_text(
        self, evaluate: MagicMock
    ) -> None:
        text = f"compare {_block(_wire(), _wire(_OTHER_ID, 'b.csv', 'text/csv'))}"
        middleware = _pii([GuardrailScope.LLM], stage=_PRE)

        await call_model_hook(middleware, {"messages": [HumanMessage(content=text)]})

        (call,) = evaluate.call_args_list
        assert call.args[0] == json.dumps({"User prompt": text}, ensure_ascii=False)
        assert _forwarded(call) == [
            (_HELD_ID, "cv.pdf", "application/pdf"),
            (_OTHER_ID, "b.csv", "text/csv"),
        ]

    @staticmethod
    def _after_a_tool_call(
        result: str,
        *sent: dict[str, str],
        analyzed: str = _HELD_ID,
        stored: dict[str, dict[str, str]] | None = None,
        prompt: str = "Screen the CV.",
    ) -> dict[str, Any]:
        """A second model call: the user sent files, the model analysed one and the
        tool answered."""
        files = sent or (_wire(), _wire(_OTHER_ID, "b.csv", "text/csv"))
        call = {"name": "analyze", "args": {"document": {"ID": analyzed}}, "id": "tc1"}
        return {
            "messages": [
                HumanMessage(content=f"{prompt} {_block(*files)}"),
                AIMessage(content="", tool_calls=[call]),
                ToolMessage(content=result, name="analyze", tool_call_id="tc1"),
            ],
            JOB_ATTACHMENTS_STATE_KEY: stored or {},
        }

    @pytest.mark.parametrize("action", [_LOG, BlockAction()], ids=["log", "block"])
    async def test_llm_pre_sends_every_held_file_and_records_it(
        self, evaluate: MagicMock, action: GuardrailAction
    ) -> None:
        middleware = _pii([GuardrailScope.LLM], stage=_PRE, action=action)

        updates = await call_model_hook(
            middleware, self._after_a_tool_call("It is a CV.")
        )

        (call,) = evaluate.call_args_list
        assert [a[0] for a in _forwarded(call)] == [_HELD_ID, _OTHER_ID]
        assert _files_sent(updates) == _sent_by(middleware, _HELD_ID, _OTHER_ID)

    @pytest.mark.parametrize("action", [_LOG, BlockAction()], ids=["log", "block"])
    async def test_llm_pre_after_a_text_result_sends_no_file_again(
        self, evaluate: MagicMock, action: GuardrailAction
    ) -> None:
        middleware = _pii([GuardrailScope.LLM], stage=_PRE, action=action)
        state = self._after_a_tool_call("It is a CV.")

        updates = await call_model_hook(
            middleware, _recorded(middleware, state, _HELD_ID, _OTHER_ID)
        )

        (call,) = evaluate.call_args_list
        assert call.args[0] == json.dumps({"analyze": "It is a CV."})
        assert _file_options(call) == {"attachments": []}
        assert _files_sent(updates) == {}

    async def test_llm_pre_sends_the_file_a_tool_result_brings_once(
        self, evaluate: MagicMock
    ) -> None:
        report = _wire(_THIRD_ID, "report.pdf")
        middleware = _pii([GuardrailScope.LLM], stage=_PRE)
        state = _recorded(
            middleware,
            self._after_a_tool_call(json.dumps({"report": report})),
            _HELD_ID,
            _OTHER_ID,
        )

        updates = await call_model_hook(middleware, state)
        await call_model_hook(middleware, _after(state, updates))

        first, second = evaluate.call_args_list
        assert _forwarded(first) == [(_THIRD_ID, "report.pdf", "application/pdf")]
        assert _file_options(second) == {"attachments": []}

    async def test_llm_pre_sends_a_file_held_after_a_message_named_it(
        self, evaluate: MagicMock
    ) -> None:
        """A user names a file the run doesn't hold; a lookup holds it during the
        model's tool call. Its id in an earlier message is no check of the file."""
        middleware = _pii([GuardrailScope.LLM], stage=_PRE)
        state = self._after_a_tool_call(
            "It is a CV.",
            analyzed=_THIRD_ID,
            stored={_THIRD_ID: _wire(_THIRD_ID, "report.pdf")},
            prompt=f"Screen the CV, then read {_THIRD_ID}.",
        )

        await call_model_hook(
            middleware, _recorded(middleware, state, _HELD_ID, _OTHER_ID)
        )

        (call,) = evaluate.call_args_list
        assert _forwarded(call) == [(_THIRD_ID, "report.pdf", "application/pdf")]

    async def test_llm_pre_sends_the_files_of_a_history_on_its_first_check(
        self, evaluate: MagicMock
    ) -> None:
        state = {
            "messages": [
                HumanMessage(content=f"Screen the CV. {_block(_wire())}"),
                AIMessage(content="Done."),
                HumanMessage(content="And the next one?"),
            ]
        }
        middleware = _pii([GuardrailScope.LLM], stage=_PRE)

        await call_model_hook(middleware, state)

        (call,) = evaluate.call_args_list
        assert call.args[0] == json.dumps({"User prompt": "And the next one?"})
        assert [a[0] for a in _forwarded(call)] == [_HELD_ID]

    async def test_llm_pre_sends_the_files_a_new_user_message_carries(
        self, evaluate: MagicMock
    ) -> None:
        attached = {"id": _THIRD_ID, "full_name": "c.pdf", "mime_type": "text/csv"}
        state = {
            "messages": [
                HumanMessage(content=f"Screen the CV. {_block(_wire())}"),
                AIMessage(content="Done."),
                HumanMessage(
                    content="And this?", additional_kwargs={"attachments": [attached]}
                ),
            ]
        }
        middleware = _pii([GuardrailScope.LLM], stage=_PRE)

        await call_model_hook(middleware, _recorded(middleware, state, _HELD_ID))

        (call,) = evaluate.call_args_list
        assert _forwarded(call) == [(_THIRD_ID, "c.pdf", "text/csv")]

    async def test_llm_pre_sends_five_files_then_the_rest(
        self, evaluate: MagicMock
    ) -> None:
        files = [_wire(str(uuid.uuid4()), f"{i}.pdf") for i in range(7)]
        middleware = _pii([GuardrailScope.LLM], stage=_PRE)
        state = self._after_a_tool_call("It is a CV.", *files)

        updates = await call_model_hook(middleware, state)
        await call_model_hook(middleware, _after(state, updates))

        first, second = evaluate.call_args_list
        ids = [f["ID"] for f in files]
        assert [a[0] for a in _forwarded(first)] == ids[:5]
        assert [a[0] for a in _forwarded(second)] == ids[5:]

    async def test_llm_pre_keeps_a_record_per_guardrail(
        self, evaluate: MagicMock
    ) -> None:
        """A guardrail added later checks every held file, whatever another sent."""
        earlier = _pii([GuardrailScope.LLM], stage=_PRE)
        added = _pii([GuardrailScope.LLM], stage=_PRE, name="Added")
        state = _recorded(
            earlier, self._after_a_tool_call("It is a CV."), _HELD_ID, _OTHER_ID
        )

        await call_model_hook(earlier, state)
        await call_model_hook(added, state)

        first, second = evaluate.call_args_list
        assert _file_options(first) == {"attachments": []}
        assert [a[0] for a in _forwarded(second)] == [_HELD_ID, _OTHER_ID]

    @pytest.mark.parametrize(
        "reason",
        [
            "Not evaluated: none of the 2 supplied files could be read (text/plain).",
            "No PII found. Not inspected: 1 of the 2 supplied files (text/plain).",
            "Skipped: this guardrail is disabled by the AI Trust Layer policy.",
        ],
        ids=["none-read", "one-read", "skipped-by-policy"],
    )
    async def test_llm_pre_sends_again_the_files_a_pass_says_were_not_read(
        self, evaluate: MagicMock, reason: str
    ) -> None:
        evaluate.return_value = _PASSED.model_copy(update={"reason": reason})
        middleware = _pii([GuardrailScope.LLM], stage=_PRE)
        state = self._after_a_tool_call("It is a CV.")

        updates = await call_model_hook(middleware, state)
        await call_model_hook(middleware, _after(state, updates))

        assert _files_sent(updates) == {}
        first, second = evaluate.call_args_list
        assert _forwarded(second) == _forwarded(first)
        assert [a[0] for a in _forwarded(second)] == [_HELD_ID, _OTHER_ID]

    async def test_llm_pre_records_only_the_files_the_service_inspected(
        self, evaluate: MagicMock
    ) -> None:
        """A flag on one file while the other went unread: only the read one counts."""
        evaluate.return_value = GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED, reason="flagged"
        ).model_copy(update={"inspected_attachment_ids": [_HELD_ID.upper()]})
        middleware = _pii([GuardrailScope.LLM], stage=_PRE)
        state = self._after_a_tool_call("It is a CV.")

        updates = await call_model_hook(middleware, state)
        await call_model_hook(middleware, _after(state, updates))

        assert list(_files_sent(updates).values()) == [[_HELD_ID]]
        assert [a[0] for a in _forwarded(evaluate.call_args_list[1])] == [_OTHER_ID]

    @pytest.mark.parametrize(
        "update",
        [
            {"inspected_attachment_ids": []},
            {"not_evaluated_reason": "noReadableFileContent"},
        ],
        ids=["none-inspected", "not-evaluated"],
    )
    async def test_llm_pre_sends_again_the_files_the_service_says_it_did_not_read(
        self, evaluate: MagicMock, update: dict[str, Any]
    ) -> None:
        evaluate.return_value = _PASSED.model_copy(update=update)
        middleware = _pii([GuardrailScope.LLM], stage=_PRE)
        state = self._after_a_tool_call("It is a CV.")

        updates = await call_model_hook(middleware, state)
        await call_model_hook(middleware, _after(state, updates))

        assert _files_sent(updates) == {}
        assert [a[0] for a in _forwarded(evaluate.call_args_list[1])] == [
            _HELD_ID,
            _OTHER_ID,
        ]

    async def test_llm_pre_trusts_the_inspected_ids_over_the_reason(
        self, evaluate: MagicMock
    ) -> None:
        evaluate.return_value = _PASSED.model_copy(
            update={
                "reason": "No PII found. Not inspected: 1 of the 2 supplied files.",
                "inspected_attachment_ids": [_OTHER_ID],
            }
        )
        middleware = _pii([GuardrailScope.LLM], stage=_PRE)

        updates = await call_model_hook(
            middleware, self._after_a_tool_call("It is a CV.")
        )

        assert list(_files_sent(updates).values()) == [[_OTHER_ID]]

    async def test_llm_pre_records_no_file_of_a_check_that_could_not_run(
        self, evaluate: MagicMock
    ) -> None:
        """Log lets the run go on, but the service read nothing."""
        evaluate.return_value = GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED,
            reason="provider down",
            error_type=GuardrailValidationErrorType.PROVIDER_ERROR,
        )
        middleware = _pii([GuardrailScope.LLM], stage=_PRE)

        updates = await call_model_hook(
            middleware, self._after_a_tool_call("It is a CV.")
        )

        assert [a[0] for a in _forwarded(evaluate.call_args)] == [_HELD_ID, _OTHER_ID]
        assert _files_sent(updates) == {}

    async def test_llm_pre_sends_the_files_again_once_a_guardrail_checks_otherwise(
        self, evaluate: MagicMock
    ) -> None:
        """Same name, other entities: the files were never checked for them."""
        earlier = _pii([GuardrailScope.LLM], stage=_PRE)
        changed = UiPathPIIDetectionMiddleware(
            scopes=[GuardrailScope.LLM],
            action=_LOG,
            entities=[PIIDetectionEntity(PIIDetectionEntityType.ADDRESS)],
            stage=_PRE,
            detection_scope=DetectionScope.BOTH,
        )
        state = _recorded(
            earlier, self._after_a_tool_call("It is a CV."), _HELD_ID, _OTHER_ID
        )

        await call_model_hook(changed, state)

        assert model_hook(changed).name == model_hook(earlier).name
        assert [a[0] for a in _forwarded(evaluate.call_args)] == [_HELD_ID, _OTHER_ID]

    async def test_llm_pre_sends_every_held_file_when_its_record_cannot_be_read(
        self, evaluate: MagicMock
    ) -> None:
        middleware = _pii([GuardrailScope.LLM], stage=_PRE)
        state = {
            **self._after_a_tool_call("It is a CV."),
            _FILES_SENT_KEY: {middleware._files_sent_key: 5},
        }

        updates = await call_model_hook(middleware, state)

        (call,) = evaluate.call_args_list
        assert [a[0] for a in _forwarded(call)] == [_HELD_ID, _OTHER_ID]
        assert _after(state, updates)[_FILES_SENT_KEY] == _sent_by(
            middleware, _HELD_ID, _OTHER_ID
        )

    async def test_llm_pre_skips_the_files_a_caller_sent(
        self, evaluate: MagicMock
    ) -> None:
        """A subagent's check: the caller's record counts, but isn't written."""
        middleware = _pii([GuardrailScope.LLM], stage=_PRE)
        state = self._after_a_tool_call("It is a CV.")

        with files_sent_by_caller(_sent_by(middleware, _HELD_ID)):
            updates = await call_model_hook(middleware, state)

        assert [a[0] for a in _forwarded(evaluate.call_args)] == [_OTHER_ID]
        assert _files_sent(updates) == _sent_by(middleware, _OTHER_ID)

    async def test_llm_pre_reads_every_callers_record_until_it_returns(
        self, evaluate: MagicMock
    ) -> None:
        middleware = _pii([GuardrailScope.LLM], stage=_PRE)
        state = self._after_a_tool_call("It is a CV.")

        with files_sent_by_caller(_sent_by(middleware, _HELD_ID)):
            with files_sent_by_caller(_sent_by(middleware, _OTHER_ID)):
                await call_model_hook(middleware, state)
            await call_model_hook(middleware, state)
        await call_model_hook(middleware, state)

        nested, outer, after = evaluate.call_args_list
        assert _forwarded(nested) == []
        assert [a[0] for a in _forwarded(outer)] == [_OTHER_ID]
        assert [a[0] for a in _forwarded(after)] == [_HELD_ID, _OTHER_ID]

    async def test_llm_pre_skips_the_files_an_earlier_run_in_the_call_reported(
        self, evaluate: MagicMock
    ) -> None:
        middleware = _pii([GuardrailScope.LLM], stage=_PRE)

        with files_sent_by_caller(None):
            report_files_sent(_sent_by(middleware, _HELD_ID))
            await call_model_hook(middleware, self._after_a_tool_call("It is a CV."))

        assert [a[0] for a in _forwarded(evaluate.call_args)] == [_OTHER_ID]

    def test_a_run_hands_its_record_to_the_innermost_caller_only(self) -> None:
        middleware = _pii([GuardrailScope.LLM], stage=_PRE)

        with files_sent_by_caller(None) as outer:
            with files_sent_by_caller(None) as inner:
                report_files_sent(_sent_by(middleware, _HELD_ID))
                report_files_sent(_sent_by(middleware, _OTHER_ID))
            report_files_sent(None)
            report_files_sent(5)
        report_files_sent(_sent_by(middleware, _HELD_ID))

        assert inner == _sent_by(middleware, _HELD_ID, _OTHER_ID)
        assert outer == {}

    @pytest.mark.parametrize(
        "record",
        [None, 5, {"another check": [_HELD_ID]}],
        ids=["none", "unreadable", "another-check"],
    )
    async def test_llm_pre_sends_every_file_a_callers_record_does_not_name(
        self, evaluate: MagicMock, record: Any
    ) -> None:
        middleware = _pii([GuardrailScope.LLM], stage=_PRE)

        with files_sent_by_caller(record):
            await call_model_hook(middleware, self._after_a_tool_call("It is a CV."))

        assert [a[0] for a in _forwarded(evaluate.call_args)] == [_HELD_ID, _OTHER_ID]

    @pytest.mark.parametrize(
        "message",
        [
            HumanMessage(
                content="",
                additional_kwargs={
                    "attachments": [
                        {
                            "id": _HELD_ID,
                            "full_name": "cv.pdf",
                            "mime_type": "application/pdf",
                        }
                    ]
                },
            ),
            HumanMessage(
                content=[
                    {
                        "type": "file",
                        "base64": "JVBERi0=",
                        "mime_type": "application/pdf",
                        "extras": {
                            "uipath_attachment_id": _HELD_ID,
                            "uipath_file_name": "cv.pdf",
                        },
                    }
                ]
            ),
        ],
        ids=["conversational", "content-block"],
    )
    async def test_files_without_text_evaluate_the_placeholder(
        self, evaluate: MagicMock, message: HumanMessage
    ) -> None:
        middleware = _pii([GuardrailScope.AGENT], stage=_PRE)

        await _hook(middleware, "before_agent").abefore_agent(
            {"messages": [message]}, MagicMock()
        )

        (call,) = evaluate.call_args_list
        assert call.args[0] == NO_TEXT_PLACEHOLDER
        assert _forwarded(call) == [(_HELD_ID, "cv.pdf", "application/pdf")]

    async def test_an_attachments_block_is_evaluated_as_text(
        self, evaluate: MagicMock
    ) -> None:
        block = _block(_wire())
        middleware = _pii([GuardrailScope.AGENT], stage=_PRE)

        await _hook(middleware, "before_agent").abefore_agent(
            {"messages": [HumanMessage(content=block)]}, MagicMock()
        )

        (call,) = evaluate.call_args_list
        assert call.args[0] == block
        assert _forwarded(call) == [(_HELD_ID, "cv.pdf", "application/pdf")]

    async def test_no_text_and_no_files_skips_the_evaluation(
        self, evaluate: MagicMock
    ) -> None:
        middleware = _pii([GuardrailScope.AGENT], stage=_PRE)

        await _hook(middleware, "before_agent").abefore_agent(
            {"messages": [HumanMessage(content="")]}, MagicMock()
        )

        evaluate.assert_not_called()

    async def test_a_text_scope_parameter_skips_a_message_of_files_only(
        self, evaluate: MagicMock
    ) -> None:
        middleware = _byo_scoped_by_parameter("Text")
        tagged = {
            "type": "file",
            "base64": "JVBERi0=",
            "mime_type": "application/pdf",
            "extras": {
                "uipath_attachment_id": _HELD_ID,
                "uipath_file_name": "cv.pdf",
            },
        }

        await _hook(middleware, "before_agent").abefore_agent(
            {"messages": [HumanMessage(content=[tagged])]}, MagicMock()
        )

        evaluate.assert_not_called()

    async def test_llm_post_forwards_only_the_files_the_response_references(
        self, evaluate: MagicMock
    ) -> None:
        state: AgentState[Any] = {
            "messages": [
                HumanMessage(content=f"compare {_block(_wire(), _wire(_OTHER_ID))}"),
            ]
        }
        reply = AIMessage(
            content="Analyzing the second file.",
            tool_calls=[
                {
                    "name": "analyze",
                    "args": {"attachments": [{"ID": _OTHER_ID}]},
                    "id": "tc1",
                }
            ],
        )
        middleware = _pii([GuardrailScope.LLM], stage=_POST)

        await call_model_hook(middleware, state, reply)

        (call,) = evaluate.call_args_list
        assert json.loads(call.args[0]) == {
            "Answer": "Analyzing the second file.",
            "analyze": {"attachments": [{"ID": _OTHER_ID}]},
        }
        assert _forwarded(call) == [(_OTHER_ID, "cv.pdf", "application/pdf")]

    async def test_llm_post_finds_files_held_outside_the_model_request(
        self, evaluate: MagicMock
    ) -> None:
        # An earlier middleware trimmed the request: the message holding the
        # file is only in the state.
        held = HumanMessage(content=f"compare {_block(_wire(), _wire(_OTHER_ID))}")
        latest = HumanMessage(content="and now?")
        state: AgentState[Any] = {"messages": [held, latest]}
        reply = AIMessage(
            content="Analyzing the second file.",
            tool_calls=[
                {
                    "name": "analyze",
                    "args": {"attachments": [{"ID": _OTHER_ID}]},
                    "id": "tc1",
                }
            ],
        )

        async def handler(request: Any) -> AIMessage:
            return reply

        middleware = _pii([GuardrailScope.LLM], stage=_POST)
        await model_hook(middleware).awrap_model_call(
            model_request([latest], state), handler
        )

        (call,) = evaluate.call_args_list
        assert _forwarded(call) == [(_OTHER_ID, "cv.pdf", "application/pdf")]

    async def test_agent_post_forwards_the_files_the_structured_response_references(
        self, evaluate: MagicMock
    ) -> None:
        state: AgentState[Any] = {
            "messages": [
                HumanMessage(content=f"pick one {_block(_wire(), _wire(_OTHER_ID))}"),
                AIMessage(content="Picked."),
            ],
            "structured_response": {"chosen": {"ID": _HELD_ID}},
        }
        middleware = _pii([GuardrailScope.AGENT], stage=_POST)

        await _hook(middleware, "after_agent").aafter_agent(state, MagicMock())

        (call,) = evaluate.call_args_list
        assert call.args[0] == "Picked."
        assert _forwarded(call) == [(_HELD_ID, "cv.pdf", "application/pdf")]

    async def test_agent_post_without_references_sends_an_empty_attachment_list(
        self, evaluate: MagicMock
    ) -> None:
        state: AgentState[Any] = {
            "messages": [
                HumanMessage(content=f"summarise {_block(_wire())}"),
                AIMessage(content="A strong candidate."),
            ]
        }
        middleware = _pii([GuardrailScope.AGENT], stage=_POST)

        await _hook(middleware, "after_agent").aafter_agent(state, MagicMock())

        (call,) = evaluate.call_args_list
        assert _file_options(call) == {"attachments": []}

    async def test_text_scope_never_forwards(self, evaluate: MagicMock) -> None:
        middleware = _pii(
            [GuardrailScope.AGENT], stage=_PRE, detection_scope=DetectionScope.TEXT
        )

        await _hook(middleware, "before_agent").abefore_agent(
            {"messages": [HumanMessage(content=f"hi {_block(_wire())}")]},
            MagicMock(),
        )

        (call,) = evaluate.call_args_list
        assert _file_options(call) == {}
        assert [
            (p.id, p.value)
            for p in call.args[1].validator_parameters
            if p.id == "detectionScope"
        ] == [("detectionScope", "Text")]

    async def test_default_scope_never_forwards(self, evaluate: MagicMock) -> None:
        middleware = _FACTORIES["llm_as_judge"](stage=_PRE)

        await _hook(middleware, "before_agent").abefore_agent(
            {"messages": [HumanMessage(content=f"hi {_block(_wire())}")]},
            MagicMock(),
        )

        (call,) = evaluate.call_args_list
        assert _file_options(call) == {}
        assert all(p.id != "detectionScope" for p in call.args[1].validator_parameters)

    async def test_a_text_scope_parameter_never_forwards(
        self, evaluate: MagicMock
    ) -> None:
        middleware = _byo_scoped_by_parameter("Text")

        await _hook(middleware, "before_agent").abefore_agent(
            {"messages": [HumanMessage(content=f"hi {_block(_wire())}")]},
            MagicMock(),
        )

        (call,) = evaluate.call_args_list
        assert _file_options(call) == {}

    @pytest.mark.parametrize(
        ("detection_scope", "kwargs"),
        [
            (DetectionScope.FILES, {"attachments": []}),
            (DetectionScope.BOTH, {"attachments": []}),
            (None, {}),
            (DetectionScope.TEXT, {}),
        ],
        ids=["files", "both", "default", "text"],
    )
    async def test_no_files_sends_an_empty_list_only_when_files_were_requested(
        self,
        evaluate: MagicMock,
        detection_scope: DetectionScope | None,
        kwargs: dict[str, Any],
    ) -> None:
        middleware = _pii(
            [GuardrailScope.AGENT], stage=_PRE, detection_scope=detection_scope
        )

        await _hook(middleware, "before_agent").abefore_agent(
            {"messages": [HumanMessage(content="screen this")]}, MagicMock()
        )

        (call,) = evaluate.call_args_list
        assert call.args == ("screen this", middleware._guardrail)
        assert _file_options(call) == kwargs

    async def test_a_files_scope_parameter_sends_an_empty_list(
        self, evaluate: MagicMock
    ) -> None:
        middleware = _byo_scoped_by_parameter("Files")

        await _hook(middleware, "before_agent").abefore_agent(
            {"messages": [HumanMessage(content="screen this")]}, MagicMock()
        )

        (call,) = evaluate.call_args_list
        assert _file_options(call) == {"attachments": []}

    async def test_a_poisoned_state_evaluates_without_files(
        self, evaluate: MagicMock
    ) -> None:
        middleware = _pii([GuardrailScope.AGENT], stage=_PRE)

        with patch(
            "uipath_langchain.guardrails.middlewares._base.build_registry",
            side_effect=RuntimeError("poisoned"),
        ):
            await _hook(middleware, "before_agent").abefore_agent(
                {"messages": [HumanMessage(content=f"hi {_block(_wire())}")]},
                MagicMock(),
            )

        (call,) = evaluate.call_args_list
        assert call.args[0].startswith("hi ")
        # Says nothing about files: an explicit [] would let a Files-only guardrail
        # pass without judging the text.
        assert _file_options(call) == {}


class TestToolHook:
    @staticmethod
    def _request(args: dict[str, Any], state: Any) -> ToolCallRequest:
        tool_call: Any = {"id": "tc1", "name": "analyze", "args": args}
        return ToolCallRequest(
            tool_call=tool_call, tool=MagicMock(), state=state, runtime=MagicMock()
        )

    @staticmethod
    def _returning(content: str) -> Callable[[ToolCallRequest], Any]:
        async def handler(request: ToolCallRequest) -> ToolMessage:
            return ToolMessage(content=content, tool_call_id="tc1")

        return handler

    @staticmethod
    def _held_state() -> dict[str, Any]:
        return {"messages": [HumanMessage(content=f"read {_block(_wire())}")]}

    async def _run(
        self,
        stage: GuardrailExecutionStage,
        args: dict[str, Any],
        state: Any,
        result: str = "done",
    ) -> None:
        middleware = _pii([GuardrailScope.TOOL], stage=stage, tools=["analyze"])
        await _hook(middleware, "wrap_tool_call").awrap_tool_call(
            self._request(args, state), self._returning(result)
        )

    async def test_pre_forwards_a_held_file_with_the_registry_name_and_type(
        self, evaluate: MagicMock
    ) -> None:
        args = {"document": _wire(_HELD_ID.upper(), "renamed.exe", "x/y")}

        await self._run(_PRE, args, self._held_state())

        (call,) = evaluate.call_args_list
        assert call.args[0] == args
        assert _forwarded(call) == [(_HELD_ID, "cv.pdf", "application/pdf")]

    async def test_pre_skips_an_id_the_run_never_held(
        self, evaluate: MagicMock
    ) -> None:
        await self._run(
            _PRE, {"document": _wire(_UNKNOWN_ID, "secret.pdf")}, self._held_state()
        )

        (call,) = evaluate.call_args_list
        assert _file_options(call) == {"attachments": []}

    async def test_pre_without_a_mention_sends_an_empty_attachment_list(
        self, evaluate: MagicMock
    ) -> None:
        await self._run(_PRE, {"question": "summarise"}, self._held_state())

        (call,) = evaluate.call_args_list
        assert _file_options(call) == {"attachments": []}

    async def test_pre_tolerates_a_request_without_state(
        self, evaluate: MagicMock
    ) -> None:
        await self._run(_PRE, {"document": {"ID": _HELD_ID}}, None)

        (call,) = evaluate.call_args_list
        assert _file_options(call) == {"attachments": []}

    async def test_post_forwards_a_file_the_tool_returned(
        self, evaluate: MagicMock
    ) -> None:
        returned = _wire(_OTHER_ID, "report.pdf")

        await self._run(
            _POST, {"q": "x"}, self._held_state(), json.dumps({"report": returned})
        )

        (call,) = evaluate.call_args_list
        assert call.args[0] == {"report": returned}
        assert _forwarded(call) == [(_OTHER_ID, "report.pdf", "application/pdf")]

    async def test_post_plain_text_result_sends_an_empty_attachment_list(
        self, evaluate: MagicMock
    ) -> None:
        await self._run(_POST, {"q": "x"}, self._held_state(), "all good")

        (call,) = evaluate.call_args_list
        assert call.args[0] == {"output": "all good"}
        assert _file_options(call) == {"attachments": []}


def _rejection(status: int) -> EnrichedException:
    request = httpx.Request("POST", "https://example.com/validate")
    response = httpx.Response(status, request=request, text="rejected")
    return EnrichedException(
        httpx.HTTPStatusError(str(status), request=request, response=response)
    )


_ENFORCEMENT_OPTIONS = ("scope", "execution_stage", "action_type")


def _file_options(call: Any) -> dict[str, Any]:
    """A validate call's keyword arguments, without the check's enforcement fields."""
    return {
        key: value
        for key, value in call.kwargs.items()
        if key not in _ENFORCEMENT_OPTIONS
    }


def _reject_files_then(
    verdict: GuardrailValidationResult,
) -> Callable[..., GuardrailValidationResult]:
    def evaluate(*args: Any, **kwargs: Any) -> GuardrailValidationResult:
        if kwargs.get("attachments"):
            raise _rejection(400)
        return verdict

    return evaluate


_FAILED = GuardrailValidationResult(
    result=GuardrailValidationResultType.VALIDATION_FAILED, reason="email found"
)
_MESSAGE_HOOKS = [
    pytest.param(
        GuardrailScope.AGENT,
        lambda middleware, state: _hook(middleware, "before_agent").abefore_agent(
            state, MagicMock()
        ),
        id="agent",
    ),
    pytest.param(GuardrailScope.LLM, call_model_hook, id="llm"),
]


class TestAttachmentRejection:
    """A validate call whose attachment references the backend rejects (HTTP 400)
    is re-evaluated on the text alone, so a file never disables the guardrail."""

    async def test_an_llm_input_check_retried_on_the_text_records_no_file(
        self, evaluate: MagicMock
    ) -> None:
        evaluate.side_effect = _reject_files_then(_PASSED)
        middleware = _pii([GuardrailScope.LLM], stage=_PRE)
        text = f"mail me at a@b.com {_block(_wire())}"

        updates = await call_model_hook(
            middleware, {"messages": [HumanMessage(content=text)]}
        )

        assert len(evaluate.call_args_list) == 2
        assert _files_sent(updates) == {}

    @pytest.mark.parametrize(("scope", "run_input_check"), _MESSAGE_HOOKS)
    async def test_message_hook_applies_the_text_only_verdict(
        self,
        evaluate: MagicMock,
        caplog: pytest.LogCaptureFixture,
        scope: GuardrailScope,
        run_input_check: Any,
    ) -> None:
        evaluate.side_effect = _reject_files_then(_FAILED)
        text = f"mail me at a@b.com {_block(_wire())}"
        middleware = _pii([scope], stage=_PRE, action=BlockAction())

        with pytest.raises(AgentRuntimeError) as exc_info:
            await run_input_check(
                middleware, {"messages": [HumanMessage(content=text)]}
            )

        assert exc_info.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
        )
        with_files, text_only = evaluate.call_args_list
        assert _forwarded(with_files) == [(_HELD_ID, "cv.pdf", "application/pdf")]
        checked = (
            text if scope == GuardrailScope.AGENT else json.dumps({"User prompt": text})
        )
        assert text_only.args == (checked, middleware._guardrail)
        assert _file_options(text_only) == {}
        assert "rejected the attachment references" in caplog.text

    @pytest.mark.parametrize(
        "content",
        [
            pytest.param(f"hi {_block(_wire())}", id="with-files"),
            pytest.param("hi", id="text-only"),
        ],
    )
    async def test_message_hook_stops_on_a_centralized_block_without_retrying(
        self, evaluate: MagicMock, content: str
    ) -> None:
        request = httpx.Request(
            "POST",
            "https://cloud.uipath.com/org/tenant/agentsruntime_/api/execution/guardrails/validate",
        )
        response = httpx.Response(
            400,
            request=request,
            headers={"X-UiPath-LlmGateway-ErrorCode": "3040"},
            json={
                "message": "Request rejected due to Centralized guardrails Harmful content: a@b.com",
                "problem": {"errorCode": "Agent.CentralizedGuardrailBlocked"},
            },
        )
        status_error = httpx.HTTPStatusError("400", request=request, response=response)
        blocked = EnrichedException(status_error)
        blocked.__cause__ = status_error  # as the SDK's `raise ... from e` does
        evaluate.side_effect = blocked
        middleware = _pii([GuardrailScope.LLM], stage=_PRE, action=LogAction())

        with pytest.raises(AgentRuntimeError) as exc_info:
            await call_model_hook(
                middleware, {"messages": [HumanMessage(content=content)]}
            )

        assert exc_info.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
        )
        assert "Harmful content" in exc_info.value.error_info.detail
        assert "a@b.com" not in exc_info.value.error_info.detail
        assert evaluate.call_count == 1

    @pytest.mark.parametrize(
        ("status", "content"),
        [
            pytest.param(400, "mail me at a@b.com", id="400-without-files"),
            pytest.param(500, f"mail me {_block(_wire())}", id="500-with-files"),
        ],
    )
    async def test_message_hook_ends_the_run_on_other_failures(
        self,
        evaluate: MagicMock,
        status: int,
        content: str,
    ) -> None:
        evaluate.side_effect = _rejection(status)
        middleware = _pii([GuardrailScope.LLM], stage=_PRE, action=BlockAction())
        state = {"messages": [HumanMessage(content=content)]}

        with pytest.raises(AgentRuntimeError) as exc_info:
            await call_model_hook(middleware, state)

        assert evaluate.call_count == 1
        assert exc_info.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
        )
        assert exc_info.value.error_info.status == status
        assert middleware._name in exc_info.value.error_info.detail
        assert isinstance(exc_info.value.__cause__, EnrichedException)

    @pytest.mark.parametrize(
        ("stage", "args", "result"),
        [
            pytest.param(_PRE, {"document": _wire()}, "done", id="pre"),
            pytest.param(
                _POST,
                {"q": "x"},
                json.dumps({"report": _wire(_OTHER_ID, "report.pdf")}),
                id="post",
            ),
        ],
    )
    async def test_tool_hook_applies_the_text_only_verdict(
        self,
        evaluate: MagicMock,
        stage: GuardrailExecutionStage,
        args: dict[str, Any],
        result: str,
    ) -> None:
        evaluate.side_effect = _reject_files_then(_FAILED)
        middleware = _pii(
            [GuardrailScope.TOOL], stage=stage, tools=["analyze"], action=BlockAction()
        )

        with pytest.raises(AgentRuntimeError):
            await _hook(middleware, "wrap_tool_call").awrap_tool_call(
                TestToolHook._request(args, TestToolHook._held_state()),
                TestToolHook._returning(result),
            )

        with_files, text_only = evaluate.call_args_list
        assert with_files.kwargs["attachments"]
        assert text_only.args == (with_files.args[0], middleware._guardrail)
        assert _file_options(text_only) == {}

    async def test_tool_hook_ends_the_run_on_a_400_without_files(
        self, evaluate: MagicMock
    ) -> None:
        evaluate.side_effect = _rejection(400)
        middleware = _pii(
            [GuardrailScope.TOOL], stage=_PRE, tools=["analyze"], action=BlockAction()
        )
        tool = AsyncMock(return_value=ToolMessage(content="done", tool_call_id="tc"))
        hook = _hook(middleware, "wrap_tool_call")
        request = TestToolHook._request({"q": "x"}, TestToolHook._held_state())

        with pytest.raises(AgentRuntimeError) as exc_info:
            await hook.awrap_tool_call(request, tool)

        assert evaluate.call_count == 1
        tool.assert_not_called()
        assert exc_info.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
        )
        assert isinstance(exc_info.value.__cause__, EnrichedException)


class _ContextRecorder(GuardrailAction):
    """Records the files the middleware publishes to the action."""

    def __init__(self) -> None:
        self.files: list[list[tuple[str, str]]] = []

    def handle_validation_result(
        self, result: Any, data: Any, guardrail_name: str
    ) -> Any:
        context = current_action_context()
        assert context is not None
        self.files.append([(a.id, a.file_name) for a in context.attachments])
        return None


class TestFilesPublishedToTheAction:
    """The action is told the files sent with the evaluation whose verdict it handles."""

    @pytest.mark.parametrize(("scope", "run_input_check"), _MESSAGE_HOOKS)
    async def test_a_message_check_publishes_the_files_it_sent(
        self, evaluate: MagicMock, scope: GuardrailScope, run_input_check: Any
    ) -> None:
        evaluate.return_value = _FAILED
        recorder = _ContextRecorder()
        middleware = _pii([scope], stage=_PRE, action=recorder)
        text = f"mail me at a@b.com {_block(_wire())}"

        await run_input_check(middleware, {"messages": [HumanMessage(content=text)]})

        assert recorder.files == [[(_HELD_ID, "cv.pdf")]]

    @pytest.mark.parametrize("stage", [_PRE, _POST])
    async def test_a_tool_check_publishes_the_files_it_sent(
        self, evaluate: MagicMock, stage: GuardrailExecutionStage
    ) -> None:
        evaluate.return_value = _FAILED
        recorder = _ContextRecorder()
        middleware = _pii(
            [GuardrailScope.TOOL], stage=stage, tools=["analyze"], action=recorder
        )
        wire = json.dumps(_wire())
        request = TestToolHook._request(
            {"document": _wire()}, TestToolHook._held_state()
        )

        await _hook(middleware, "wrap_tool_call").awrap_tool_call(
            request, TestToolHook._returning(wire)
        )

        assert recorder.files == [[(_HELD_ID, "cv.pdf")]]

    @pytest.mark.parametrize(("scope", "run_input_check"), _MESSAGE_HOOKS)
    async def test_a_text_only_retry_publishes_no_files(
        self, evaluate: MagicMock, scope: GuardrailScope, run_input_check: Any
    ) -> None:
        evaluate.side_effect = _reject_files_then(_FAILED)
        recorder = _ContextRecorder()
        middleware = _pii([scope], stage=_PRE, action=recorder)
        text = f"mail me at a@b.com {_block(_wire())}"

        await run_input_check(middleware, {"messages": [HumanMessage(content=text)]})

        assert recorder.files == [[]]

    async def test_a_text_scoped_check_publishes_no_files(
        self, evaluate: MagicMock
    ) -> None:
        evaluate.return_value = _FAILED
        recorder = _ContextRecorder()
        middleware = _pii(
            [GuardrailScope.AGENT],
            stage=_PRE,
            action=recorder,
            detection_scope=DetectionScope.TEXT,
        )
        state = cast(
            AgentState[Any],
            {"messages": [HumanMessage(content=f"a@b.com {_block(_wire())}")]},
        )

        await _hook(middleware, "before_agent").abefore_agent(state, MagicMock())

        assert recorder.files == [[]]


_FACTORIES: dict[str, Callable[..., Any]] = {
    "llm_as_judge": lambda **kwargs: UiPathLLMAsJudgeMiddleware(
        scopes=[GuardrailScope.AGENT],
        action=_LOG,
        guardrail_text="No financial advice.",
        model="gpt-4o-2024-08-06",
        **kwargs,
    ),
    "pii_detection": lambda **kwargs: UiPathPIIDetectionMiddleware(
        scopes=[GuardrailScope.AGENT],
        action=_LOG,
        entities=[PIIDetectionEntity(PIIDetectionEntityType.EMAIL)],
        **kwargs,
    ),
    "harmful_content": lambda **kwargs: UiPathHarmfulContentMiddleware(
        scopes=[GuardrailScope.AGENT],
        action=_LOG,
        entities=[HarmfulContentEntity("Hate")],
        **kwargs,
    ),
    "prompt_injection": lambda **kwargs: UiPathPromptInjectionMiddleware(
        action=_LOG, **kwargs
    ),
    "user_prompt_attacks": lambda **kwargs: UiPathUserPromptAttacksMiddleware(
        action=_LOG, **kwargs
    ),
    "intellectual_property": lambda **kwargs: UiPathIntellectualPropertyMiddleware(
        scopes=[GuardrailScope.AGENT], action=_LOG, entities=["Text"], **kwargs
    ),
    "byo": lambda **kwargs: UiPathByoGuardrailMiddleware(
        validator_name="my-validator",
        scopes=[GuardrailScope.AGENT],
        action=_LOG,
        **kwargs,
    ),
}


def _scope_parameters(middleware: Any) -> list[tuple[str, Any]]:
    return [
        (p.id, p.value)
        for p in middleware._guardrail.validator_parameters
        if p.id.lower() == "detectionscope"
    ]


@pytest.mark.parametrize("factory", list(_FACTORIES.values()), ids=list(_FACTORIES))
class TestDetectionScope:
    def test_none_sends_no_parameter(self, factory: Callable[..., Any]) -> None:
        middleware = factory()

        assert middleware.detection_scope is None
        assert _scope_parameters(middleware) == []
        assert (
            middleware._guardrail.validator_parameters
            == middleware._create_guardrail().validator_parameters
        )

    @pytest.mark.parametrize(
        "value,expected",
        [
            (DetectionScope.TEXT, DetectionScope.TEXT),
            (DetectionScope.BOTH, DetectionScope.BOTH),
            ("Files", DetectionScope.FILES),
        ],
    )
    def test_sends_the_scope(
        self, factory: Callable[..., Any], value: Any, expected: DetectionScope
    ) -> None:
        middleware = factory(detection_scope=value)

        assert middleware.detection_scope is expected
        assert _scope_parameters(middleware) == [("detectionScope", expected.value)]
        (parameter,) = [
            p
            for p in middleware._guardrail.validator_parameters
            if p.id == "detectionScope"
        ]
        assert isinstance(parameter, EnumParameterValue)
        assert parameter.parameter_type == "enum"

    @pytest.mark.parametrize("value", ["files", "", 123])
    def test_rejects_anything_else(
        self, factory: Callable[..., Any], value: Any
    ) -> None:
        with pytest.raises(
            ValueError, match="detection_scope must be a DetectionScope member"
        ):
            factory(detection_scope=value)


class _Model(GenericFakeChatModel):
    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "_Model":
        return self


@tool
def analyze(document: dict[str, Any]) -> str:
    """Analyze a document."""
    return "It is a CV."


@tool
def fetch(query: str) -> str:
    """Fetch a report."""
    return json.dumps({"report": _wire(_THIRD_ID, "report.pdf")})


def _calls(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


class TestAgentRun:
    @staticmethod
    def _agent(middleware: Any) -> Any:
        model = _Model(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "analyze",
                                "args": {"document": {"ID": _HELD_ID}},
                                "id": "tc1",
                            }
                        ],
                    ),
                    AIMessage(content="The CV is fine."),
                ]
            )
        )
        return create_agent(model=model, tools=[analyze], middleware=[*middleware])

    async def test_a_run_without_files_sends_text_only_calls(
        self, evaluate: MagicMock
    ) -> None:
        middleware = _pii(
            [GuardrailScope.AGENT, GuardrailScope.LLM, GuardrailScope.TOOL],
            tools=["analyze"],
            detection_scope=None,
        )

        await self._agent(middleware).ainvoke(
            {"messages": [HumanMessage(content="Is this a CV?")]}
        )

        assert len(evaluate.call_args_list) == 8
        for call in evaluate.call_args_list:
            assert len(call.args) == 2
            assert call.args[1] is middleware._guardrail
            assert _file_options(call) == {}

    async def test_a_run_forwards_the_files_each_hook_may_see(
        self, evaluate: MagicMock
    ) -> None:
        text = f"Is this a CV? {_block(_wire(), _wire(_OTHER_ID, 'b.csv', 'text/csv'))}"
        middleware = _pii(
            [GuardrailScope.AGENT, GuardrailScope.LLM, GuardrailScope.TOOL],
            tools=["analyze"],
        )

        await self._agent(middleware).ainvoke(
            {"messages": [HumanMessage(content=text)]}
        )

        seen = [
            (call.args[0], [a[0] for a in _forwarded(call)])
            for call in evaluate.call_args_list
        ]
        assert seen[0] == (text, [_HELD_ID, _OTHER_ID])
        assert ({"document": {"ID": _HELD_ID}}, [_HELD_ID]) in seen
        second_model_input = json.dumps({"analyze": "It is a CV."})
        assert (second_model_input, []) in seen
        assert seen[-1] == ("The CV is fine.", [])

    async def test_each_guardrail_sends_a_held_file_to_its_input_check_once(
        self, evaluate: MagicMock
    ) -> None:
        """The record survives between model calls, one per guardrail, though both
        write it in the same step."""
        first = _pii([GuardrailScope.LLM], stage=_PRE)
        second = _pii([GuardrailScope.LLM], stage=_PRE, name="Second")
        model = _Model(
            messages=iter(
                [
                    _calls("fetch", {"query": "q"}, "f1"),
                    _calls("analyze", {"document": {"ID": _THIRD_ID}}, "a1"),
                    AIMessage(content="The report is fine."),
                ]
            )
        )
        agent = create_agent(
            model=model,
            tools=[fetch, analyze],
            middleware=[*first, *second],
            checkpointer=InMemorySaver(),
        )
        config: Any = {"configurable": {"thread_id": "t"}}
        text = f"Check it. {_block(_wire(), _wire(_OTHER_ID, 'b.csv', 'text/csv'))}"

        await agent.ainvoke({"messages": [HumanMessage(content=text)]}, config)

        for middleware in (first, second):
            sent = [
                [a[0] for a in _forwarded(call)]
                for call in evaluate.call_args_list
                if call.args[1] is middleware._guardrail
            ]
            assert sent == [[_HELD_ID, _OTHER_ID], [_THIRD_ID], []]
        held = (_HELD_ID, _OTHER_ID, _THIRD_ID)
        assert agent.get_state(config).values[_FILES_SENT_KEY] == {
            **_sent_by(first, *held),
            **_sent_by(second, *held),
        }
