"""Inline media of the new messages becomes attachments a guardrail can read."""

import hashlib
import logging
from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from uipath.platform.guardrails import BuiltInValidatorGuardrail
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.attachments.inline_media import (
    _UploadedIds,
    reads_inline_media,
    upload_inline_media,
)
from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode

from .fake_uploads import FakeUploads, b64, image_block, patch_uploads, png

_PNG = png()
_PDF = b"%PDF-1.4 cv"
_WAV = b"RIFF\x04\x00\x00\x00WAVE"
_MP4 = b"\x00\x00\x00\x18ftypmp42"
_SVG = b"<svg xmlns='http://www.w3.org/2000/svg'/>"
_NOTE = "Zoë lives here"
_PNG_URL = f"data:image/png;base64,{b64(_PNG)}"
_LINK = "https://files.example.com/card.png?sig=secret"
_CACHED = {"cache_control": {"type": "ephemeral"}}
_V0_TEXT = {"type": "file", "source_type": "text", "mime_type": "text/plain"}
_BEDROCK = {"format": "png", "source": {"bytes": b"other"}}


def _short(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()[:8]


_IMAGE_NAME = f"inline-image-{_short(_PNG)}.png"
_PDF_NAME = f"inline-file-{_short(_PDF)}.pdf"


@pytest.fixture
def orchestrator(monkeypatch: pytest.MonkeyPatch) -> FakeUploads:
    return patch_uploads(monkeypatch)


def _upload(*parts: Any, held: tuple[str, ...] = ()) -> dict[str, Any]:
    return upload_inline_media([HumanMessage(content=list(parts))], "Files", held)


def _error(*parts: Any) -> AgentRuntimeError:
    with pytest.raises(AgentRuntimeError) as raised:
        _upload(*parts)
    assert raised.value.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR
    )
    return raised.value


class TestShapes:
    @pytest.mark.parametrize(
        ("part", "content", "name", "mime_type"),
        [
            pytest.param(
                {"type": "image", "base64": b64(_PNG), "mime_type": "image/png"},
                _PNG,
                _IMAGE_NAME,
                "image/png",
                id="standard",
            ),
            pytest.param(
                {"type": "image", "base64": b64(_PNG)},
                _PNG,
                _IMAGE_NAME,
                "image/png",
                id="standard-without-a-type",
            ),
            pytest.param(
                {
                    "type": "file",
                    "base64": b64(_PDF),
                    "mime_type": "application/pdf",
                    "extras": {"filename": "cv.pdf"},
                },
                _PDF,
                "cv.pdf",
                "application/pdf",
                id="standard-file-with-a-name",
            ),
            pytest.param(
                {"type": "video", "base64": b64(_MP4), "mime_type": "video/mp4"},
                _MP4,
                f"inline-video-{_short(_MP4)}.mp4",
                "video/mp4",
                id="standard-video",
            ),
            pytest.param(
                {
                    "type": "image",
                    "source_type": "base64",
                    "data": b64(_PNG),
                    "mime_type": "image/png",
                },
                _PNG,
                _IMAGE_NAME,
                "image/png",
                id="v0",
            ),
            pytest.param(
                {
                    "type": "file",
                    "source_type": "text",
                    "text": _NOTE,
                    "mime_type": "text/plain",
                },
                _NOTE.encode(),
                f"inline-file-{_short(_NOTE.encode())}.txt",
                "text/plain",
                id="v0-text",
            ),
            pytest.param(
                {"type": "image_url", "image_url": {"url": _PNG_URL}},
                _PNG,
                _IMAGE_NAME,
                "image/png",
                id="openai-chat",
            ),
            pytest.param(
                {"type": "image_url", "image_url": _PNG_URL},
                _PNG,
                _IMAGE_NAME,
                "image/png",
                id="openai-chat-bare-string",
            ),
            pytest.param(
                {
                    "type": "file",
                    "file": {
                        "filename": "cv.pdf",
                        "file_data": f"data:application/pdf;base64,{b64(_PDF)}",
                    },
                },
                _PDF,
                "cv.pdf",
                "application/pdf",
                id="openai-chat-file",
            ),
            pytest.param(
                {"type": "input_image", "image_url": _PNG_URL},
                _PNG,
                _IMAGE_NAME,
                "image/png",
                id="openai-responses",
            ),
            pytest.param(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": b64(_PNG),
                    },
                },
                _PNG,
                _IMAGE_NAME,
                "image/png",
                id="anthropic-image",
            ),
            pytest.param(
                {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": b64(_PDF),
                    },
                },
                _PDF,
                _PDF_NAME,
                "application/pdf",
                id="anthropic-document",
            ),
            pytest.param(
                {
                    "type": "document",
                    "source": {
                        "type": "text",
                        "media_type": "text/plain",
                        "data": _NOTE,
                    },
                },
                _NOTE.encode(),
                f"inline-file-{_short(_NOTE.encode())}.txt",
                "text/plain",
                id="anthropic-text-document",
            ),
            pytest.param(
                {"type": "image", "data": b64(_PNG), "mimeType": "image/png"},
                _PNG,
                _IMAGE_NAME,
                "image/png",
                id="mcp",
            ),
            pytest.param(
                {"type": "media", "data": _PNG, "mime_type": "image/png"},
                _PNG,
                _IMAGE_NAME,
                "image/png",
                id="google-bytes",
            ),
            pytest.param(
                {"type": "media", "data": b64(_PDF), "mime_type": "application/pdf"},
                _PDF,
                _PDF_NAME,
                "application/pdf",
                id="google-base64",
            ),
            pytest.param(
                {"type": "image", "url": _PNG_URL},
                _PNG,
                _IMAGE_NAME,
                "image/png",
                id="data-url",
            ),
            pytest.param(
                {
                    "type": "image",
                    "url": "data:image/svg+xml;charset=utf-8,"
                    "%3Csvg xmlns='http://www.w3.org/2000/svg'/%3E",
                },
                _SVG,
                f"inline-image-{_short(_SVG)}.svg",
                "image/svg+xml",
                id="data-url-percent-encoded",
            ),
            pytest.param(
                {
                    "type": "non_standard",
                    "value": {
                        "type": "image",
                        "data": b64(_PNG),
                        "mimeType": "image/png",
                    },
                },
                _PNG,
                _IMAGE_NAME,
                "image/png",
                id="non-standard",
            ),
        ],
    )
    def test_a_part_is_uploaded_with_its_own_bytes_type_and_name(
        self,
        orchestrator: FakeUploads,
        part: dict[str, Any],
        content: bytes,
        name: str,
        mime_type: str,
    ) -> None:
        attachments = _upload(part)

        [upload] = orchestrator.uploads
        assert (upload.content, upload.name) == (content, name)
        assert upload.folder_key == "folder"
        [(key, attachment)] = attachments.items()
        assert key == str(attachment.id) == upload.id
        assert (attachment.full_name, attachment.mime_type) == (name, mime_type)

    @pytest.mark.parametrize(
        "part",
        [
            {"type": "image_url", "image_url": {"url": _PNG_URL}, **_CACHED},
            {"type": "image_url", "image_url": {"url": _PNG_URL}, "id": "card"},
            {"type": "image_url", "image_url": {"url": _PNG_URL}, "extras": {"a": "b"}},
            {"type": "image_url", "image_url": _PNG_URL, **_CACHED},
        ],
        ids=["cache-control", "id", "extras", "bare-string"],
    )
    def test_an_openai_image_with_extra_keys_is_read(
        self, orchestrator: FakeUploads, part: dict[str, Any]
    ) -> None:
        [attachment] = _upload(part).values()

        assert [upload.content for upload in orchestrator.uploads] == [_PNG]
        assert (attachment.full_name, attachment.mime_type) == (
            _IMAGE_NAME,
            "image/png",
        )

    @pytest.mark.parametrize(
        "file_data",
        [
            f"data:text/plain;charset=utf-8;base64,{b64(_NOTE.encode())}",
            f"data:text/plain;base64,\n{b64(_NOTE.encode())}\n",
            b64(_NOTE.encode()),
        ],
        ids=["type-parameter", "split-over-lines", "no-data-url"],
    )
    def test_the_data_of_an_openai_file_is_read(
        self, orchestrator: FakeUploads, file_data: str
    ) -> None:
        file = {"filename": "note.txt", "file_data": file_data}

        [attachment] = _upload({"type": "file", "file": file}).values()

        assert [upload.content for upload in orchestrator.uploads] == [_NOTE.encode()]
        assert (attachment.full_name, attachment.mime_type) == (
            "note.txt",
            "text/plain",
        )

    @pytest.mark.parametrize(
        "part",
        [
            {"type": "image", "base64": "", "data": b64(_PNG)},
            {"type": "image", "base64": None, "data": b64(_PNG)},
            {
                "type": "image",
                "source_type": "base64",
                "data": "",
                "base64": b64(_PNG),
            },
            {"type": "image_url", "base64": "", "image_url": {"url": _PNG_URL}},
        ],
        ids=["empty-base64", "no-base64", "v0-empty-data", "openai-chat"],
    )
    def test_an_empty_source_beside_a_filled_one_is_not_read(
        self, orchestrator: FakeUploads, part: dict[str, Any]
    ) -> None:
        assert len(_upload({**part, "mime_type": "image/png"})) == 1
        assert [upload.content for upload in orchestrator.uploads] == [_PNG]

    def test_the_caption_of_an_image_is_not_a_second_source(
        self, orchestrator: FakeUploads
    ) -> None:
        _upload({**image_block(_PNG), "text": "A business card"})

        assert [upload.content for upload in orchestrator.uploads] == [_PNG]

    def test_openai_audio_is_uploaded_as_audio(self, orchestrator: FakeUploads) -> None:
        audio = {"data": b64(_WAV), "format": "wav"}

        [attachment] = _upload({"type": "input_audio", "input_audio": audio}).values()

        assert orchestrator.uploads[0].content == _WAV
        assert attachment.mime_type == "audio/wav"
        assert attachment.full_name.startswith(f"inline-audio-{_short(_WAV)}")

    def test_base64_split_over_lines_is_read(self, orchestrator: FakeUploads) -> None:
        encoded = b64(_PNG)

        _upload({"type": "image", "base64": f"{encoded[:8]}\n{encoded[8:]}\n"})

        assert orchestrator.uploads[0].content == _PNG

    @pytest.mark.parametrize(
        "part",
        [
            {"type": "image", "base64": "", "mime_type": "image/png"},
            {"type": "image", "data": "", "mimeType": "image/png"},
            {"type": "media", "data": b"", "mime_type": "image/png"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,"}},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,"},
                **_CACHED,
            },
            {"type": "file", "file": {"filename": "a.txt", "file_data": ""}},
            {"type": "image", "base64": "", "data": None},
        ],
        ids=[
            "standard",
            "mcp",
            "google",
            "data-url",
            "data-url-with-extra-keys",
            "openai-chat-file",
            "two-empty-sources",
        ],
    )
    def test_a_part_with_empty_data_gives_no_attachment(
        self, orchestrator: FakeUploads, part: dict[str, Any]
    ) -> None:
        assert _upload(part) == {}
        assert orchestrator.uploads == []

    def test_a_long_file_name_is_cut(self, orchestrator: FakeUploads) -> None:
        [attachment] = _upload(image_block(_PNG, filename=f"{'a' * 300}.png")).values()

        assert attachment.full_name == "a" * 260
        assert orchestrator.uploads[0].name == "a" * 260

    def test_only_the_media_of_the_new_messages_is_uploaded(
        self, orchestrator: FakeUploads
    ) -> None:
        messages: list[BaseMessage] = [
            HumanMessage(content=[image_block(png("old"))]),
            AIMessage(content=[image_block(png("answer"))]),
            ToolMessage(
                content=[{"type": "text", "text": "a card"}, image_block(png("new"))],
                tool_call_id="c1",
            ),
        ]

        upload_inline_media(messages, "Files", ())

        assert [u.content for u in orchestrator.uploads] == [png("new")]


class TestOddTypes:
    @pytest.mark.parametrize(
        "mime_type", ["not a type", "image/png\r\nX: y", f"image/{'x' * 300}"]
    )
    def test_the_type_is_one_the_validate_api_takes(
        self,
        orchestrator: FakeUploads,
        caplog: pytest.LogCaptureFixture,
        mime_type: str,
    ) -> None:
        """A tool's odd type is not sent, and a failed link doesn't stop the check."""
        orchestrator.link_error = RuntimeError("no access")
        part = {"type": "image", "data": b64(b"scan"), "mimeType": mime_type}

        with caplog.at_level(logging.WARNING):
            [attachment] = _upload(part).values()

        assert attachment.mime_type == "application/octet-stream"
        assert "link" in caplog.text

    def test_the_types_parameters_are_dropped(self, orchestrator: FakeUploads) -> None:
        part = {"type": "file", "data": b64(b"a,b"), "mimeType": "text/csv; header=1"}

        [attachment] = _upload(part).values()

        assert attachment.mime_type == "text/csv"


class TestJobLink:
    def test_the_file_is_linked_to_the_running_job(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        job_key = str(uuid4())
        orchestrator = patch_uploads(monkeypatch, job_key=job_key)

        [key] = _upload(image_block(_PNG))

        assert orchestrator.links == [(key, job_key)]

    def test_without_a_job_the_file_is_uploaded_and_not_linked(
        self, orchestrator: FakeUploads, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("UIPATH_JOB_KEY")
        content = png(str(uuid4()))

        attachments = _upload(image_block(content))

        assert list(attachments) == orchestrator.ids
        assert orchestrator.links == []


class TestMediaThatCannotBeSent:
    @pytest.mark.parametrize(
        ("part", "described"),
        [
            pytest.param(
                {"type": "image_url", "image_url": {"url": _LINK}},
                "an image given as a URL",
                id="image-url",
            ),
            pytest.param(
                {"type": "image_url", "image_url": {"url": _LINK}, **_CACHED},
                "an image given as a URL",
                id="image-url-with-extra-keys",
            ),
            pytest.param(
                {"type": "file", "url": _LINK}, "a file given as a URL", id="file-url"
            ),
            pytest.param(
                {
                    "type": "media",
                    "file_uri": "gs://bucket/secret.mp4",
                    "mime_type": "video/mp4",
                },
                "a video given as a URL",
                id="google-file-uri",
            ),
            pytest.param(
                {
                    "type": "media",
                    "data": "",
                    "file_uri": "gs://bucket/secret.mp4",
                    "mime_type": "video/mp4",
                },
                "a video given as a URL",
                id="empty-data-beside-a-file-uri",
            ),
            pytest.param(
                {"type": "file", "file": {"file_id": "file-secret"}},
                "a file given as a provider's file id",
                id="openai-file-id",
            ),
            pytest.param(
                {"type": "image", "source": {"type": "file", "file_id": "secret"}},
                "an image given as a provider's file id",
                id="anthropic-file-id",
            ),
            pytest.param(
                {"type": "image", "base64": "", "file_id": "file-secret"},
                "an image given as a provider's file id",
                id="empty-data-beside-a-file-id",
            ),
            pytest.param(
                {"type": "audio", "base64": "secret!!", "mime_type": "audio/wav"},
                "an audio file whose content cannot be read",
                id="invalid-base64",
            ),
            pytest.param(
                {"type": "image", "secret": "shape"},
                "an image whose content cannot be read",
                id="unknown-shape",
            ),
        ],
    )
    def test_it_ends_the_run_before_any_upload(
        self, orchestrator: FakeUploads, part: dict[str, Any], described: str
    ) -> None:
        error = _error(image_block(_PNG), part)

        assert error.error_info.category == UiPathErrorCategory.USER
        assert "'Files'" in error.error_info.detail
        assert described in error.error_info.detail
        assert "secret" not in str(error.error_info)
        assert orchestrator.uploads == []

    @pytest.mark.parametrize(
        "part",
        [
            {**image_block(_PNG), "url": _LINK},
            {**image_block(_PNG), "source_type": "base64", "data": b64(b"other")},
            {**image_block(_PNG), "type": "image_url", "image_url": {"url": _PNG_URL}},
            {
                **image_block(_PNG),
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": b64(b"other"),
                },
            },
            {**image_block(_PNG), "type": "file", "file": {"file_data": _PNG_URL}},
            {**_V0_TEXT, "text": _NOTE, "base64": b64(_PDF)},
            {**_V0_TEXT, "text": "", "base64": b64(_PDF)},
            {**_V0_TEXT, "url": _LINK},
            {
                "type": "image",
                "data": b64(_PNG),
                "mimeType": "image/png",
                "image": _BEDROCK,
            },
            {
                "type": "video",
                "data": b64(_MP4),
                "mimeType": "video/mp4",
                "video": _BEDROCK,
            },
            {
                "type": "document",
                "source": {"type": "text", "media_type": "text/plain", "data": _NOTE},
                "document": _BEDROCK,
            },
            {
                "type": "image_url",
                "image_url": {"url": _PNG_URL},
                "imageUrl": {"url": f"data:image/png;base64,{b64(b'other')}"},
            },
        ],
        ids=[
            "standard",
            "v0",
            "openai-chat",
            "anthropic",
            "openai-chat-file",
            "v0-text",
            "v0-empty-text",
            "v0-text-left-out",
            "bedrock-image",
            "bedrock-video",
            "bedrock-document",
            "bedrock-image-url",
        ],
    )
    def test_a_part_with_two_sources_ends_the_run(
        self, orchestrator: FakeUploads, part: dict[str, Any]
    ) -> None:
        """The provider reads one of the two, and the check can't tell which."""
        _error(part)

        assert orchestrator.uploads == []

    def test_more_than_five_files_end_the_run_before_any_upload(
        self, orchestrator: FakeUploads
    ) -> None:
        error = _error(*[image_block(png(str(i))) for i in range(6)])

        assert error.error_info.category == UiPathErrorCategory.USER
        assert "'Files'" in error.error_info.detail
        assert orchestrator.uploads == []

    def test_the_same_image_six_times_is_one_file(
        self, orchestrator: FakeUploads
    ) -> None:
        assert len(_upload(*[image_block(_PNG)] * 6)) == 1
        assert len(orchestrator.uploads) == 1

    def test_a_failed_upload_ends_the_run_with_its_cause(
        self, orchestrator: FakeUploads
    ) -> None:
        orchestrator.upload_error = RuntimeError(_LINK)

        error = _error(image_block(_PNG))

        assert error.error_info.category == UiPathErrorCategory.SYSTEM
        assert "'Files'" in error.error_info.detail
        assert "secret" not in error.error_info.detail
        assert error.__cause__ is orchestrator.upload_error


class TestHeldFiles:
    def test_an_image_of_a_held_file_is_not_uploaded(
        self, orchestrator: FakeUploads
    ) -> None:
        held = str(uuid4())
        tagged = image_block(_PNG, uipath_attachment_id=held.upper())

        assert _upload(tagged, held=(held,)) == {}
        assert orchestrator.uploads == []

    def test_a_tag_the_run_does_not_hold_is_not_trusted(
        self, orchestrator: FakeUploads
    ) -> None:
        tagged = image_block(_PNG, uipath_attachment_id=str(uuid4()))

        assert list(_upload(tagged, held=(str(uuid4()),))) == orchestrator.ids
        assert len(orchestrator.uploads) == 1


class TestReuse:
    def test_the_same_image_is_uploaded_once_per_job(
        self, orchestrator: FakeUploads, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        first = _upload(image_block(_PNG))
        again = _upload(image_block(_PNG))
        monkeypatch.setenv("UIPATH_JOB_KEY", str(uuid4()))
        other_job = _upload(image_block(_PNG))

        assert list(first) == list(again) == orchestrator.ids[:1]
        assert list(other_job) == orchestrator.ids[1:]
        assert len(orchestrator.uploads) == 2

    def test_the_ids_kept_are_bounded(self) -> None:
        ids = _UploadedIds(size=2)
        for name in "abc":
            ids.put((name,), UUID(int=ord(name)))

        assert ids.get(("a",)) is None
        assert ids.get(("c",)) == UUID(int=ord("c"))


@pytest.mark.parametrize(
    ("scope", "byo", "reads"),
    [
        ("Files", None, True),
        ("Both", None, True),
        ("Text", None, False),
        ("Files", "my-validator", False),
    ],
)
def test_only_a_files_check_of_a_built_in_validator_reads_inline_media(
    scope: str, byo: str | None, reads: bool
) -> None:
    guardrail = BuiltInValidatorGuardrail.model_validate(
        {
            "$guardrailType": "builtInValidator",
            "id": "g",
            "name": "Files",
            "description": "",
            "enabledForEvals": True,
            "selector": {"scopes": ["Llm"]},
            "validatorType": "pii_detection",
            "byoValidatorName": byo,
            "validatorParameters": [
                {"$parameterType": "enum", "id": "detectionScope", "value": scope}
            ],
        }
    )

    assert reads_inline_media(guardrail) is reads
