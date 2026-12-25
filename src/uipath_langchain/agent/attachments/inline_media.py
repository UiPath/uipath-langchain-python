"""Inline media of a model's new input, uploaded so that a guardrail can read it.

The validate API takes only the ids of Orchestrator attachments. An image or a file
an author or a tool puts in a message as bytes has none, so an LLM input check that
reads files uploads it first. Low-code agents and the guardrail middleware share this.
"""

import base64
import hashlib
import logging
import mimetypes
import re
import threading
import uuid
from collections import OrderedDict
from collections.abc import Collection, Mapping, Sequence
from typing import Any, NamedTuple, cast
from urllib.parse import unquote, unquote_to_bytes

from langchain_core.messages import BaseMessage, HumanMessage
from uipath.platform import UiPath
from uipath.platform.attachments import Attachment
from uipath.platform.common import UiPathConfig
from uipath.platform.guardrails import (
    BuiltInValidatorGuardrail,
    detection_scope_includes_files,
    mention_id,
)
from uipath.platform.guardrails.attachments import (
    MAX_ATTACHMENTS,
    MAX_FILE_NAME_LENGTH,
)
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain._utils._attachments import ATTACHMENT_ID_EXTRA

from ..exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from ..messages.guardrail_payloads import ForkTask, new_media
from ..multimodal.utils import (
    CONTENT_HEAD_BYTES,
    base_mime_type,
    content_mime_type,
)

logger = logging.getLogger(__name__)

_UNKNOWN_TYPE = "application/octet-stream"
_PLAIN_TYPE = re.compile(r"[\w!#$&^.+-]+/[\w!#$&^.+-]+", re.ASCII)
_MAX_TYPE_LENGTH = 255  # the validate API refuses a longer one

_KINDS = {"image": "an image", "audio": "an audio file", "video": "a video"}
_FILE_KIND = "file"

_SOURCES = ("base64", "data", "url", "file_id", "file_uri", "image_url", "imageUrl")
_NESTED_SOURCES = ("source", "file", "input_audio", "image", "video", "document")


class _InlineFile(NamedTuple):
    digest: str
    name: str
    mime_type: str
    content: bytes


class _UploadedIds:
    """The attachment ids of the content uploaded so far; the oldest are dropped."""

    def __init__(self, size: int = 1024) -> None:
        self._ids: OrderedDict[tuple[str | None, ...], uuid.UUID] = OrderedDict()
        self._size = size
        self._lock = threading.Lock()

    def get(self, key: tuple[str | None, ...]) -> uuid.UUID | None:
        with self._lock:
            return self._ids.get(key)

    def put(self, key: tuple[str | None, ...], attachment_id: uuid.UUID) -> None:
        with self._lock:
            self._ids[key] = attachment_id
            self._ids.move_to_end(key)
            while len(self._ids) > self._size:
                self._ids.popitem(last=False)


_uploaded_ids = _UploadedIds()


def reads_inline_media(guardrail: BuiltInValidatorGuardrail) -> bool:
    """Whether an LLM input check of ``guardrail`` reads files.

    A bring-your-own guardrail reads the text only, whatever its detection scope.
    """
    return detection_scope_includes_files(guardrail) and not getattr(
        guardrail, "byo_validator_name", None
    )


def upload_inline_media(
    messages: Sequence[BaseMessage],
    guardrail_name: str,
    held_ids: Collection[str],
    task: ForkTask | None = None,
) -> dict[str, Attachment]:
    """Upload the inline media of the new messages as attachments of the running job.

    The same content is uploaded once per job in this process, so the guardrails that
    check one message send the same id. Blocks on the network.

    Args:
        messages: The messages the check reads.
        guardrail_name: The guardrail's name, for the errors.
        held_ids: The ids of the files the run holds. An image tagged with one of
            them is that file, and is not uploaded again.
        task: In a fork, its task (see ``new_input``).

    Returns:
        The attachments by id, in message order; empty when there is no inline media.

    Raises:
        AgentRuntimeError: ``TERMINATION_GUARDRAIL_ERROR`` when the check could not
            read all of the media: a part holds no readable bytes, there are more
            files than one check takes, or an upload fails. Nothing is uploaded in
            the first two cases.
    """
    files = _inline_files(messages, guardrail_name, held_ids, task)
    attachments: dict[str, Attachment] = {}
    uipath: UiPath | None = None
    for file in files:
        key = (
            UiPathConfig.organization_id,
            UiPathConfig.tenant_id,
            UiPathConfig.folder_key,
            UiPathConfig.job_key,
            file.digest,
        )
        attachment_id = _uploaded_ids.get(key)
        if attachment_id is None:
            try:
                uipath = uipath or UiPath()
                attachment_id = _upload(uipath, file)
            except Exception as exc:
                raise _upload_error(guardrail_name, exc) from exc
            _uploaded_ids.put(key, attachment_id)
        attachments[str(attachment_id)] = Attachment(
            id=attachment_id, full_name=file.name, mime_type=file.mime_type
        )
    return attachments


def _inline_files(
    messages: Sequence[BaseMessage],
    guardrail_name: str,
    held_ids: Collection[str],
    task: ForkTask | None,
) -> list[_InlineFile]:
    """The distinct files to upload, all of them readable and within the limit."""
    held = {held_id.lower() for held_id in held_ids}
    files: dict[str, _InlineFile] = {}
    for part in new_media(messages, task):
        part = _unwrapped(part)
        if _tagged_id(part) in held:
            continue
        sources = _sources(part)
        if sources:
            part = {k: v for k, v in part.items() if v or k not in _SOURCES}
        block = _standard_block(part)
        # Of two sources, the model's provider picks one.
        content = _content(block) if len(sources) < 2 else None
        if content is None:
            raise _unreadable_error(guardrail_name, block)
        if content:
            file = _inline_file(block, content)
            files.setdefault(file.digest, file)
    if len(files) > MAX_ATTACHMENTS:
        raise _media_error(
            guardrail_name,
            f"the new messages hold {len(files)} images or files, and one check reads "
            f"at most {MAX_ATTACHMENTS}. Send fewer of them at a time.",
        )
    return list(files.values())


def _upload(uipath: UiPath, file: _InlineFile) -> uuid.UUID:
    folder_key = UiPathConfig.folder_key
    attachment_id = uipath.attachments.upload(
        name=file.name, content=file.content, folder_key=folder_key
    )
    job_key = UiPathConfig.job_key
    if job_key:
        try:
            uipath.jobs.link_attachment(
                attachment_key=attachment_id,
                job_key=uuid.UUID(job_key),
                folder_key=folder_key,
            )
        except Exception:
            logger.warning(
                "Could not link attachment %s, uploaded for a guardrail, to the job.",
                attachment_id,
                exc_info=True,
            )
    return attachment_id


def _unwrapped(block: dict[str, Any]) -> dict[str, Any]:
    wrapped = block.get("value")
    if block.get("type") == "non_standard" and isinstance(wrapped, dict):
        return wrapped
    return block


def _tagged_id(part: dict[str, Any]) -> str | None:
    """The id of the attachment the part says its bytes came from."""
    extras = part.get("extras")
    if not isinstance(extras, Mapping):
        return None
    return mention_id({"ID": extras.get(ATTACHMENT_ID_EXTRA)})


def _sources(part: dict[str, Any]) -> list[str]:
    """The keys that hold the part's media, without the empty ones.

    ``text`` counts even when empty, but only where ``source_type`` names it.
    """
    return [
        *(key for key in _SOURCES if part.get(key)),
        *(key for key in _NESTED_SOURCES if isinstance(part.get(key), Mapping)),
        *(["text"] if part.get("source_type") == "text" else []),
    ]


def _standard_block(part: dict[str, Any]) -> dict[str, Any]:
    """The part as a LangChain standard block, or as it is if it has another shape.

    MCP and Google media parts keep theirs: ``data`` with ``mimeType`` or
    ``mime_type``. The content of a ``data:`` URL becomes the block's ``data``.
    """
    block = part
    try:
        [converted] = HumanMessage(content=[part]).content_blocks
        block = _unwrapped(cast(dict[str, Any], converted))
    except Exception:
        logger.debug("Could not read a media part as a standard block.", exc_info=True)
    return _with_data_url_read(_with_openai_source(block))


def _with_openai_source(block: dict[str, Any]) -> dict[str, Any]:
    """The block with the source an OpenAI chat part still nests.

    LangChain does not convert an image with extra keys, such as ``cache_control``,
    or a file whose ``data:`` URL has type parameters or line breaks.
    """
    image, file = block.get("image_url"), block.get("file")
    if image:
        url = image.get("url") if isinstance(image, Mapping) else image
        return {**block, "url": url}
    if not isinstance(file, Mapping):
        return block
    data = file.get("file_data")
    return {
        **block,
        "url" if _is_data_url(data) else "base64": data,
        "file_id": file.get("file_id"),
        "filename": file.get("filename") or block.get("filename"),
    }


def _is_data_url(value: Any) -> bool:
    return isinstance(value, str) and value[:5].lower() == "data:"


def _with_data_url_read(block: dict[str, Any]) -> dict[str, Any]:
    url = block.get("url")
    if not isinstance(url, str) or not _is_data_url(url):
        return block
    header, _, body = url[5:].partition(",")
    mime_type, encoded, _ = header.lower().partition(";base64")
    return {
        **{key: value for key, value in block.items() if key != "url"},
        "base64": unquote(body) if encoded else unquote_to_bytes(body),
        "mime_type": mime_type or block.get("mime_type"),
    }


def _content(block: dict[str, Any]) -> bytes | None:
    """The bytes the block holds, empty for empty data; None if they can't be read."""
    if block.get("url") or block.get("file_id"):
        return None
    text = block.get("text")
    if block.get("type") == "text-plain" and isinstance(text, str):
        return text.encode(errors="replace")
    data = block.get("base64") or block.get("data")
    if data is None:
        data = block.get("base64")
    if isinstance(data, bytes):
        return data
    if not isinstance(data, str):
        return None
    try:
        return base64.b64decode("".join(data.split()), validate=True)
    except ValueError:
        return None


def _inline_file(block: dict[str, Any], content: bytes) -> _InlineFile:
    digest = hashlib.sha256(content).hexdigest()
    extras = block.get("extras")
    name = block.get("filename") or (
        extras.get("filename") if isinstance(extras, Mapping) else None
    )
    name = name.strip() if isinstance(name, str) else ""
    mime_type = base_mime_type(
        content_mime_type(_declared_type(block), name, content[:CONTENT_HEAD_BYTES])
    )
    if len(mime_type) > _MAX_TYPE_LENGTH or not _PLAIN_TYPE.fullmatch(mime_type):
        mime_type = _UNKNOWN_TYPE
    if not name:
        extension = mimetypes.guess_extension(mime_type, strict=False) or ""
        name = f"inline-{_kind(block, mime_type)}-{digest[:8]}{extension}"
    return _InlineFile(digest, name[:MAX_FILE_NAME_LENGTH], mime_type, content)


def _declared_type(block: dict[str, Any]) -> str:
    declared = block.get("mime_type") or block.get("mimeType")
    return declared if isinstance(declared, str) else ""


def _kind(block: dict[str, Any], mime_type: str) -> str:
    """The kind of media, from the block's type (``image_url``) or its content's."""
    described = f"{block.get('type')} {mime_type.partition('/')[0]}"
    return next((kind for kind in _KINDS if kind in described), _FILE_KIND)


def _unreadable_error(guardrail_name: str, block: dict[str, Any]) -> AgentRuntimeError:
    kind = _KINDS.get(_kind(block, _declared_type(block)), "a file")
    if block.get("file_id"):
        found = f"{kind} given as a provider's file id"
    elif block.get("url") or block.get("file_uri"):
        found = f"{kind} given as a URL"
    else:
        found = f"{kind} whose content cannot be read"
    return _media_error(
        guardrail_name,
        f"a new message holds {found}. Send its bytes in the message, or send it as "
        "a job attachment.",
    )


def _media_error(guardrail_name: str, problem: str) -> AgentRuntimeError:
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR,
        title="The guardrail could not check the images or files",
        detail=f"Guardrail '{guardrail_name}' checks files, but {problem}",
        category=UiPathErrorCategory.USER,
    )


def _upload_error(guardrail_name: str, error: Exception) -> AgentRuntimeError:
    # Only the error's type: its message can hold a signed storage URL.
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR,
        title="The guardrail could not check the images or files",
        detail=(
            f"Guardrail '{guardrail_name}' could not be evaluated: uploading an image "
            f"or a file of the new messages failed ({type(error).__name__})."
        ),
        category=UiPathErrorCategory.SYSTEM,
    )
