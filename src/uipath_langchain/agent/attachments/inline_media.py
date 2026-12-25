"""Inline media of the model's new input, uploaded for a guardrail that reads files.

The validate API reads job attachments only, so media that came as bytes in a
message is first stored as an attachment of the running job. The low-code guardrail
node and the guardrail middleware both upload it here.
"""

import base64
import hashlib
import logging
import mimetypes
import re
import uuid
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from pathlib import PureWindowsPath
from threading import Lock
from typing import Any, NamedTuple

import httpx
from langchain_core.messages import BaseMessage, HumanMessage
from uipath.platform import UiPath
from uipath.platform.attachments import Attachment
from uipath.platform.common import UiPathConfig
from uipath.platform.errors import EnrichedException
from uipath.platform.guardrails import (
    BaseGuardrail,
    BuiltInValidatorGuardrail,
    detection_scope_includes_files,
    mention_id,
)
from uipath.platform.guardrails.attachments import MAX_ATTACHMENTS
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain._utils._attachments import (
    ATTACHMENT_ID_EXTRA,
    ATTACHMENT_NAME_EXTRA,
)

from ..exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from ..messages.guardrail_payloads import ForkTask, new_media
from ..multimodal.utils import CONTENT_HEAD_BYTES, base_mime_type, content_mime_type

logger = logging.getLogger(__name__)

_MAX_NAME_LENGTH = 130
_MAX_MIME_TYPE_LENGTH = 255
_MIME_TYPE = re.compile(r"[\w.+-]+/[\w.+-]+", re.ASCII)
_DEFAULT_MIME_TYPE = "application/octet-stream"

_KINDS = {
    "image": "image",
    "image_url": "image",
    "input_image": "image",
    "audio": "audio",
    "input_audio": "audio",
    "video": "video",
}

_NESTED_KEYS = ("image_url", "input_audio", "file", "source")
_URL_KEYS = ("url", "image_url", "file_data", "file_uri", "file_url")
_SOURCE_KEYS = ("base64", "data", "text", "file_id", *_URL_KEYS)

_GIVEN_AS_URL = "it is given as a URL"
_GIVEN_AS_FILE_ID = "it is given as a model provider's file id"
_UNREADABLE = "its content can't be read"
_TWO_SOURCES = "it has more than one source"

_MAX_REMEMBERED = 256
_uploaded: OrderedDict[tuple[str | None, ...], uuid.UUID] = OrderedDict()
_uploaded_lock = Lock()


class _Media(NamedTuple):
    content: bytes
    digest: str
    name: str
    mime_type: str


def reads_inline_media(guardrail: BaseGuardrail) -> bool:
    """Whether the guardrail's LLM input check reads the media of the messages.

    Args:
        guardrail: The guardrail to check.

    Returns:
        True for a UiPath validator whose ``detectionScope`` includes files. A
        bring-your-own validator reads text only.
    """
    return (
        isinstance(guardrail, BuiltInValidatorGuardrail)
        and detection_scope_includes_files(guardrail)
        and not getattr(guardrail, "byo_validator_name", None)
    )


def upload_inline_media(
    messages: Sequence[BaseMessage],
    *,
    guardrail_name: str,
    held_ids: Iterable[str],
    checked_digests: Collection[str] = (),
    get_uipath: Callable[[], UiPath],
    task: ForkTask | None = None,
) -> dict[str, Attachment]:
    """Store the inline media of the model's new input as attachments of the job.

    All the media is read before anything is uploaded. A part tagged with a file the
    run holds is that file, so it is skipped, and so is one with bytes the guardrail
    has checked. The same bytes are one file, uploaded once per job by this process.

    Args:
        messages: The messages the model is about to get.
        guardrail_name: The guardrail that checks them, named in an error.
        held_ids: The ids of the attachments the run holds.
        checked_digests: The SHA-256, in hex, of the files the guardrail has checked.
        get_uipath: Returns the client to upload with, called only for an upload.
        task: The fork's task, when the run is a fork that marked one.

    Returns:
        The uploaded files by lowercase id, in message order.

    Raises:
        AgentRuntimeError: ``TERMINATION_GUARDRAIL_ERROR`` when media can't be sent
            to the guardrail, there is more than one check takes, or an upload fails.
    """
    held = {key.lower() for key in held_ids}
    media: dict[str, _Media] = {}
    for part in new_media(messages, task):
        if _tagged_id(part) not in held:
            read = _read(part, guardrail_name)
            if read.digest not in checked_digests:
                media.setdefault(read.digest, read)
    if len(media) > MAX_ATTACHMENTS:
        raise _user_error(
            f"Guardrail '{guardrail_name}' can't check the {len(media)} inline files "
            f"in the model's input: one check reads at most {MAX_ATTACHMENTS}. Send "
            "fewer at a time, or send them as job attachments."
        )
    try:
        return _store(media.values(), get_uipath)
    except Exception as exc:
        status = _http_status(exc)
        cause = type(exc).__name__ + (f", HTTP {status}" if status else "")
        # Without the cause: its message can quote a signed storage URL.
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR,
            title="The guardrail could not check the files",
            detail=f"Guardrail '{guardrail_name}': the inline media of the model's "
            f"input could not be stored as job attachments ({cause}).",
            category=UiPathErrorCategory.SYSTEM,
            status=status,
        ) from None


def _user_error(detail: str) -> AgentRuntimeError:
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR,
        title="The guardrail could not check the files",
        detail=detail,
        category=UiPathErrorCategory.USER,
    )


def _http_status(error: Exception) -> int | None:
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code
    if isinstance(error, EnrichedException) and error.status_code > 0:
        return error.status_code
    return None


def _store(
    media: Iterable[_Media], get_uipath: Callable[[], UiPath]
) -> dict[str, Attachment]:
    folder_key, job_key = UiPathConfig.folder_key, UiPathConfig.job_key
    place = (UiPathConfig.organization_id, UiPathConfig.tenant_id, folder_key, job_key)
    uipath: UiPath | None = None
    files: dict[str, Attachment] = {}
    for item in media:
        remembered = (*place, item.digest)
        key = _uploaded.get(remembered)
        if key is None:
            uipath = uipath or get_uipath()
            key = uipath.attachments.upload(
                name=item.name, content=item.content, folder_key=folder_key
            )
            if job_key:
                uipath.jobs.link_attachment(
                    attachment_key=key,
                    job_key=uuid.UUID(job_key),
                    folder_key=folder_key,
                )
            with _uploaded_lock:
                _uploaded[remembered] = key
                if len(_uploaded) > _MAX_REMEMBERED:
                    _uploaded.popitem(last=False)
        files[str(key)] = Attachment(
            id=key, full_name=item.name, mime_type=item.mime_type
        )
    return files


def _tagged_id(part: Mapping[str, Any]) -> str | None:
    extras = part.get("extras")
    if not isinstance(extras, Mapping):
        return None
    return mention_id({"ID": extras.get(ATTACHMENT_ID_EXTRA)})


def _read(part: dict[str, Any], guardrail_name: str) -> _Media:
    kind = _KINDS.get(str(part.get("type")), "file")
    content = _content(part)
    if isinstance(content, str):
        raise _user_error(
            f"Guardrail '{guardrail_name}' can't check the {kind} in the model's "
            f"input: {content}. Send its bytes inline (base64), or send it as a job "
            "attachment."
        )
    data, declared = content
    digest = hashlib.sha256(data).hexdigest()
    name = _own_name(part)
    mime_type = _mime_type(declared, name, data)
    if not name:
        extension = mimetypes.guess_extension(mime_type) or ""
        name = f"inline-{kind}-{digest[:8]}{extension}"
    return _Media(data, digest, name, mime_type)


def _content(part: dict[str, Any]) -> tuple[bytes, Any] | str:
    """The part's bytes and declared type, or why it can't be sent."""
    if _source_count(part) > 1:
        return _TWO_SOURCES
    block = _standard_block(part)
    declared = block.get("mime_type")
    if block.get("file_id"):
        return _GIVEN_AS_FILE_ID
    data = block.get("base64")
    url = block.get("url")
    if isinstance(url, str):
        header, _, payload = url.partition(",")
        if not header.lower().startswith("data:"):
            return _GIVEN_AS_URL if "://" in url else _UNREADABLE
        if not header.lower().endswith(";base64"):
            return _UNREADABLE
        data = payload
        declared = declared or header[len("data:") : -len(";base64")]
    try:
        if block.get("type") == "text-plain":
            content = str(block.get("text") or "").encode()
        elif isinstance(data, str):
            content = base64.b64decode("".join(data.split()), validate=True)
        else:
            return _UNREADABLE
    except ValueError:
        return _UNREADABLE
    return (content, declared) if content else _UNREADABLE


def _with_nested(part: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    nested = (part.get(key) for key in _NESTED_KEYS)
    return [part, *(value for value in nested if isinstance(value, Mapping))]


def _source_count(part: Mapping[str, Any]) -> int:
    """How many sources the part has. LangChain's conversion keeps one of them."""
    return sum(
        holder.get(key) is not None and not isinstance(holder[key], Mapping)
        for holder in _with_nested(part)
        for key in _SOURCE_KEYS
    )


def _standard_block(part: dict[str, Any]) -> Mapping[str, Any]:
    """The part as LangChain's standard block, whatever provider form it has.

    The forms LangChain does not convert (MCP, Google, and OpenAI ones with a key it
    does not expect) are read here.
    """
    try:
        block: Mapping[str, Any] = HumanMessage(content=[part]).content_blocks[0]
    except Exception:
        logger.debug("LangChain could not convert a media part.", exc_info=True)
        block = {}
    if block.get("type") == "text-plain" or any(
        block.get(key) is not None for key in ("base64", "url", "file_id")
    ):
        return block
    fields = {
        key: value
        for holder in _with_nested(part)
        for key, value in holder.items()
        if value is not None and not isinstance(value, Mapping)
    }
    data = fields.get("data")
    return {
        "base64": base64.b64encode(data).decode() if isinstance(data, bytes) else data,
        "url": next((fields[key] for key in _URL_KEYS if key in fields), None),
        "file_id": fields.get("file_id"),
        "mime_type": fields.get("mimeType") or fields.get("mime_type"),
    }


def _own_name(part: Mapping[str, Any]) -> str:
    """The part's own file name, without its folders; empty when it can't be used."""
    extras, file, metadata = (
        value if isinstance(value, Mapping) else {}
        for value in (part.get("extras"), part.get("file"), part.get("metadata"))
    )
    for name in (
        extras.get(ATTACHMENT_NAME_EXTRA),
        part.get("filename"),
        extras.get("filename"),
        file.get("filename"),
        metadata.get("filename"),
    ):
        if not isinstance(name, str):
            continue
        last = PureWindowsPath(name).name.strip()
        if last and last != ".." and len(last) <= _MAX_NAME_LENGTH:
            return last
    return ""


def _mime_type(declared: Any, name: str, content: bytes) -> str:
    mime_type = base_mime_type(
        content_mime_type(
            declared if isinstance(declared, str) else "",
            name,
            content[:CONTENT_HEAD_BYTES],
        )
    )
    if len(mime_type) > _MAX_MIME_TYPE_LENGTH or not _MIME_TYPE.fullmatch(mime_type):
        return _DEFAULT_MIME_TYPE
    return mime_type
