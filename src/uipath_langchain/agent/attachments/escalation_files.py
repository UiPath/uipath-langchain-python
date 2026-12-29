"""The files a guardrail checked, as an Escalate task lists them.

Low-code agents and the guardrail middleware show the reviewer the same shape: the
flagged field becomes ``{"Files": {name: download link}, "Input"|"Output": payload}``.
"""

import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from typing import Any
from urllib.parse import quote

from uipath._utils import UiPathUrl
from uipath.platform.common import UiPathConfig

logger = logging.getLogger(__name__)

FILES_KEY = "Files"
INPUT_KEY = "Input"
OUTPUT_KEY = "Output"
# Agents portal page that downloads an attachment by id; change here only.
ATTACHMENT_LINK_TEMPLATE = "{origin}/{organization_id}/agents_/attachments/{tenant_id}/{attachment_id}?name={file_name}"


def printable_file_name(name: str) -> str:
    """``name`` without the characters that could forge lines where it is shown."""
    return "".join(ch if ch.isprintable() else " " for ch in name).strip()


def attachment_download_url(attachment_id: str, file_name: str) -> str | None:
    """Link to the Agents page that downloads an attachment, or None without a full cloud context."""
    organization_id = UiPathConfig.organization_id
    tenant_id = UiPathConfig.tenant_id
    cloud_base_url = UiPathConfig.base_url
    if not (cloud_base_url and organization_id and tenant_id):
        return None
    # The Agents sign-in return-URL check allows no "." or "~" in the query.
    strict_name = quote(file_name, safe="").replace(".", "%2E").replace("~", "%7E")
    return ATTACHMENT_LINK_TEMPLATE.format(
        origin=UiPathUrl(cloud_base_url).base_url,
        organization_id=organization_id,
        tenant_id=quote(tenant_id, safe=""),
        attachment_id=quote(attachment_id, safe=""),
        file_name=strict_name,
    )


def file_entries(attachments: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """File name -> download link. Names are keys so the stock app shows them as fixed labels."""
    entries: dict[str, str] = {}
    for attachment in attachments:
        try:
            file_name = attachment["file_name"]
            name = printable_file_name(file_name)
            link = attachment_download_url(attachment["id"], file_name) or ""
        except (KeyError, TypeError):
            logger.warning(
                "Skipping malformed guardrail attachment %r in the escalation task",
                attachment.get("file_name")
                if isinstance(attachment, Mapping)
                else None,
            )
            continue
        key, n = name, 1
        while key in entries:
            n += 1
            key = f"{name} ({n})"
        entries[key] = link
    return entries


def with_files(
    content: str | list[str | dict[str, Any]],
    attachments: Sequence[Mapping[str, Any]] | None,
    payload_key: str,
) -> str | list[str | dict[str, Any]]:
    """``content`` under ``payload_key`` beside the files; as it is without files."""
    if not attachments:
        return content
    try:
        inner: Any = content
        if isinstance(content, str):
            try:
                inner = json.loads(content)
            except json.JSONDecodeError:
                pass
        return json.dumps({FILES_KEY: file_entries(attachments), payload_key: inner})
    except Exception:
        logger.warning(
            "Could not list the guardrail files in the escalation task", exc_info=True
        )
        return content


def files_wrapped(value: Any, payload_key: str) -> bool:
    """Whether ``value`` has the shape ``with_files`` gives, its Files row optional."""
    return (
        isinstance(value, dict)
        and payload_key in value
        and value.keys() <= {FILES_KEY, payload_key}
    )
