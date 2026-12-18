"""Tool input checks of Create File read the workspace file a ``filePath`` call saves."""

import asyncio
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, ToolException
from uipath.core.guardrails import DeterministicGuardrail
from uipath.platform.guardrails import (
    DETECTION_SCOPE_PARAMETER_ID,
    BuiltInValidatorGuardrail,
)

from uipath_langchain.agent.tools.internal_tools.create_file_tool import (
    CreateFileTool,
)
from uipath_langchain.agent.tools.internal_tools.workspace_path import (
    checked_read,
    record_checked_read,
    resolve_workspace_path,
)
from uipath_langchain.agent.tools.utils import sanitize_tool_name

logger = logging.getLogger(__name__)

MAX_CHECKED_FILE_BYTES = 256 * 1024

Args = str | dict[str, Any]


def workspace_create_files(tools: Sequence[BaseTool]) -> dict[str, CreateFileTool]:
    """The agent's Create File tools that read ``filePath`` from a workspace, by
    name.
    """
    return {
        tool.name: tool
        for tool in tools
        if isinstance(tool, CreateFileTool) and tool.workspace is not None
    }


def _reads_text(guardrail: BuiltInValidatorGuardrail | DeterministicGuardrail) -> bool:
    if isinstance(guardrail, DeterministicGuardrail):
        return True
    for parameter in guardrail.validator_parameters or []:
        if parameter.id.lower() == DETECTION_SCOPE_PARAMETER_ID.lower() and (
            isinstance(parameter.value, str)
        ):
            return parameter.value.strip().lower() != "files"
    return True


def _skipped(reason: str, guardrail_name: str, tool_name: str) -> None:
    logger.warning(
        "Guardrail '%s': %s, so the check of tool '%s' reads its arguments only.",
        guardrail_name,
        reason,
        tool_name,
    )


def _read(path: Path) -> bytes | None:
    if not path.is_file():
        return None
    with path.open("rb") as file:
        return file.read(MAX_CHECKED_FILE_BYTES + 1)


async def _workspace_text(
    root: Any, file_path: str, guardrail_name: str, tool_name: str
) -> str | None:
    """The file's text, read once per tool call so Create File saves what was checked."""
    try:
        path = await asyncio.to_thread(resolve_workspace_path, root, file_path)
    except ToolException:
        _skipped("the file path is outside the workspace", guardrail_name, tool_name)
        return None
    seen, data = checked_read(file_path)
    if not seen:
        try:
            data = await asyncio.to_thread(_read, path)
        except OSError:
            _skipped("the workspace file could not be read", guardrail_name, tool_name)
            return None
        if data is None or len(data) <= MAX_CHECKED_FILE_BYTES:
            record_checked_read(file_path, data)
    if data is None:
        _skipped("the file is not in the workspace", guardrail_name, tool_name)
        return None
    if len(data) > MAX_CHECKED_FILE_BYTES:
        _skipped(
            f"the workspace file is over {MAX_CHECKED_FILE_BYTES // 1024} KB",
            guardrail_name,
            tool_name,
        )
        return None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = None
    if text is None or "\x00" in text:
        _skipped("the workspace file is not text", guardrail_name, tool_name)
        return None
    return text


async def create_file_payload(
    tools: Mapping[str, CreateFileTool],
    guardrail: BuiltInValidatorGuardrail | DeterministicGuardrail,
    guardrail_name: str,
    tool_call: Mapping[str, Any],
    args: Args,
) -> Args:
    """``args`` with the text a ``filePath`` call of Create File saves as ``content``.

    Any other call, or a file that can't be read as text, is checked as it is.
    """
    tool = tools.get(sanitize_tool_name(tool_call.get("name", "")))
    if (
        tool is None
        or tool.workspace is None
        or not isinstance(args, dict)
        or args.get("content")
        or not isinstance(args.get("filePath"), str)
        or not args["filePath"]
        or not _reads_text(guardrail)
    ):
        return args
    text = await _workspace_text(
        tool.workspace.cwd, args["filePath"], guardrail_name, tool.name
    )
    return {**args, "content": text} if text is not None else args


def _same_text(reviewed: Any, shown: Any) -> bool:
    # The escalation app drops line breaks from an edited field.
    if isinstance(reviewed, str) and isinstance(shown, str):
        return reviewed == shown or reviewed == _without_line_breaks(shown)
    return bool(reviewed == shown)


def _without_line_breaks(text: str) -> str:
    return text.replace("\r", "").replace("\n", "")


def create_file_args_after_review(
    args: Args, payload: Args, modified: Args | None
) -> Args | None:
    """Create File arguments for a reviewed payload that carried the file's text.

    The text unchanged keeps the call as the model made it; edited, or kept with
    the path cleared, it replaces the file; with only the name or path changed,
    the file is read again.
    """
    if (
        not isinstance(modified, dict)
        or not isinstance(args, dict)
        or not isinstance(payload, dict)
        or payload == args
    ):
        return modified
    if not _same_text(modified.get("content"), payload.get("content")) or (
        modified.get("content") and not modified.get("filePath")
    ):
        return {**modified, "filePath": None}
    others = {key: value for key, value in modified.items() if key != "content"}
    if others == {key: value for key, value in payload.items() if key != "content"}:
        return None
    return {**modified, "content": None}


def create_file_reviewed_payload(
    tools: Mapping[str, CreateFileTool],
    tool_call: Mapping[str, Any],
    payload: Args,
    modified: Args,
) -> Args | None:
    """The payload a reviewed Create File call that reads its file again checks as:
    the text the reviewer approved, so a renamed save still matches it.
    """
    if (
        sanitize_tool_name(tool_call.get("name", "")) not in tools
        or not isinstance(modified, dict)
        or not isinstance(payload, dict)
        or payload == tool_call.get("args")
        or modified.get("content") is not None
        or not modified.get("filePath")
    ):
        return None
    return {**modified, "content": payload.get("content")}
