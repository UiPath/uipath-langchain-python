"""Tool input checks of Create File read the workspace file a ``filePath`` call saves."""

import asyncio
import codecs
import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, ToolException
from uipath.core.guardrails import DeterministicGuardrail
from uipath.platform.guardrails import (
    DETECTION_SCOPE_PARAMETER_ID,
    BuiltInValidatorGuardrail,
)
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.agent.tools.internal_tools.create_file_tool import (
    CreateFileTool,
)
from uipath_langchain.agent.tools.internal_tools.workspace_path import (
    checked_read,
    record_checked_read,
    resolve_workspace_path,
)
from uipath_langchain.agent.tools.utils import sanitize_tool_name
from uipath_langchain.guardrails.middlewares._tool_args import same_text

logger = logging.getLogger(__name__)

MAX_CHECKED_TEXT_BYTES = 5 * 1024 * 1024
"""How much of a workspace file's text, in UTF-8 bytes, a check reads."""

_BOMS = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)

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
    return path.read_bytes() if path.is_file() else None


def _text(data: bytes) -> str | None:
    """The text of ``data``; None when it is binary.

    NUL characters are dropped: the model's file tools can write them into text.
    """
    encoding = next((name for bom, name in _BOMS if data.startswith(bom)), "utf-8")
    try:
        return data.decode(encoding).replace("\x00", "")
    except UnicodeDecodeError:
        return None


async def _workspace_text(
    root: Any, file_path: str, guardrail_name: str, tool_name: str
) -> str | None:
    """The file's whole text, read once per tool call so Create File saves what
    was checked.
    """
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
        record_checked_read(file_path, data)
    if data is None:
        _skipped("the file is not in the workspace", guardrail_name, tool_name)
        return None
    text = _text(data)
    if text is None:
        _skipped("the workspace file is not text", guardrail_name, tool_name)
    return text


def _checked_part(text: str) -> str:
    """The first ``MAX_CHECKED_TEXT_BYTES`` of ``text``, cut at a character."""
    encoded = text.encode("utf-8")
    if len(encoded) <= MAX_CHECKED_TEXT_BYTES:
        return text
    return encoded[:MAX_CHECKED_TEXT_BYTES].decode("utf-8", errors="ignore")


def _may_be_cut(shown: str) -> bool:
    return len(shown.encode("utf-8")) > MAX_CHECKED_TEXT_BYTES - 4


def unchecked_rest(root: Any, file_path: str, shown: str) -> str:
    """The text of workspace file ``file_path`` past ``shown``, the part a check read.

    Raises:
        AgentRuntimeError: When the file no longer starts with ``shown``.
    """
    if not _may_be_cut(shown):
        return ""
    try:
        data = _read(resolve_workspace_path(root, file_path))
    except (OSError, ToolException):
        data = None
    text = _text(data) if data is not None else None
    if text is None or not text.startswith(shown):
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION,
            title="Reviewed file changed",
            detail=(
                f"'{file_path}' changed after its review, so the text past its first "
                f"{MAX_CHECKED_TEXT_BYTES // (1024 * 1024)} MB can't be saved with the "
                "reviewed text."
            ),
            category=UiPathErrorCategory.USER,
        )
    return text[len(shown) :]


async def create_file_payload(
    tools: Mapping[str, CreateFileTool],
    guardrail: BuiltInValidatorGuardrail | DeterministicGuardrail,
    guardrail_name: str,
    tool_call: Mapping[str, Any],
    args: Args,
) -> Args:
    """``args`` with the text a ``filePath`` call of Create File saves as ``content``.

    Any other call, or a file that can't be read as text, is checked as it is.
    Only the first ``MAX_CHECKED_TEXT_BYTES`` of the text are checked.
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
    if text is None:
        return args
    checked = _checked_part(text)
    if checked != text:
        logger.warning(
            "Guardrail '%s' checks only the first %d MB of '%s' (%d bytes) for tool '%s'.",
            guardrail_name,
            MAX_CHECKED_TEXT_BYTES // (1024 * 1024),
            args["filePath"],
            len(text.encode("utf-8")),
            tool.name,
        )
    return {**args, "content": checked}


def create_file_args_after_review(
    args: Args,
    payload: Args,
    modified: Args | None,
    *,
    reviewed: bool,
    rest: Callable[[str, str], str],
) -> Args | None:
    """Create File arguments for an action's change to a payload that carried the
    file's text.

    The text unchanged keeps the call as the model made it. An edited text
    replaces the part of the file the check read; ``rest(file_path, shown)`` gives
    the part past it, kept as it is. A ``reviewed`` call whose name or path a
    person changed saves the text they approved; another action that changed them
    saves no text it didn't send.
    """
    if (
        not isinstance(modified, dict)
        or not isinstance(args, dict)
        or not isinstance(payload, dict)
        or payload == args
    ):
        return modified
    shown = payload.get("content")
    edited = modified.get("content")
    if not same_text(edited, shown):
        if isinstance(edited, str) and isinstance(shown, str):
            edited += rest(args["filePath"], shown)
        return {**modified, "content": edited, "filePath": None}
    others = {key: value for key, value in modified.items() if key != "content"}
    if others == {key: value for key, value in payload.items() if key != "content"}:
        return None
    if not reviewed:
        return others
    whole = shown + rest(args["filePath"], shown) if isinstance(shown, str) else shown
    return {**modified, "content": whole, "filePath": None}
