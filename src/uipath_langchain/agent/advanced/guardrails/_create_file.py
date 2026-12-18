"""Tool input checks of Create File read the workspace file a ``filePath`` call saves."""

import asyncio
import codecs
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
    refuse_save,
    resolve_workspace_path,
)
from uipath_langchain.agent.tools.utils import sanitize_tool_name
from uipath_langchain.guardrails.middlewares._tool_args import same_text

logger = logging.getLogger(__name__)

MAX_CHECKED_FILE_BYTES = 256 * 1024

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
    if not path.is_file():
        return None
    with path.open("rb") as file:
        return file.read(MAX_CHECKED_FILE_BYTES + 1)


def _text(data: bytes, *, whole: bool) -> str | None:
    """The text of ``data``, or of its start when not ``whole``; None when binary.

    NUL characters are dropped: the model's file tools can write them into text.
    """
    encoding = next((name for bom, name in _BOMS if data.startswith(bom)), "utf-8")
    try:
        text = codecs.getincrementaldecoder(encoding)().decode(data, final=whole)
    except UnicodeDecodeError:
        return None
    return text.replace("\x00", "")


def _too_big(
    data: bytes, file_path: str, guardrail_name: str, tool_name: str, enforced: bool
) -> None:
    limit = f"over {MAX_CHECKED_FILE_BYTES // 1024} KB"
    if enforced and _text(data[:MAX_CHECKED_FILE_BYTES], whole=False) is not None:
        reason = (
            f"Guardrail '{guardrail_name}' can't check '{file_path}': the file is "
            f"{limit}. Save its text as smaller files."
        )
        logger.warning("%s Tool '%s' won't save it.", reason, tool_name)
        refuse_save(file_path, reason)
        return
    _skipped(f"the workspace file is {limit}", guardrail_name, tool_name)


async def _workspace_text(
    root: Any, file_path: str, guardrail_name: str, tool_name: str, enforced: bool
) -> str | None:
    """The file's text, read once per tool call so Create File saves what was checked.

    A text file too big to check isn't saved when the check is ``enforced``.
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
        if data is None or len(data) <= MAX_CHECKED_FILE_BYTES:
            record_checked_read(file_path, data)
    if data is None:
        _skipped("the file is not in the workspace", guardrail_name, tool_name)
        return None
    if len(data) > MAX_CHECKED_FILE_BYTES:
        _too_big(data, file_path, guardrail_name, tool_name, enforced)
        return None
    text = _text(data, whole=True)
    if text is None:
        _skipped("the workspace file is not text", guardrail_name, tool_name)
    return text


async def create_file_payload(
    tools: Mapping[str, CreateFileTool],
    guardrail: BuiltInValidatorGuardrail | DeterministicGuardrail,
    guardrail_name: str,
    tool_call: Mapping[str, Any],
    args: Args,
    *,
    enforced: bool,
) -> Args:
    """``args`` with the text a ``filePath`` call of Create File saves as ``content``.

    Any other call, or a file that can't be read as text, is checked as it is.
    ``enforced``: the guardrail's action blocks or reviews a failed check.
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
        tool.workspace.cwd, args["filePath"], guardrail_name, tool.name, enforced
    )
    return {**args, "content": text} if text is not None else args


def create_file_args_after_review(
    args: Args, payload: Args, modified: Args | None, *, reviewed: bool
) -> Args | None:
    """Create File arguments for an action's change to a payload that carried the
    file's text.

    The text unchanged keeps the call as the model made it. An edited text
    replaces the file. A ``reviewed`` call whose name or path a person changed
    saves the text they approved; another action that changed them saves no text
    it didn't send.
    """
    if (
        not isinstance(modified, dict)
        or not isinstance(args, dict)
        or not isinstance(payload, dict)
        or payload == args
    ):
        return modified
    shown = payload.get("content")
    if not same_text(modified.get("content"), shown):
        return {**modified, "filePath": None}
    others = {key: value for key, value in modified.items() if key != "content"}
    if others == {key: value for key, value in payload.items() if key != "content"}:
        return None
    if not reviewed:
        return others
    return {**modified, "content": shown, "filePath": None}
