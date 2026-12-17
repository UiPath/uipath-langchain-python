"""Tool input checks of Create File read the workspace file a ``filePath`` call saves."""

import asyncio
import logging
from collections.abc import Mapping, Sequence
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
    resolve_workspace_path,
)
from uipath_langchain.agent.tools.utils import sanitize_tool_name

logger = logging.getLogger(__name__)

MAX_CHECKED_FILE_BYTES = 256 * 1024

Args = str | dict[str, Any]


def workspace_create_file(tools: Sequence[BaseTool]) -> CreateFileTool | None:
    """The agent's Create File tool, if it reads ``filePath`` from a workspace."""
    return next(
        (
            tool
            for tool in tools
            if isinstance(tool, CreateFileTool) and tool.workspace is not None
        ),
        None,
    )


def _reads_text(guardrail: BuiltInValidatorGuardrail | DeterministicGuardrail) -> bool:
    if isinstance(guardrail, DeterministicGuardrail):
        return True
    for parameter in guardrail.validator_parameters or []:
        if parameter.id.lower() == DETECTION_SCOPE_PARAMETER_ID.lower() and (
            isinstance(parameter.value, str)
        ):
            return parameter.value.strip().lower() != "files"
    return True


def _workspace_text(
    root: Any, file_path: str, guardrail_name: str, tool_name: str
) -> str | None:
    def skipped(reason: str) -> None:
        logger.warning(
            "Guardrail '%s': %s, so the check of tool '%s' reads its arguments only.",
            guardrail_name,
            reason,
            tool_name,
        )

    try:
        path = resolve_workspace_path(root, file_path)
    except ToolException:
        skipped("the file path is outside the workspace")
        return None
    try:
        if not path.is_file():
            skipped("the file is not in the workspace")
            return None
        with path.open("rb") as file:
            data = file.read(MAX_CHECKED_FILE_BYTES + 1)
    except OSError:
        skipped("the workspace file could not be read")
        return None
    if len(data) > MAX_CHECKED_FILE_BYTES:
        skipped(f"the workspace file is over {MAX_CHECKED_FILE_BYTES // 1024} KB")
        return None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = None
    if text is None or "\x00" in text:
        skipped("the workspace file is not text")
        return None
    return text


async def create_file_payload(
    tool: CreateFileTool | None,
    guardrail: BuiltInValidatorGuardrail | DeterministicGuardrail,
    guardrail_name: str,
    tool_call: Mapping[str, Any],
    args: Args,
) -> Args:
    """``args`` with the text a ``filePath`` call of Create File saves as ``content``.

    Any other call, or a file that can't be read as text, is checked as it is.
    """
    if (
        tool is None
        or tool.workspace is None
        or not isinstance(args, dict)
        or sanitize_tool_name(tool_call.get("name", "")) != tool.name
        or args.get("content")
        or not isinstance(args.get("filePath"), str)
        or not args["filePath"]
        or not _reads_text(guardrail)
    ):
        return args
    text = await asyncio.to_thread(
        _workspace_text,
        tool.workspace.cwd,
        args["filePath"],
        guardrail_name,
        tool.name,
    )
    return {**args, "content": text} if text else args


def _same_text(reviewed: Any, shown: Any) -> bool:
    # The escalation app drops line breaks from an edited field.
    if isinstance(reviewed, str) and isinstance(shown, str):
        return _without_line_breaks(reviewed) == _without_line_breaks(shown)
    return bool(reviewed == shown)


def _without_line_breaks(text: str) -> str:
    return text.replace("\r", "").replace("\n", "")


def create_file_args_after_review(
    args: Args, payload: Args, modified: Args | None
) -> Args | None:
    """Create File arguments for a reviewed payload that carried the file's text.

    The text unchanged keeps the call as the model made it; edited, it replaces
    the file; with only the name or path changed, the file is read again.
    """
    if (
        not isinstance(modified, dict)
        or not isinstance(args, dict)
        or not isinstance(payload, dict)
        or payload == args
    ):
        return modified
    if not _same_text(modified.get("content"), payload.get("content")):
        return {**modified, "filePath": None}
    others = {key: value for key, value in modified.items() if key != "content"}
    if others == {key: value for key, value in payload.items() if key != "content"}:
        return None
    return {**modified, "content": None}
