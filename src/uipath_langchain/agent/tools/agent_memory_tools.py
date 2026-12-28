"""Tools that let an agent look things up in its own memory.

Memory has two layers. Notes hold what was learned across a folder's earlier
runs, and past runs are the record of those runs. An agent looks in the notes
first, because they are short, and goes to the past runs for what the notes leave
out.

Memory only helps a run along, so a failed lookup is reported to the model as a
result and never ends the run.
"""

import json
import logging
import re
from typing import Any

import httpx
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field
from uipath.eval.mocks import mockable
from uipath.platform import UiPath
from uipath.platform.errors import EnrichedException

from .structured_tool_with_output_type import StructuredToolWithOutputType

logger = logging.getLogger(__name__)

SEARCH_NOTES_TOOL_NAME = "search_memory_notes"
READ_NOTE_TOOL_NAME = "read_memory_note"
SEARCH_RUNS_TOOL_NAME = "search_past_runs"
READ_RUN_TOOL_NAME = "read_past_run"

_NOTES_PER_SEARCH = 10
_NOTES_PER_LIST = 50
_STEPS_PER_SEARCH = 8
_HISTORY_DAYS = 90
_MAX_QUERY_CHARS = 1000
_MAX_STEP_CHARS = 20_000

# An escaped backslash is matched too, so that the "u" after it is not taken for an escape.
_ESCAPES = re.compile(r"\\\\|(?:\\u[0-9a-fA-F]{4})+")

_UNAVAILABLE = "Memory is not available right now. Continue without it."


class SearchNotesInput(BaseModel):
    """Input of the note search."""

    query: str = Field(
        default="",
        description="Words to look for. A note matches if it has any of them. "
        "Leave empty to list the notes.",
    )


class ReadNoteInput(BaseModel):
    """Input of the note reader."""

    key: str = Field(description=f"The note's key, from {SEARCH_NOTES_TOOL_NAME}.")


class SearchPastRunsInput(BaseModel):
    """Input of the search over earlier runs."""

    query: str = Field(
        description="Words to look for, rare ones first: names, ids, error codes. "
        'Put "double quotes" around an exact phrase.',
    )


class ReadPastRunInput(BaseModel):
    """Input of the reader for one step of an earlier run."""

    trace_id: str = Field(
        description=f"The run's trace_id, from {SEARCH_RUNS_TOOL_NAME}."
    )
    span_id: str = Field(
        description=f"The step's span_id, from {SEARCH_RUNS_TOOL_NAME}."
    )
    offset: int = Field(
        default=0,
        description="Where to start reading. For the rest of a long step, pass the "
        "next_offset of the previous read.",
    )


def _failed_lookup(error: Exception, message: str = _UNAVAILABLE) -> dict[str, Any]:
    logger.warning("Agent memory lookup failed: %s", error)
    return {"error": message}


def _unescape(match: re.Match[str]) -> str:
    escapes = match[0]
    if escapes == r"\\":
        return escapes
    text = json.loads(f'"{escapes}"')
    try:
        text.encode()
    except UnicodeEncodeError:  # half of a character pair
        return escapes
    return json.dumps(text, ensure_ascii=False)[1:-1]


def _readable(attributes: str) -> str:
    """Undo the character escapes of a step's stored JSON, which cost tokens.

    The rest stays as it was stored: parsing it would round long numbers.
    """
    return _ESCAPES.sub(_unescape, attributes)


def _create_tool(
    name: str,
    description: str,
    args_schema: type[BaseModel],
    coroutine: Any,
) -> BaseTool:
    return StructuredToolWithOutputType(
        name=name,
        description=description,
        args_schema=args_schema,
        coroutine=mockable(
            name=name,
            description=description,
            input_schema=args_schema.model_json_schema(),
            output_schema={"type": "object"},
            example_calls=[],
        )(coroutine),
        output_type=dict[str, Any],
        metadata={"tool_type": "agent_memory", "display_name": name},
    )


def create_agent_memory_tools(
    folder_path: str | None = None, uipath_sdk: UiPath | None = None
) -> list[BaseTool]:
    """Create the tools an agent searches and reads its memory with.

    Args:
        folder_path: The folder whose memory to read. Defaults to the folder the
            agent runs in.
        uipath_sdk: The SDK client to use. Defaults to a new one per call.

    Returns:
        The note search, the note reader, the search over earlier runs and the
        reader for one of their steps.
    """

    def memory() -> Any:
        return (uipath_sdk or UiPath()).memory

    async def search_notes(query: str = "") -> dict[str, Any]:
        words = query.strip()[:_MAX_QUERY_CHARS]
        try:
            found = await memory().search_notes_async(
                words or None,
                top=_NOTES_PER_SEARCH if words else _NOTES_PER_LIST,
                folder_path=folder_path,
            )
        except (EnrichedException, httpx.HTTPError) as e:
            return _failed_lookup(e)
        return {"notes": [hit.model_dump(exclude_none=True) for hit in found.hits]}

    async def read_note(key: str) -> dict[str, Any]:
        try:
            note = await memory().retrieve_note_async(key, folder_path=folder_path)
        except EnrichedException as e:
            if e.status_code == 404:
                return _failed_lookup(e, "There is no note with this key.")
            return _failed_lookup(e)
        except httpx.HTTPError as e:
            return _failed_lookup(e)
        return note.model_dump(exclude_none=True, exclude={"sources"})

    async def search_past_runs(query: str) -> dict[str, Any]:
        words = query.strip()[:_MAX_QUERY_CHARS]
        if not words:
            return {"error": "Give at least one word to look for."}
        try:
            found = await memory().search_history_async(
                words,
                top=_STEPS_PER_SEARCH,
                days=_HISTORY_DAYS,
                folder_path=folder_path,
            )
        except (EnrichedException, httpx.HTTPError) as e:
            return _failed_lookup(e)
        return {"steps": [hit.model_dump(exclude_none=True) for hit in found.hits]}

    async def read_past_run(
        trace_id: str, span_id: str, offset: int = 0
    ) -> dict[str, Any]:
        try:
            steps = await memory().retrieve_history_async(
                trace_id, [span_id], folder_path=folder_path
            )
        except (EnrichedException, httpx.HTTPError) as e:
            return _failed_lookup(e)
        if not steps:
            return {"error": "There is no step with these ids."}
        step = steps[0]
        if not step.attributes:
            # The service blanks a step that the caller may not see.
            return {"error": "This step is empty or you may not read it."}
        text = _readable(step.attributes)
        start = max(offset, 0)
        end = start + _MAX_STEP_CHARS
        result: dict[str, Any] = {
            "name": step.name,
            "start_time": step.start_time,
            "content": text[start:end],
        }
        if end < len(text):
            result["next_offset"] = end
        return result

    return [
        _create_tool(
            SEARCH_NOTES_TOOL_NAME,
            "Search your memory notes: what was learned from earlier runs. Look here "
            "before you answer anything that earlier runs could have covered. Returns "
            "each note's key, title, description and a matching line, best match "
            f"first. Open the ones that look relevant with {READ_NOTE_TOOL_NAME}.",
            SearchNotesInput,
            search_notes,
        ),
        _create_tool(
            READ_NOTE_TOOL_NAME,
            "Read one memory note in full. Notes can be out of date, so check their "
            "dates.",
            ReadNoteInput,
            read_note,
        ),
        _create_tool(
            SEARCH_RUNS_TOOL_NAME,
            "Search the record of earlier runs. Use it when the notes do not settle "
            "the question or you need the exact detail. Returns the best matching "
            f"steps from the last {_HISTORY_DAYS} days, each with the text around the "
            f"match. Read a whole step with {READ_RUN_TOOL_NAME}.",
            SearchPastRunsInput,
            search_past_runs,
        ),
        _create_tool(
            READ_RUN_TOOL_NAME,
            "Read one recorded step of an earlier run: its input, its output and when "
            "it happened. It shows what was said or done then, which may have been "
            "wrong or may have changed since.",
            ReadPastRunInput,
            read_past_run,
        ),
    ]
