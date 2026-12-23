"""How the query sub-graph finishes: a ``submit_answer`` tool call, and the answer it makes.

The sub-graph owns the answer's correctness: it has the ontology and the rows,
and the outer agent has neither. So it does not end at the first rows, nor on
free text, but by calling ``submit_answer`` with a short answer, a status and the
statement whose rows are the answer. Ending on a tool call works the same on
every model that calls tools.

The rows are not copied by the model. Every statement the sub-graph runs is
recorded as the service answered it, under a result id (``r1``, ``r2``…) the
tool's own answer shows the model (:class:`RecordingClient`, one log per
request). ``submit_answer`` names result ids, never SQL text, so the same
statement run with other parameters can never lend its rows to the answer, and
the answer's table is rendered from the rows recorded under the ids named.

The answer goes back in the two parts the tool standard has: text the model
reads (:meth:`OntologyAnswer.render`, a LangChain ``ToolMessage.content``, an MCP
``content``) and the same answer as data for code (:meth:`OntologyAnswer.structured`,
a ``ToolMessage.artifact``, an MCP ``structuredContent``), which no model sees
and so none can rewrite.
"""

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from ..datafabric_tool.ontology.ontology_service_client import (
    OntologyServiceClient,
    SqlResultLike,
)

SUBMIT_ANSWER = "submit_answer"

#: Rows of the answer the outer model reads; every row is in the structured answer.
#: A model copying a long table row by row runs out of output and cuts it, and
#: each row it reads is paid for, so it reads a preview and the count.
PREVIEW_ROWS = 50

HAND_BACK = (
    "This answer was checked against the ontology and the user's question. "
    "Pass it on with its figures and identifiers unchanged, adding no rows or "
    "figures. Present the rows shown in whatever compact form suits them."
)

Status = Literal["answered", "no_data", "cannot_answer"]


class SubmitAnswerInput(BaseModel):
    status: Status = Field(
        description=(
            "answered: the rows answer the question. no_data: the statement is "
            "right and nothing matches. cannot_answer: the ontology does not hold "
            "what is asked, or the question is not about it."
        )
    )
    answer: str = Field(
        description=(
            "One to three sentences for the user: the answer, and any reading of "
            "the question you took. Do not repeat the rows; they are shown as a "
            "table beside it."
        )
    )
    result_id: str = Field(
        default="",
        description=(
            "The result_id of the statement whose rows are the answer, as its "
            "tool's answer gave it. Empty only for cannot_answer."
        ),
    )
    more_result_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Only when one statement cannot answer (two periods or two groups "
            "side by side, what a UNION would give): the result_ids of the other "
            "statements whose rows complete the answer, in order. Their rows are "
            "shown after the first one's, as one table."
        ),
    )


async def _submit(
    status: Status,
    answer: str,
    result_id: str = "",
    more_result_ids: list[str] | None = None,
) -> str:
    """Accept the answer only when every result id it names was recorded in this request."""
    named = [result_id, *(more_result_ids or [])]
    ids = [i for i in named if i and i.strip()]
    if status != "cannot_answer" and not ids:
        raise ValueError(
            "Name the result_id of the statement whose rows answer the question."
        )
    log = _RESULTS.get() or {}
    unknown = [i for i in ids if i not in log]
    if unknown:
        ran = ", ".join(log) or "none yet"
        raise ValueError(
            f"No statement ran with result_id {', '.join(unknown)}. "
            f"The results of this request are: {ran}."
        )
    return "Submitted."


def submit_answer_tool() -> BaseTool:
    """The tool that ends the sub-graph; its call's arguments are the answer."""
    return StructuredTool(
        name=SUBMIT_ANSWER,
        description=(
            "Finish: give your checked answer. Call it once, last, after the "
            "statement whose rows answer the question has run."
        ),
        args_schema=SubmitAnswerInput,
        coroutine=_submit,
        metadata={"tool_type": "ontology"},
    )


@dataclass(frozen=True)
class RecordedRows:
    """One statement's run: its text, its parameters, and its rows as the service answered."""

    columns: tuple[str, ...]
    rows: tuple[Mapping[str, Any], ...]
    row_count: int
    statement: str = ""
    parameters: Mapping[str, Any] | None = None


#: The runs of the current request, by result id.
_RESULTS: ContextVar[dict[str, RecordedRows] | None] = ContextVar(
    "ontology_results", default=None
)

#: The result ids of the statements the current tool call ran, set per call.
_CALL_RESULTS: ContextVar[list[str] | None] = ContextVar(
    "ontology_call_results", default=None
)


def start_statement_log() -> dict[str, RecordedRows]:
    """A fresh log for one request; the statements it runs are recorded in it."""
    log: dict[str, RecordedRows] = {}
    _RESULTS.set(log)
    return log


def with_result_ids(tool: BaseTool) -> BaseTool:
    """``tool`` with the result id of each statement it ran added to its answer.

    The model reads the id beside the rows and names it in ``submit_answer``.
    A tool that runs no statement answers as before.
    """

    async def run(**arguments: Any) -> Any:
        ran: list[str] = []
        _CALL_RESULTS.set(ran)
        result = await tool.ainvoke(arguments)
        if ran and isinstance(result, dict):
            result = {"result_id": ran[-1], **result}
        return result

    return StructuredTool(
        name=tool.name,
        description=tool.description,
        args_schema=tool.args_schema,
        coroutine=run,
        metadata=tool.metadata,
    )


class RecordingClient:
    """An ``OntologyServiceClient`` that records each answered statement in the request's log."""

    def __init__(self, client: OntologyServiceClient) -> None:
        self._client = client

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    async def execute_sql_async(
        self,
        ontology_id: str,
        statement: str,
        params: dict[str, Any] | None = None,
    ) -> SqlResultLike:
        result = await self._client.execute_sql_async(ontology_id, statement, params)
        log = _RESULTS.get()
        if log is not None:
            columns = tuple(column.name for column in result.columns) or tuple(
                result.rows[0].keys() if result.rows else ()
            )
            result_id = f"r{len(log) + 1}"
            log[result_id] = RecordedRows(
                columns,
                tuple(result.rows),
                result.row_count,
                statement,
                dict(params) if params else None,
            )
            ran = _CALL_RESULTS.get()
            if ran is not None:
                ran.append(result_id)
        return result


@dataclass(frozen=True)
class OntologyAnswer:
    """The sub-graph's answer, as handed to the outer agent."""

    status: str
    answer: str
    rows: RecordedRows | None = None
    statement: str = ""
    notes: list[str] = field(default_factory=list)
    statements: tuple[str, ...] = ()

    def render(self) -> str:
        """Plain text any model reads: the answer, its table, and how to pass it on."""
        parts = [self.answer.strip()]
        if self.rows is not None and self.rows.columns:
            parts.append(_table(self.rows, PREVIEW_ROWS))
            if len(self.rows.rows) > PREVIEW_ROWS:
                parts.append(
                    f"(The first {PREVIEW_ROWS} of {len(self.rows.rows)} rows are "
                    "shown. Every row is in the tool's result data, which the user "
                    "receives; say how many rows there are and do not write the "
                    "ones not shown.)"
                )
        parts += self.notes
        if self.status != "cannot_answer":
            parts.append(f"[{HAND_BACK}]")
        return "\n\n".join(part for part in parts if part)

    def structured(self) -> dict[str, Any]:
        """The same answer as data: every row the statement returned, unchanged."""
        rows = self.rows
        return {
            "status": self.status,
            "answer": self.answer.strip(),
            "statement": self.statement,
            "statements": list(
                self.statements or ((self.statement,) if self.statement else ())
            ),
            "columns": list(rows.columns) if rows else [],
            "rows": [dict(row) for row in rows.rows] if rows else [],
            "rowCount": rows.row_count if rows else 0,
            "notes": list(self.notes),
        }


def answer_from(
    messages: Sequence[Any], log: Mapping[str, RecordedRows], fallback: str
) -> OntologyAnswer:
    """The answer the sub-graph submitted, with the recorded rows it named.

    Only a ``submit_answer`` call the tool accepted counts: one refused for a
    missing or unknown result id was sent back to the model. A model that ends
    in text instead is not answering with rows, so its text comes back as
    ``cannot_answer``; one that ran out of tool calls gets ``fallback``.
    """
    accepted = {
        m.tool_call_id
        for m in messages
        if isinstance(m, ToolMessage)
        and m.name == SUBMIT_ANSWER
        and str(m.content) == "Submitted."
    }
    for message in reversed(messages):
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            if call.get("name") == SUBMIT_ANSWER and call.get("id") in accepted:
                return _submitted(call.get("args") or {}, log)
        if not message.tool_calls and message.text:
            return OntologyAnswer(
                "cannot_answer",
                message.text,
                notes=["(The answer was not submitted with the rows behind it.)"],
            )
    return OntologyAnswer("cannot_answer", fallback)


def _submitted(
    args: Mapping[str, Any], log: Mapping[str, RecordedRows]
) -> OntologyAnswer:
    status = str(args.get("status") or "answered")
    answer = str(args.get("answer") or "")
    named = [str(args.get("result_id") or ""), *(args.get("more_result_ids") or [])]
    ids = [i for i in dict.fromkeys(str(n) for n in named) if i in log]
    runs = [log[i] for i in ids]
    rows = _stacked(runs) if runs else None
    statements = tuple(run.statement for run in runs)
    first = statements[0] if statements else ""
    return OntologyAnswer(status, answer, rows, first, [], statements)


def _stacked(parts: Sequence[RecordedRows]) -> RecordedRows:
    """Several statements' rows as one table, as a UNION ALL would give them.

    A column one statement lacks is empty in its rows, so statements that answer
    different parts side by side still read as one table.
    """
    if len(parts) == 1:
        return parts[0]
    columns = tuple(dict.fromkeys(c for part in parts for c in part.columns))
    rows = tuple(
        {column: row.get(column) for column in columns}
        for part in parts
        for row in part.rows
    )
    return RecordedRows(
        columns,
        rows,
        sum(part.row_count for part in parts),
        "\n".join(part.statement for part in parts),
    )


def _table(rows: RecordedRows, limit: int) -> str:
    header = "| " + " | ".join(rows.columns) + " |"
    rule = "|" + "---|" * len(rows.columns)
    body = [
        "| " + " | ".join(_cell(row.get(column)) for column in rows.columns) + " |"
        for row in rows.rows[:limit]
    ]
    if not body:
        return "(no rows)"
    return "\n".join([header, rule, *body])


def _cell(value: Any) -> str:
    return "" if value is None else str(value).replace("|", "\\|").replace("\n", " ")
