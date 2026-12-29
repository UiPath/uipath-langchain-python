"""Tool input guardrails on an advanced agent's Create File with ``filePath``."""

import asyncio
import codecs
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import pytest
from deepagents.backends import FilesystemBackend
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import TypeAdapter
from uipath.agent.models.agent import AgentGuardrail
from uipath.core.guardrails import (
    GuardrailValidationResult,
    GuardrailValidationResultType,
)

from uipath_langchain.agent.advanced import (
    build_advanced_agent_guardrails,
    create_advanced_agent,
)
from uipath_langchain.agent.advanced.guardrails._create_file import (
    MAX_CHECKED_TEXT_BYTES,
    create_file_args_after_review,
)
from uipath_langchain.agent.exceptions import AgentRuntimeError
from uipath_langchain.agent.tools.internal_tools.create_file_tool import (
    CreateFileTool,
    create_file_tool,
)
from uipath_langchain.guardrails.middlewares._base import (
    BuiltInGuardrailMiddlewareMixin,
)

from ..tools.internal_tools.test_create_file_tool import (
    FakeBackend,
    create_file_resource,
)

_FLAG = "FLAG"
_TABLE = "| Region | Total |\n|---|---|\n| East | 1,500 |\n"
_TOOL = "Create_File"


class _Model(GenericFakeChatModel):
    """Scripted model that records the messages of every call it gets."""

    model_name: str = "test-model"
    calls: list[list[BaseMessage]] = []

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        return {"ls_provider": "openai", "ls_model_name": self.model_name}

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_Model":
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        self.calls.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


@pytest.fixture
def before_evaluate() -> list[Callable[[], object]]:
    """Steps the fake guardrail service runs, one per evaluation, before it answers."""
    return []


@pytest.fixture(autouse=True)
def evaluated(
    monkeypatch: pytest.MonkeyPatch, before_evaluate: list[Callable[[], object]]
) -> list[Any]:
    """Fake guardrail service; records every payload it evaluates."""
    seen: list[Any] = []

    def evaluate(
        self: BuiltInGuardrailMiddlewareMixin,
        input_data: Any,
        attachments: Any = None,
        *,
        enforcement: Any = None,
    ) -> GuardrailValidationResult:
        if before_evaluate:
            before_evaluate.pop(0)()
        seen.append(input_data)
        failed = _FLAG in str(input_data)
        return GuardrailValidationResult(
            result=GuardrailValidationResultType.VALIDATION_FAILED
            if failed
            else GuardrailValidationResultType.PASSED,
            reason="flagged" if failed else "",
        )

    monkeypatch.setattr(
        BuiltInGuardrailMiddlewareMixin, "_evaluate_guardrail", evaluate
    )
    return seen


@pytest.fixture
def created(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every attachment Create File creates, with the text it saved."""
    calls: list[dict[str, Any]] = []

    class FakeJobs:
        async def create_attachment_async(self, **kwargs: Any) -> str:
            if not (kwargs.get("content") or kwargs.get("source_path")):
                raise ValueError("Content or source_path is required")
            source = kwargs.get("source_path")
            saved = (
                Path(source).read_bytes().decode() if source else kwargs.get("content")
            )
            if isinstance(saved, bytes):
                saved = saved.decode()
            calls.append({**kwargs, "saved": saved})
            return str(uuid4())

    class FakeUiPath:
        jobs = FakeJobs()

    monkeypatch.setattr(
        "uipath_langchain.agent.tools.internal_tools.create_file_tool.UiPath",
        lambda *args, **kwargs: FakeUiPath(),
    )
    return calls


def _guardrail(
    action: dict[str, Any],
    *,
    custom_rule: str | None = None,
    operator: str = "contains",
    detection_scope: str | None = None,
    name: str = "check",
    match_names: tuple[str, ...] = (_TOOL,),
) -> AgentGuardrail:
    body: dict[str, Any] = {
        "id": f"id-{name}",
        "name": name,
        "description": name,
        "enabledForEvals": True,
        "selector": {"scopes": ["Tool"], "matchNames": list(match_names)},
        "action": action,
    }
    if custom_rule is not None:
        body["$guardrailType"] = "custom"
        body["rules"] = [
            {
                "$ruleType": "word",
                "fieldSelector": {
                    "$selectorType": "specific",
                    "fields": [{"path": "content", "source": "input"}],
                },
                "operator": operator,
                "value": custom_rule,
            }
        ]
    else:
        body["$guardrailType"] = "builtInValidator"
        body["validatorType"] = "pii_detection"
        body["validatorParameters"] = [
            {"$parameterType": "enum-list", "id": "entities", "value": ["Email"]},
            *(
                [
                    {
                        "$parameterType": "enum",
                        "id": "detectionScope",
                        "value": detection_scope,
                    }
                ]
                if detection_scope
                else []
            ),
        ]
    adapter: TypeAdapter[Any] = TypeAdapter(cast(Any, AgentGuardrail))
    return adapter.validate_python(body)


_BLOCK = {"$actionType": "block", "reason": "blocked"}
_ESCALATE = {
    "$actionType": "escalate",
    "app": {"name": "Guardrail.Escalation.App", "folderName": "Shared", "version": 1},
    "recipient": {"type": "UserEmail", "value": "reviewer@example.com"},
}
_APPROVE = {"action": "Approve", "data": {}}


def _reviewed(args: dict[str, Any]) -> dict[str, Any]:
    return {"action": "Approve", "data": {"ReviewedInputs": json.dumps(args)}}


def _save(call_id: str = "c1", tool: str = _TOOL, **args: Any) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": tool,
                "args": {"fileName": "totals.md", "content": None, **args},
                "id": call_id,
            }
        ],
    )


class _Run:
    """An advanced agent with a workspace-bound Create File, one thread."""

    def __init__(
        self,
        root: Path,
        guardrails: list[AgentGuardrail],
        script: list[AIMessage],
        backend: Any = None,
        tool_names: tuple[str, ...] = (_TOOL,),
    ) -> None:
        tools: list[CreateFileTool] = [
            create_file_tool(
                create_file_resource(name=name), backend or FakeBackend(root)
            )
            for name in tool_names
        ]
        converted = build_advanced_agent_guardrails(guardrails, tools)
        self.model = _Model(messages=iter([*script, *[AIMessage(content="done")] * 5]))
        self.model.calls = []
        self.graph = create_advanced_agent(
            model=self.model,
            tools=tools,
            middleware=converted.main,
            subagent_middleware=converted.subagents,
            backend=backend,
        )
        self.graph.checkpointer = InMemorySaver()
        self.config: Any = {"configurable": {"thread_id": str(uuid4())}}

    def start(self) -> dict[str, Any]:
        return asyncio.run(
            self.graph.ainvoke(
                {"messages": [{"role": "user", "content": "save it"}]},
                config=self.config,
            )
        )

    def resume(self, value: Any) -> dict[str, Any]:
        return asyncio.run(
            self.graph.ainvoke(Command(resume=value), config=self.config)
        )


def _inputs(evaluated: list[Any]) -> list[Any]:
    return [p for p in evaluated if isinstance(p, dict) and "fileName" in p]


def _shown(result: dict[str, Any]) -> dict[str, Any]:
    return json.loads(result["__interrupt__"][0].value.data["Inputs"])


def _ran_with(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        call["args"]
        for message in result["messages"]
        if isinstance(message, AIMessage)
        for call in message.tool_calls
        if call["name"] == _TOOL
    ]


def test_a_text_check_reads_the_workspace_file(
    tmp_path: Path, evaluated: list[Any], created: list[dict[str, Any]]
) -> None:
    (tmp_path / "totals.md").write_text(f"{_TABLE}mail {_FLAG}\n", newline="")
    run = _Run(tmp_path, [_guardrail(_BLOCK)], [_save(filePath="/totals.md")])

    with pytest.raises(AgentRuntimeError):
        run.start()

    assert evaluated[0]["content"] == f"{_TABLE}mail {_FLAG}\n"
    assert evaluated[0]["filePath"] == "/totals.md"
    assert created == []


def test_both_scope_reads_the_file_text_and_files_only_does_not(
    tmp_path: Path, evaluated: list[Any], created: list[dict[str, Any]]
) -> None:
    (tmp_path / "totals.md").write_text(_TABLE, newline="")
    guardrails = [
        _guardrail(_BLOCK, detection_scope="Both", name="both"),
        _guardrail(_BLOCK, detection_scope="Files", name="files"),
    ]
    run = _Run(tmp_path, guardrails, [_save(filePath="/totals.md")])

    run.start()

    assert sorted(str(payload["content"]) for payload in _inputs(evaluated)) == sorted(
        [_TABLE, "None"]
    )
    assert len(created) == 1


def test_a_custom_rule_on_content_matches_the_file_text(
    tmp_path: Path, created: list[dict[str, Any]]
) -> None:
    (tmp_path / "totals.md").write_text(_TABLE, newline="")
    run = _Run(
        tmp_path,
        [_guardrail(_BLOCK, custom_rule="1,500")],
        [_save(filePath="/totals.md")],
    )

    with pytest.raises(AgentRuntimeError):
        run.start()
    assert created == []


@pytest.mark.parametrize(
    "file_path", ["/missing.md", "../outside.md", "/link.md", "/binary.bin"]
)
def test_a_file_that_cannot_be_read_as_text_is_checked_as_its_arguments(
    tmp_path: Path,
    evaluated: list[Any],
    created: list[dict[str, Any]],
    caplog: pytest.LogCaptureFixture,
    file_path: str,
) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    (tmp_path / "outside.md").write_text(_FLAG, newline="")
    (root / "link.md").symlink_to(tmp_path / "outside.md")
    (root / "binary.bin").write_bytes(b"\x89PNG\x00\xff" + _FLAG.encode())
    run = _Run(root, [_guardrail(_BLOCK)], [_save(filePath=file_path)])

    with caplog.at_level(logging.WARNING):
        run.start()

    assert _inputs(evaluated) == [
        {"fileName": "totals.md", "content": None, "filePath": file_path}
    ]
    assert "reads its arguments only" in caplog.text


_FLAGGED = f"{_TABLE}mail {_FLAG}\n"


@pytest.mark.parametrize(
    "written",
    [
        _FLAGGED.replace("mail", "\x00mail").encode(),
        _FLAGGED.encode("utf-16"),
        _FLAGGED.encode("utf-32"),
        codecs.BOM_UTF8 + _FLAGGED.encode(),
    ],
    ids=["nul", "utf-16", "utf-32", "utf-8-bom"],
)
def test_text_with_nul_or_a_byte_order_mark_is_checked(
    tmp_path: Path,
    evaluated: list[Any],
    created: list[dict[str, Any]],
    written: bytes,
) -> None:
    (tmp_path / "totals.md").write_bytes(written)
    run = _Run(tmp_path, [_guardrail(_BLOCK)], [_save(filePath="/totals.md")])

    with pytest.raises(AgentRuntimeError):
        run.start()

    assert _inputs(evaluated)[0]["content"] == _FLAGGED
    assert created == []


def test_a_nul_written_with_write_file_does_not_skip_the_check(
    tmp_path: Path, created: list[dict[str, Any]]
) -> None:
    backend = FilesystemBackend(root_dir=str(tmp_path), virtual_mode=True)
    write = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "write_file",
                "args": {"file_path": "/out.md", "content": f"\x00 contact {_FLAG}"},
                "id": "w1",
            }
        ],
    )
    run = _Run(
        tmp_path, [_guardrail(_BLOCK)], [write, _save(filePath="/out.md")], backend
    )

    with pytest.raises(AgentRuntimeError):
        run.start()
    assert created == []


def test_a_large_text_file_is_checked_whole(
    tmp_path: Path, evaluated: list[Any], created: list[dict[str, Any]]
) -> None:
    text = "x" * 1024 * 1024 + f" mail {_FLAG}"
    (tmp_path / "big.md").write_text(text, newline="")
    run = _Run(tmp_path, [_guardrail(_BLOCK)], [_save(filePath="/big.md")])

    with pytest.raises(AgentRuntimeError):
        run.start()

    assert _inputs(evaluated)[0]["content"] == text
    assert created == []


_PAST_LIMIT = {
    "ascii": "x" * MAX_CHECKED_TEXT_BYTES,
    "cut-mid-character": "x" + "\u00e9" * (MAX_CHECKED_TEXT_BYTES // 2),
}


@pytest.mark.parametrize("filler", list(_PAST_LIMIT.values()), ids=list(_PAST_LIMIT))
def test_only_the_first_5_mb_of_a_file_are_checked_and_all_of_it_is_saved(
    tmp_path: Path,
    evaluated: list[Any],
    created: list[dict[str, Any]],
    caplog: pytest.LogCaptureFixture,
    filler: str,
) -> None:
    text = filler + f" mail {_FLAG}"
    (tmp_path / "big.md").write_text(text, encoding="utf-8", newline="")
    run = _Run(tmp_path, [_guardrail(_BLOCK)], [_save(filePath="/big.md")])

    with caplog.at_level(logging.WARNING):
        run.start()

    checked = _inputs(evaluated)[0]["content"]
    assert len(checked.encode("utf-8")) <= MAX_CHECKED_TEXT_BYTES
    assert text.startswith(checked)
    assert _FLAG not in checked
    assert "checks only the first 5 MB" in caplog.text
    assert [call["saved"] for call in created] == [text]


def test_a_flag_in_the_first_5_mb_blocks_a_bigger_file(
    tmp_path: Path, created: list[dict[str, Any]]
) -> None:
    (tmp_path / "big.md").write_text(
        f"mail {_FLAG}\n" + "x" * MAX_CHECKED_TEXT_BYTES, newline=""
    )
    run = _Run(tmp_path, [_guardrail(_BLOCK)], [_save(filePath="/big.md")])

    with pytest.raises(AgentRuntimeError):
        run.start()
    assert created == []


_REST = "y" * MAX_CHECKED_TEXT_BYTES


def _escalated_big_run(root: Path) -> _Run:
    (root / "totals.md").write_text(_TABLE + _REST, newline="")
    return _Run(
        root,
        [_guardrail(_ESCALATE, custom_rule="1,500")],
        [_save(filePath="/totals.md")],
    )


def _shown_part(result: dict[str, Any]) -> str:
    shown = _shown(result)["content"]
    assert len(shown.encode("utf-8")) == MAX_CHECKED_TEXT_BYTES
    return cast(str, shown)


def test_an_unedited_approval_of_a_big_file_saves_all_of_it(
    tmp_path: Path, created: list[dict[str, Any]]
) -> None:
    run = _escalated_big_run(tmp_path)
    first = run.start()
    _shown_part(first)

    final = run.resume(_APPROVE)

    assert _ran_with(final) == [_ORIGINAL]
    assert [call["saved"] for call in created] == [_TABLE + _REST]


def test_an_edit_replaces_the_checked_part_and_keeps_the_rest(
    tmp_path: Path, created: list[dict[str, Any]]
) -> None:
    run = _escalated_big_run(tmp_path)
    shown = _shown_part(run.start())
    edited = shown.replace("1,500", "2")

    final = run.resume(_reviewed({**_ORIGINAL, "content": edited}))

    saved = edited + (_TABLE + _REST)[len(shown) :]
    assert _ran_with(final) == [{**_ORIGINAL, "content": saved, "filePath": None}]
    assert [call["saved"] for call in created] == [saved]


def test_an_approved_rename_of_a_big_file_saves_all_of_it(
    tmp_path: Path, created: list[dict[str, Any]]
) -> None:
    run = _escalated_big_run(tmp_path)
    shown = _shown_part(run.start())

    run.resume(_reviewed({**_ORIGINAL, "content": shown, "fileName": "renamed.md"}))

    assert [(call["name"], call["saved"]) for call in created] == [
        ("renamed.md", _TABLE + _REST)
    ]


def test_an_edit_of_a_big_file_changed_since_its_review_ends_the_run(
    tmp_path: Path, created: list[dict[str, Any]]
) -> None:
    run = _escalated_big_run(tmp_path)
    shown = _shown_part(run.start())
    (tmp_path / "totals.md").write_text("rewritten\n" + _REST, newline="")

    with pytest.raises(AgentRuntimeError, match="changed after its review"):
        run.resume(_reviewed({**_ORIGINAL, "content": shown.replace("1,500", "2")}))
    assert created == []


def test_a_filter_that_removes_the_path_saves_no_file(
    tmp_path: Path, created: list[dict[str, Any]]
) -> None:
    (tmp_path / "totals.md").write_text(_FLAGGED, newline="")
    remove_path = {
        "$actionType": "filter",
        "fields": [{"path": "filePath", "source": "input"}],
    }
    run = _Run(tmp_path, [_guardrail(remove_path)], [_save(filePath="/totals.md")])

    result = run.start()

    assert created == []
    assert _FLAG not in str(_tool_result(result).content)


def test_a_content_call_is_checked_as_it_is(
    tmp_path: Path, evaluated: list[Any], created: list[dict[str, Any]]
) -> None:
    (tmp_path / "totals.md").write_text(f"{_FLAG}\n", newline="")
    run = _Run(tmp_path, [_guardrail(_BLOCK)], [_save(content=_TABLE)])

    run.start()

    assert _inputs(evaluated) == [{"fileName": "totals.md", "content": _TABLE}]
    assert created[0]["saved"] == _TABLE


def _escalated_run(root: Path, call_id: str = "c1") -> _Run:
    (root / "totals.md").write_text(_TABLE, newline="")
    return _Run(
        root,
        [_guardrail(_ESCALATE, custom_rule="1,500")],
        [_save(call_id, filePath="/totals.md")],
    )


_ORIGINAL = {"fileName": "totals.md", "content": None, "filePath": "/totals.md"}


def test_the_review_task_shows_the_file_text(tmp_path: Path) -> None:
    run = _escalated_run(tmp_path)

    first = run.start()

    assert _shown(first) == {**_ORIGINAL, "content": _TABLE}


@pytest.mark.parametrize(
    "answer",
    [
        _APPROVE,
        _reviewed({**_ORIGINAL, "content": _TABLE}),
        _reviewed({**_ORIGINAL, "content": _TABLE.replace("\n", "")}),
    ],
    ids=["no-edit", "same-content", "line-breaks-dropped"],
)
def test_an_unedited_approval_saves_the_workspace_file_as_asked(
    tmp_path: Path, created: list[dict[str, Any]], answer: dict[str, Any]
) -> None:
    run = _escalated_run(tmp_path)
    run.start()

    final = run.resume(answer)

    assert final["messages"][-1].content == "done"
    assert _ran_with(final) == [_ORIGINAL]
    assert [call["saved"] for call in created] == [_TABLE]


def test_an_edited_content_is_saved_instead_of_the_file(
    tmp_path: Path, created: list[dict[str, Any]]
) -> None:
    run = _escalated_run(tmp_path)
    run.start()
    edited = _TABLE.replace("1,500", "111111111")

    final = run.resume(_reviewed({**_ORIGINAL, "content": edited}))

    assert final["messages"][-1].content == "done"
    assert _ran_with(final) == [{**_ORIGINAL, "content": edited, "filePath": None}]
    assert [call["saved"] for call in created] == [edited]


def test_an_edited_path_saves_the_approved_text(
    tmp_path: Path, created: list[dict[str, Any]]
) -> None:
    run = _escalated_run(tmp_path)
    (tmp_path / "other.md").write_text("other", newline="")
    run.start()

    final = run.resume(
        _reviewed({**_ORIGINAL, "content": _TABLE, "filePath": "/other.md"})
    )

    assert _ran_with(final) == [{**_ORIGINAL, "content": _TABLE, "filePath": None}]
    assert [call["saved"] for call in created] == [_TABLE]


def test_the_resume_acts_on_the_saved_payload_without_reading_the_file(
    tmp_path: Path, created: list[dict[str, Any]]
) -> None:
    run = _escalated_run(tmp_path)
    run.start()
    (tmp_path / "totals.md").unlink()
    edited = _TABLE.replace("1,500", "2")

    final = run.resume(_reviewed({**_ORIGINAL, "content": edited}))

    assert [call["saved"] for call in created] == [edited]
    assert final["messages"][-1].content == "done"


_NOTE = "Note: a person reviewed this call before it ran and changed its arguments"


def _read_result(model: _Model, call_id: str) -> str:
    return next(
        str(m.content)
        for m in model.calls[-1]
        if isinstance(m, ToolMessage) and m.tool_call_id == call_id
    )


def test_the_model_reads_that_a_reviewer_edited_the_saved_content(
    tmp_path: Path, created: list[dict[str, Any]]
) -> None:
    run = _escalated_run(tmp_path)
    run.start()

    final = run.resume(
        _reviewed({**_ORIGINAL, "content": _TABLE.replace("1,500", "1")})
    )

    read = _read_result(run.model, "c1")
    assert f"{_NOTE} (content, filePath)." in read
    stored = next(m for m in final["messages"] if isinstance(m, ToolMessage))
    assert json.loads(str(stored.content))["file"]["FullName"] == "totals.md"


def test_an_unedited_file_approval_adds_no_note(
    tmp_path: Path, created: list[dict[str, Any]]
) -> None:
    run = _escalated_run(tmp_path)
    run.start()

    run.resume(_reviewed({**_ORIGINAL, "content": _TABLE.replace("\n", "")}))

    assert _NOTE not in _read_result(run.model, "c1")


def test_a_subagent_reads_the_note_on_its_own_call(
    tmp_path: Path, created: list[dict[str, Any]]
) -> None:
    (tmp_path / "totals.md").write_text(_TABLE, newline="")
    task = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "task",
                "args": {"description": "save", "subagent_type": "general-purpose"},
                "id": "t1",
            }
        ],
    )
    run = _Run(
        tmp_path,
        [_guardrail(_ESCALATE, custom_rule="1,500")],
        [task, _save("s1", filePath="/totals.md")],
    )
    run.start()

    final = run.resume(
        _reviewed({**_ORIGINAL, "content": _TABLE.replace("1,500", "1")})
    )

    assert final["messages"][-1].content == "done"
    subagent_call = next(
        messages
        for messages in run.model.calls
        if any(isinstance(m, ToolMessage) and m.tool_call_id == "s1" for m in messages)
    )
    assert any(
        _NOTE in str(m.content)
        for m in subagent_call
        if isinstance(m, ToolMessage) and m.tool_call_id == "s1"
    )
    parent = run.graph.get_state(run.config).values
    assert not (parent.get("uipath_guardrail_output_actions") or {}).get(
        "edited_tool_calls"
    )


def _tool_result(result: dict[str, Any], call_id: str = "c1") -> ToolMessage:
    return next(
        m
        for m in result["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == call_id
    )


@pytest.mark.parametrize("cleared", [None, ""])
def test_a_kept_text_with_the_path_cleared_is_saved_as_content(
    tmp_path: Path, created: list[dict[str, Any]], cleared: str | None
) -> None:
    run = _escalated_run(tmp_path)
    run.start()

    final = run.resume(_reviewed({**_ORIGINAL, "content": _TABLE, "filePath": cleared}))

    assert _ran_with(final) == [{**_ORIGINAL, "content": _TABLE, "filePath": None}]
    assert [call["saved"] for call in created] == [_TABLE]


def _no_rest(file_path: str, shown: str) -> str:
    return ""


def test_the_review_mapping_keeps_a_text_whose_path_was_cleared() -> None:
    shown = {**_ORIGINAL, "content": _TABLE}

    assert create_file_args_after_review(
        _ORIGINAL, shown, {**shown, "filePath": None}, reviewed=True, rest=_no_rest
    ) == {**shown, "filePath": None}


def test_an_action_that_removes_the_path_keeps_no_text_it_added() -> None:
    shown = {**_ORIGINAL, "content": _TABLE}
    without_path = {"fileName": "totals.md", "content": _TABLE}

    assert create_file_args_after_review(
        _ORIGINAL, shown, without_path, reviewed=False, rest=_no_rest
    ) == {"fileName": "totals.md"}


def test_create_file_saves_the_text_its_check_read(
    tmp_path: Path,
    created: list[dict[str, Any]],
    before_evaluate: list[Callable[[], object]],
) -> None:
    (tmp_path / "totals.md").write_text(_TABLE, newline="")
    before_evaluate.append(
        lambda: (tmp_path / "totals.md").write_text(_FLAG, newline="")
    )
    run = _Run(tmp_path, [_guardrail(_BLOCK)], [_save(filePath="/totals.md")])

    run.start()

    assert [call["saved"] for call in created] == [_TABLE]


def test_a_file_missing_at_the_check_is_not_saved_once_written(
    tmp_path: Path,
    created: list[dict[str, Any]],
    before_evaluate: list[Callable[[], object]],
) -> None:
    before_evaluate.append(
        lambda: (tmp_path / "totals.md").write_text(_FLAG, newline="")
    )
    run = _Run(tmp_path, [_guardrail(_BLOCK)], [_save(filePath="/totals.md")])

    result = run.start()

    assert created == []
    assert "does not exist in your workspace" in str(_tool_result(result).content)


def test_a_file_written_after_the_review_check_is_checked_again(
    tmp_path: Path,
    evaluated: list[Any],
    created: list[dict[str, Any]],
    before_evaluate: list[Callable[[], object]],
) -> None:
    before_evaluate.append(
        lambda: (tmp_path / "totals.md").write_text(_FLAG, newline="")
    )
    run = _Run(tmp_path, [_guardrail(_ESCALATE)], [_save(filePath="/totals.md")])

    with pytest.raises(AgentRuntimeError, match="or the file they name"):
        run.start()

    assert _inputs(evaluated)[-1]["content"] == _FLAG
    assert created == []


def test_a_file_created_empty_after_the_review_check_is_checked_again(
    tmp_path: Path,
    evaluated: list[Any],
    created: list[dict[str, Any]],
    before_evaluate: list[Callable[[], object]],
) -> None:
    before_evaluate.append(lambda: (tmp_path / "totals.md").touch())
    run = _Run(tmp_path, [_guardrail(_ESCALATE)], [_save(filePath="/totals.md")])

    run.start()

    assert [payload["content"] for payload in _inputs(evaluated)] == [None, ""]
    assert [call["saved"] for call in created] == [""]


@pytest.mark.parametrize(
    ("written", "ends"),
    [("| East | 1,500 |\n| West | 2 |\n", True), ("| East | 2 |\n", False)],
    ids=["still-flagged", "now-clean"],
)
def test_a_file_changed_after_its_approval_is_checked_again(
    tmp_path: Path, created: list[dict[str, Any]], written: str, ends: bool
) -> None:
    run = _escalated_run(tmp_path)
    run.start()
    (tmp_path / "totals.md").write_text(written, newline="")

    if ends:
        with pytest.raises(AgentRuntimeError, match="or the file they name"):
            run.resume(_APPROVE)
        assert created == []
    else:
        run.resume(_APPROVE)
        assert [call["saved"] for call in created] == [written]


@pytest.mark.parametrize("action", [_ESCALATE, _BLOCK], ids=["escalate", "block"])
def test_a_file_written_beside_create_file_is_never_saved_unchecked(
    tmp_path: Path,
    created: list[dict[str, Any]],
    action: dict[str, Any],
) -> None:
    backend = FilesystemBackend(root_dir=str(tmp_path), virtual_mode=True)
    answer = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "write_file",
                "args": {"file_path": "/totals.md", "content": _TABLE},
                "id": "w1",
            },
            *_save(filePath="/totals.md").tool_calls,
        ],
    )
    run = _Run(tmp_path, [_guardrail(action, custom_rule="1,500")], [answer], backend)

    try:
        result = run.start()
    except AgentRuntimeError:
        result = None

    assert (tmp_path / "totals.md").read_text() == _TABLE
    # write_file creates the file before it fills it, so Create File can also find it
    # empty. It then saves that empty text, which is what its check read: the tests
    # of an empty file and of one created after the review check cover that check.
    assert [call["saved"] for call in created] in ([], [""])
    if result is not None:
        assert "__interrupt__" not in result
        if not created:
            assert "does not exist in your workspace" in str(
                _tool_result(result).content
            )


def test_a_retargeted_link_saves_the_text_its_check_read(
    tmp_path: Path,
    created: list[dict[str, Any]],
    before_evaluate: list[Callable[[], object]],
) -> None:
    (tmp_path / "a.md").write_text(_TABLE, newline="")
    link = tmp_path / "link.md"
    link.symlink_to(tmp_path / "a.md")

    def retarget() -> None:
        link.unlink()
        link.write_text(_FLAG, newline="")

    before_evaluate.append(retarget)
    run = _Run(tmp_path, [_guardrail(_BLOCK)], [_save(filePath="/link.md")])

    run.start()

    assert [call["saved"] for call in created] == [_TABLE]


def test_a_second_create_file_tool_reads_its_own_file(
    tmp_path: Path, evaluated: list[Any], created: list[dict[str, Any]]
) -> None:
    second = "Create_File_1"
    (tmp_path / "totals.md").write_text(f"{_TABLE}mail {_FLAG}\n", newline="")
    run = _Run(
        tmp_path,
        [_guardrail(_BLOCK, match_names=(_TOOL, second))],
        [_save(tool=second, filePath="/totals.md")],
        tool_names=(_TOOL, second),
    )

    with pytest.raises(AgentRuntimeError):
        run.start()

    assert _inputs(evaluated)[0]["content"] == f"{_TABLE}mail {_FLAG}\n"
    assert created == []


def test_an_approved_rename_saves_the_reviewed_text(
    tmp_path: Path, created: list[dict[str, Any]]
) -> None:
    run = _escalated_run(tmp_path)
    run.start()
    (tmp_path / "totals.md").write_text("| East | 2 |\n", newline="")

    final = run.resume(
        _reviewed({**_ORIGINAL, "content": _TABLE, "fileName": "renamed.md"})
    )

    assert final["messages"][-1].content == "done"
    assert [(call["name"], call["saved"]) for call in created] == [
        ("renamed.md", _TABLE)
    ]


def test_an_empty_workspace_file_is_saved_empty(
    tmp_path: Path, created: list[dict[str, Any]]
) -> None:
    (tmp_path / "empty.md").write_bytes(b"")
    run = _Run(tmp_path, [_guardrail(_BLOCK)], [_save(filePath="/empty.md")])

    run.start()

    assert [call["saved"] for call in created] == [""]


def _empty_file_run(root: Path, action: dict[str, Any]) -> _Run:
    (root / "empty.md").write_bytes(b"")
    return _Run(
        root,
        [_guardrail(action, custom_rule="", operator="isEmpty")],
        [_save(filePath="/empty.md")],
    )


def test_an_empty_workspace_file_is_checked_as_empty_content(
    tmp_path: Path, created: list[dict[str, Any]]
) -> None:
    run = _empty_file_run(tmp_path, _BLOCK)

    with pytest.raises(AgentRuntimeError):
        run.start()
    assert created == []


def test_an_escalated_empty_file_shows_empty_content_and_saves_the_edit(
    tmp_path: Path, created: list[dict[str, Any]]
) -> None:
    run = _empty_file_run(tmp_path, _ESCALATE)
    original = {"fileName": "totals.md", "content": None, "filePath": "/empty.md"}

    first = run.start()
    final = run.resume(_reviewed({**original, "content": "filled in"}))

    assert _shown(first) == {**original, "content": ""}
    assert _ran_with(final) == [{**original, "content": "filled in", "filePath": None}]
    assert [call["saved"] for call in created] == ["filled in"]


def test_each_create_file_in_one_subagent_task_reads_the_file_afresh(
    tmp_path: Path, created: list[dict[str, Any]]
) -> None:
    backend = FilesystemBackend(root_dir=str(tmp_path), virtual_mode=True)
    edited = _TABLE.replace("1,500", "2")

    def call(name: str, call_id: str, **args: Any) -> AIMessage:
        return AIMessage(
            content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
        )

    script = [
        call("task", "t1", description="save", subagent_type="general-purpose"),
        _save("s0", filePath="/totals.md"),
        call("write_file", "w1", file_path="/totals.md", content=_TABLE),
        _save("s1", filePath="/totals.md"),
        call(
            "edit_file",
            "e1",
            file_path="/totals.md",
            old_string="1,500",
            new_string="2",
        ),
        _save("s2", filePath="/totals.md"),
    ]
    run = _Run(tmp_path, [_guardrail(_BLOCK)], script, backend)

    run.start()

    assert [call["saved"] for call in created] == [_TABLE, edited]


def test_a_review_that_changes_only_line_breaks_is_an_edit() -> None:
    args = {"fileName": "t.md", "content": None, "filePath": "/t.md"}
    shown = {**args, "content": "a\nb\n"}
    reviewed = {**args, "content": "a\n\nb\n"}

    assert create_file_args_after_review(
        args, shown, reviewed, reviewed=True, rest=_no_rest
    ) == {
        **reviewed,
        "filePath": None,
    }
