"""A guarded chat whose process tool runs on the user's own robot."""

from typing import Any
from unittest.mock import MagicMock

import pytest
from uipath.platform.orchestrator import Job
from uipath.runtime import UiPathRuntimeStatus

from tests.agent.tools.test_local_robot_server_fallback import (
    LOCAL_RESULT,
    SAVE_NOTE,
    UNAVAILABLE,
    local_inputs,
    mock_uipath_client,
    save_note_resource,
)
from uipath_langchain.agent.guardrails.actions import (
    GuardrailAction,
    UserConfirmationAction,
)
from uipath_langchain.agent.tools.process_tool import create_process_tool
from uipath_langchain.runtime.chat_guardrails import ChatGuardrails, ChatHoldBack
from uipath_langchain.runtime.runtime import UiPathLangGraphRuntime

from ._guarded_chat import (
    SECRET,
    _answer,
    _assert_blocked,
    _graph,
    _guardrail,
    _Model,
    _Run,
    _serve,
    _Storage,
    _stream,
)

BLOCKED = "Save note to my computer blocked by an output guardrail: PII (email)"


@pytest.fixture
def orchestrator(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = mock_uipath_client()
    monkeypatch.setenv("UIPATH_FOLDER_PATH", "Shared/Agents")
    monkeypatch.setattr(
        "uipath_langchain.agent.tools.process_tool.UiPath", lambda: client
    )
    return client


class _Chat:
    """One exchange with a note to save, each run on a new runtime as after a restart."""

    def __init__(
        self,
        text: str = "hi",
        hold_results: bool = False,
        action: GuardrailAction | None = None,
    ) -> None:
        guardrail, block = _guardrail("Tool", tools=["Save_note"])
        self.graph = _graph(
            _Model(
                replies=[
                    _answer(
                        "", ("Save_note", {"in_Text": text}, "c1"), message_id="m1"
                    ),
                    _answer("Done"),
                ]
            ),
            [create_process_tool(save_note_resource(), is_conversational=True)],
            [(guardrail, action or block)],
        )
        self.storage = _Storage()
        self.guardrails = ChatGuardrails(
            hold_back=ChatHoldBack.NONE, hold_results=hold_results
        )

    async def run(self, reply: Any = None, paused: _Run | None = None) -> _Run:
        runtime = UiPathLangGraphRuntime(
            graph=self.graph,
            runtime_id="run",
            storage=self.storage,
            chat_guardrails=self.guardrails,
        )
        if paused is None:
            return await _stream(runtime, inputs=local_inputs())
        assert paused.result is not None, paused.error
        assert paused.result.status == UiPathRuntimeStatus.SUSPENDED
        assert isinstance(paused.result.output, dict)
        return await _stream(runtime, resume=dict.fromkeys(paused.result.output, reply))


def _job() -> Job:
    return Job(id=1, key="job-key", folder_key="folder-key", state="Successful")


@pytest.mark.asyncio
@pytest.mark.parametrize("hold_results", [False, True])
async def test_the_robot_is_told_to_run_the_call_once_it_was_checked(
    monkeypatch: pytest.MonkeyPatch, orchestrator: MagicMock, hold_results: bool
) -> None:
    _serve(monkeypatch)
    chat = _Chat(hold_results=hold_results)

    paused = await chat.run()

    assert [part for part in paused.chat if part[0] in ("card", "executing")] == [
        ("card", "c1", {"in_Text": "hi"}),
        ("executing", "c1"),
    ]
    start = next(
        p.tool_call.start for p in paused.payloads if p.tool_call and p.tool_call.start
    )
    assert start.is_client_side_tool is True
    assert start.local_execution.release_key == SAVE_NOTE["releaseKey"]

    resumed = await chat.run(LOCAL_RESULT, paused)

    assert resumed.error is None
    # The chat has the result already: it produced it.
    assert resumed.of("result") == []
    assert ("end", "m1") in resumed.chat
    orchestrator.processes.invoke_async.assert_not_called()


@pytest.mark.asyncio
async def test_the_robot_is_not_told_twice_to_run_a_call_the_user_confirmed(
    monkeypatch: pytest.MonkeyPatch, orchestrator: MagicMock
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)
    chat = _Chat(text=SECRET, action=UserConfirmationAction())

    asked = await chat.run()

    start = asked.payloads[-1].tool_call.start
    assert start.require_confirmation is True
    assert start.is_client_side_tool is True

    confirmed = await chat.run({"approved": True, "input": None}, asked)

    # The answer already told the chat to run it.
    assert confirmed.of("card") == confirmed.of("executing") == []

    resumed = await chat.run(LOCAL_RESULT, confirmed)

    assert resumed.error is None
    assert ("end", "m1") in resumed.chat
    orchestrator.processes.invoke_async.assert_not_called()


@pytest.mark.asyncio
async def test_a_blocked_input_never_reaches_the_robot(
    monkeypatch: pytest.MonkeyPatch, orchestrator: MagicMock
) -> None:
    _serve(monkeypatch, lambda name, text: SECRET in text)

    run = await _Chat(text=SECRET).run()

    _assert_blocked(run)
    assert run.of("card") == run.of("executing") == []
    run.assert_never_sent(SECRET)


@pytest.mark.asyncio
async def test_a_blocked_result_of_the_robot_is_replaced(
    monkeypatch: pytest.MonkeyPatch, orchestrator: MagicMock
) -> None:
    _serve(monkeypatch, lambda name, text: "MY-MAC" in text)
    chat = _Chat()

    blocked = await chat.run(LOCAL_RESULT, await chat.run())

    _assert_blocked(blocked)
    assert blocked.outcome == "kept"
    assert blocked.of("result") == [("result", "c1", BLOCKED, True)]
    assert blocked.replaced() == [("c1", True)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("blocks", "result"),
    [
        (False, ({"out_MachineName": "CLOUD-ROBOT"}, False)),
        (True, (BLOCKED, True)),
    ],
    ids=["passes", "blocked"],
)
async def test_a_call_the_robot_could_not_run_ends_as_its_server_call(
    monkeypatch: pytest.MonkeyPatch,
    orchestrator: MagicMock,
    blocks: bool,
    result: tuple[Any, bool],
) -> None:
    _serve(monkeypatch, lambda name, text: blocks and "CLOUD-ROBOT" in text)
    chat = _Chat()

    on_server = await chat.run(UNAVAILABLE, await chat.run())

    assert on_server.chat == [
        ("card", "c1_server", {"in_Text": "hi"}),
        ("executing", "c1_server"),
    ]
    assert on_server.trace_hidden() == [("start", "c1_server", True)]

    ended = await chat.run(_job(), on_server)

    assert ended.of("result") == [("result", "c1_server", *result)]
    assert ended.trace_hidden() == [("end", "c1_server", blocks)]
    assert ended.of("card") == []
    assert ("end", "m1") in ended.chat
    orchestrator.processes.invoke_async.assert_called_once()
