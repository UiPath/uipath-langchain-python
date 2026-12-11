"""A long-running A2A call that asks AgentHub to watch its task.

With ``EnableA2aTaskWatch`` on, the poll that suspends the run carries the ask as
request headers and suspends on two triggers: an API trigger AgentHub fires when
the task is done, and the timer the poll set before. Without the flag, outside a
job, or when the poll itself failed, the run suspends on the timer alone.
"""

import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Iterator, TypedDict

import httpx
import pytest
from a2a.client import ClientCallContext
from a2a.client.errors import A2AClientError
from a2a.types import (
    GetTaskRequest,
    Message,
    Part,
    Role,
    SendMessageRequest,
    StreamResponse,
    Task,
    TaskState,
    TaskStatus,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from uipath.core.feature_flags import FeatureFlags
from uipath.platform.common import WaitUntil

import uipath_langchain.agent.tools.a2a.long_running as long_running
from uipath_langchain.agent.tools.a2a.long_running import (
    TASK_WATCH_FLAG,
    A2aPollSettings,
    send_and_wait,
)

START_TIME = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
JOB_KEY = "6f1c2a51-58a0-4a0f-9d0b-0c6f3c1d2e4a"
FOLDER_KEY = "0b9f5d3e-1a2b-4c3d-8e4f-5a6b7c8d9e0f"

SETTINGS = A2aPollSettings(
    initial_inline_wait=timedelta(0),
    poll_intervals=(timedelta(minutes=5), timedelta(minutes=10)),
    max_wait=timedelta(hours=1),
)


class _Clock:
    def __init__(self) -> None:
        self.now = START_TIME

    def __call__(self) -> datetime:
        return self.now

    def advance(self, delta: timedelta) -> None:
        self.now += delta


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(long_running, "_utcnow", clock)

    async def _no_sleep(seconds: float) -> None:
        clock.advance(timedelta(seconds=seconds))

    monkeypatch.setattr(long_running, "asyncio", SimpleNamespace(sleep=_no_sleep))
    return clock


@pytest.fixture
def in_a_job(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UIPATH_JOB_KEY", JOB_KEY)
    monkeypatch.setenv("UIPATH_FOLDER_KEY", FOLDER_KEY)


@pytest.fixture
def watch_on() -> Iterator[None]:
    FeatureFlags.configure_flags({TASK_WATCH_FLAG: True})
    yield
    FeatureFlags.reset_flags()


def _task(state: TaskState) -> Task:
    return Task(id="task-1", context_id="ctx-1", status=TaskStatus(state=state))


def _working() -> Task:
    return _task(TaskState.TASK_STATE_WORKING)


def _completed() -> Task:
    return _task(TaskState.TASK_STATE_COMPLETED)


class _Client:
    """A2A client whose polls follow a script and record the headers they carried."""

    def __init__(self, polls: list[Task | Exception]) -> None:
        self._polls = list(polls)
        self.sent = 0
        self.poll_headers: list[dict[str, str] | None] = []

    async def send_message(self, request: SendMessageRequest):
        self.sent += 1
        yield StreamResponse(task=_working())

    async def get_task(
        self, request: GetTaskRequest, *, context: ClientCallContext | None = None
    ) -> Task:
        headers = context.service_parameters if context is not None else None
        self.poll_headers.append(dict(headers) if headers is not None else None)
        result = self._polls.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class _State(TypedDict):
    result: Any


def _graph(client: _Client, settings: A2aPollSettings = SETTINGS) -> Any:
    async def node(state: _State) -> dict[str, Any]:
        message = Message(role=Role.ROLE_USER, parts=[Part(text="build the report")])
        outcome = await send_and_wait(client, message, settings)  # type: ignore[arg-type]
        reply = outcome.reply
        assert isinstance(reply, Task)
        return {
            "result": {
                "state": TaskState.Name(reply.status.state),
                "timed_out": outcome.timed_out,
            }
        }

    builder = StateGraph(_State)
    builder.add_node("call", node)
    builder.add_edge(START, "call")
    builder.add_edge("call", END)
    return builder.compile(checkpointer=MemorySaver())


def _suspended_on(result: dict[str, Any]) -> tuple[str, Any]:
    interrupts = result["__interrupt__"]
    assert len(interrupts) == 1
    return interrupts[0].id, interrupts[0].value


def _watch_and_timer(value: Any) -> tuple[str, WaitUntil]:
    """The watch id and the timer of a suspend on both triggers."""
    assert isinstance(value, list) and len(value) == 2
    # Timer first: see ``_WatchAsk.suspend_until``.
    timer, api_request = value
    assert isinstance(timer, WaitUntil)
    assert list(api_request) == ["com.uipath/task"]
    assert list(api_request["com.uipath/task"]) == ["watchId"]
    return api_request["com.uipath/task"]["watchId"], timer


def _network_error() -> A2AClientError:
    error = A2AClientError("Network communication error")
    error.__cause__ = httpx.ConnectError("refused")
    return error


CONFIG: Any = {"configurable": {"thread_id": "t1"}}


async def test_the_suspending_poll_asks_for_a_watch_and_suspends_on_both_triggers(
    clock: _Clock, in_a_job: None, watch_on: None
) -> None:
    client = _Client([_working()])

    result = await _graph(client).ainvoke({"result": None}, CONFIG)

    watch_id, timer = _watch_and_timer(_suspended_on(result)[1])
    assert str(uuid.UUID(watch_id)) == watch_id
    # The timer is the one the poll would have set without a watch.
    assert timer.resume_time == START_TIME + timedelta(minutes=5)
    assert client.poll_headers == [
        {
            "X-UiPath-Task-Watch-Id": watch_id,
            "X-UiPath-Task-Watch-Job-Key": JOB_KEY,
            "X-UiPath-Task-Watch-Job-Folder-Key": FOLDER_KEY,
            "X-UiPath-Task-Watch-Seconds": "300",
        }
    ]


async def test_a_run_woken_by_the_watch_reads_the_task_and_returns_it(
    clock: _Clock, in_a_job: None, watch_on: None
) -> None:
    client = _Client([_working(), _completed()])
    graph = _graph(client)
    first = await graph.ainvoke({"result": None}, CONFIG)
    interrupt_id, value = _suspended_on(first)
    watch_id, _ = _watch_and_timer(value)

    # AgentHub delivers this to the API trigger one minute in, long before the timer.
    clock.advance(timedelta(minutes=1))
    payload = {"com.uipath/task": {"watchId": watch_id, "status": "completed"}}
    final = await graph.ainvoke(Command(resume={interrupt_id: payload}), CONFIG)

    assert final["result"] == {"state": "TASK_STATE_COMPLETED", "timed_out": False}
    assert client.sent == 1
    assert len(client.poll_headers) == 2


async def test_a_run_woken_by_the_timer_asks_for_a_new_watch(
    clock: _Clock, in_a_job: None, watch_on: None
) -> None:
    client = _Client([_working(), _working()])
    graph = _graph(client)
    first = await graph.ainvoke({"result": None}, CONFIG)
    interrupt_id, value = _suspended_on(first)
    first_watch, timer = _watch_and_timer(value)

    clock.advance(timedelta(minutes=5))
    resumed = {interrupt_id: {"resumeTime": timer.resume_time.isoformat()}}
    second = await graph.ainvoke(Command(resume=resumed), CONFIG)

    second_watch, second_timer = _watch_and_timer(_suspended_on(second)[1])
    assert second_watch != first_watch
    assert second_timer.resume_time == clock.now + timedelta(minutes=10)
    headers = client.poll_headers[1]
    assert headers is not None
    assert headers["X-UiPath-Task-Watch-Id"] == second_watch
    assert headers["X-UiPath-Task-Watch-Seconds"] == "600"


async def test_without_the_flag_the_run_suspends_on_the_timer_alone(
    clock: _Clock, in_a_job: None
) -> None:
    client = _Client([_working()])

    result = await _graph(client).ainvoke({"result": None}, CONFIG)

    value = _suspended_on(result)[1]
    assert isinstance(value, WaitUntil)
    assert client.poll_headers == [None]


async def test_outside_a_job_there_is_nothing_to_wake_and_no_ask(
    clock: _Clock, watch_on: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("UIPATH_JOB_KEY", raising=False)
    monkeypatch.delenv("UIPATH_FOLDER_KEY", raising=False)
    client = _Client([_working()])

    result = await _graph(client).ainvoke({"result": None}, CONFIG)

    assert isinstance(_suspended_on(result)[1], WaitUntil)
    assert client.poll_headers == [None]


@pytest.mark.parametrize("job_key", ["", "12345", "not-a-guid"])
async def test_a_job_key_that_is_not_a_guid_is_not_sent(
    clock: _Clock, watch_on: None, monkeypatch: pytest.MonkeyPatch, job_key: str
) -> None:
    monkeypatch.setenv("UIPATH_JOB_KEY", job_key)
    monkeypatch.setenv("UIPATH_FOLDER_KEY", FOLDER_KEY)
    client = _Client([_working()])

    result = await _graph(client).ainvoke({"result": None}, CONFIG)

    assert isinstance(_suspended_on(result)[1], WaitUntil)
    assert client.poll_headers == [None]


async def test_a_poll_that_failed_suspends_on_the_timer_alone(
    clock: _Clock, in_a_job: None, watch_on: None
) -> None:
    # The ask rode on a request that never got an answer, so no watch started.
    client = _Client([_network_error()])

    result = await _graph(client).ainvoke({"result": None}, CONFIG)

    value = _suspended_on(result)[1]
    assert isinstance(value, WaitUntil)
    assert value.resume_time == START_TIME + timedelta(minutes=5)
    assert client.poll_headers[0] is not None


async def test_a_wait_too_short_to_watch_is_not_asked_for(
    clock: _Clock, in_a_job: None, watch_on: None
) -> None:
    settings = A2aPollSettings(
        initial_inline_wait=timedelta(0),
        poll_intervals=(timedelta(seconds=20),),
        max_wait=timedelta(hours=1),
    )
    client = _Client([_working()])

    result = await _graph(client, settings).ainvoke({"result": None}, CONFIG)

    assert isinstance(_suspended_on(result)[1], WaitUntil)
    assert client.poll_headers == [None]


async def test_a_task_that_has_settled_suspends_on_nothing(
    clock: _Clock, in_a_job: None, watch_on: None
) -> None:
    client = _Client([_completed()])

    result = await _graph(client).ainvoke({"result": None}, CONFIG)

    assert "__interrupt__" not in result
    assert result["result"] == {"state": "TASK_STATE_COMPLETED", "timed_out": False}


# --- the suspend, through the real trigger handler and the resumable runtime ----


class _TriggerStorage:
    """The resume triggers of one run, as the runtime's storage keeps them."""

    def __init__(self) -> None:
        self.triggers: list[Any] = []

    async def save_triggers(self, runtime_id: str, triggers: list[Any]) -> None:
        self.triggers = list(triggers)

    async def get_triggers(self, runtime_id: str) -> list[Any] | None:
        return list(self.triggers)

    async def delete_triggers(self, runtime_id: str, triggers: list[Any]) -> None:
        self.triggers = [t for t in self.triggers if t not in triggers]


async def _suspended_run(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, str]:
    """A run suspended on a watch: its runtime, its storage and the watch id."""
    from uipath.platform.resume_triggers import UiPathResumeTriggerHandler
    from uipath.runtime.resumable.runtime import UiPathResumableRuntime

    monkeypatch.setenv("UIPATH_JOB_KEY", JOB_KEY)
    monkeypatch.setenv("UIPATH_FOLDER_KEY", FOLDER_KEY)
    FeatureFlags.configure_flags({TASK_WATCH_FLAG: True})
    try:
        ask = long_running._WatchAsk.for_wait(timedelta(minutes=5))
    finally:
        FeatureFlags.reset_flags()
    assert ask is not None

    handler = UiPathResumeTriggerHandler()
    triggers = await handler.create_triggers(
        ask.suspend_until(START_TIME + timedelta(minutes=5))
    )
    for trigger in triggers:
        trigger.interrupt_id = "interrupt-1"
    storage = _TriggerStorage()
    await storage.save_triggers("run-1", triggers)
    runtime = UiPathResumableRuntime(
        delegate=None,  # type: ignore[arg-type]
        storage=storage,  # type: ignore[arg-type]
        trigger_manager=handler,
        runtime_id="run-1",
    )
    return runtime, storage, ask.watch_id


def _orchestrator_inbox(monkeypatch: pytest.MonkeyPatch, payload: Any) -> list[str]:
    """Orchestrator's answer for an API trigger's inbox; an exception when undelivered."""
    read: list[str] = []

    async def retrieve_api_payload_async(inbox_id: str) -> Any:
        read.append(inbox_id)
        if isinstance(payload, Exception):
            raise payload
        return payload

    sdk = SimpleNamespace(
        jobs=SimpleNamespace(retrieve_api_payload_async=retrieve_api_payload_async)
    )
    monkeypatch.setattr("uipath.platform.resume_triggers._protocol.UiPath", lambda: sdk)
    return read


async def test_the_suspend_becomes_a_timer_then_an_api_trigger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from uipath.core.triggers import UiPathResumeTriggerType

    _, storage, watch_id = await _suspended_run(monkeypatch)

    timer, api = storage.triggers
    assert timer.trigger_type == UiPathResumeTriggerType.TIMER
    assert timer.resume_time == START_TIME + timedelta(minutes=5)
    assert api.trigger_type == UiPathResumeTriggerType.API
    # What AgentHub looks for among the job's triggers.
    assert api.api_resume.request == {"com.uipath/task": {"watchId": watch_id}}
    assert str(uuid.UUID(api.api_resume.inbox_id)) == api.api_resume.inbox_id


async def test_a_timer_wake_resumes_the_run_though_nothing_was_delivered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # No watch started, or it could not deliver: Orchestrator has no payload for
    # the API trigger and answers its read with an error.
    runtime, storage, _ = await _suspended_run(monkeypatch)
    read = _orchestrator_inbox(monkeypatch, RuntimeError("404 PayloadNotDelivered"))

    resume = await runtime._restore_resume_input(None)

    assert list(resume) == ["interrupt-1"]
    assert read == []
    # Both siblings are gone: the next poll suspends on triggers of its own.
    assert storage.triggers == []


async def test_a_watch_wake_resumes_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime, storage, watch_id = await _suspended_run(monkeypatch)
    _orchestrator_inbox(
        monkeypatch, {"com.uipath/task": {"watchId": watch_id, "status": "completed"}}
    )

    resume = await runtime._restore_resume_input(None)

    assert list(resume) == ["interrupt-1"]
    assert storage.triggers == []


async def test_the_resume_value_of_either_wake_makes_the_call_poll_again(
    clock: _Clock, in_a_job: None, watch_on: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The value the runtime resumes with is the timer sibling's, wrapped with its
    # trigger. The call must read it as "woken", not as a saved step result.
    runtime, _, _ = await _suspended_run(monkeypatch)
    _orchestrator_inbox(monkeypatch, RuntimeError("404 PayloadNotDelivered"))
    resume_value = (await runtime._restore_resume_input(None))["interrupt-1"]

    client = _Client([_working(), _completed()])
    graph = _graph(client)
    first = await graph.ainvoke({"result": None}, CONFIG)
    interrupt_id, _ = _suspended_on(first)
    clock.advance(timedelta(minutes=5))
    final = await graph.ainvoke(Command(resume={interrupt_id: resume_value}), CONFIG)

    assert final["result"] == {"state": "TASK_STATE_COMPLETED", "timed_out": False}
    assert len(client.poll_headers) == 2


# --- a conversational run ---------------------------------------------------------


@pytest.fixture
def conversational(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A run whose config file carries a conversation id, as a conversational job's does."""
    from uipath.platform.common import UiPathConfig

    config = tmp_path / "uipath.json"
    config.write_text(
        '{"fpsProperties": {"conversationalService.conversationId": "conversation-1"}}'
    )
    monkeypatch.setenv("UIPATH_CONFIG_PATH", str(config))
    UiPathConfig.__dict__.pop("_config_data", None)
    yield
    UiPathConfig.__dict__.pop("_config_data", None)


async def test_a_conversational_run_never_asks_for_a_watch(
    clock: _Clock, in_a_job: None, watch_on: None, conversational: None
) -> None:
    # Its runtime holds an API trigger open as a tool call waiting on the user, and
    # cannot be woken by a delivery; the timer is what it already suspends on.
    assert long_running._is_conversational()
    client = _Client([_working()])

    result = await _graph(client).ainvoke({"result": None}, CONFIG)

    value = _suspended_on(result)[1]
    assert isinstance(value, WaitUntil)
    assert value.resume_time == START_TIME + timedelta(minutes=5)
    assert client.poll_headers == [None]


def test_a_run_without_a_conversation_id_is_not_conversational(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from uipath.platform.common import UiPathConfig

    config = tmp_path / "uipath.json"
    config.write_text('{"fpsProperties": {}}')
    monkeypatch.setenv("UIPATH_CONFIG_PATH", str(config))
    UiPathConfig.__dict__.pop("_config_data", None)
    try:
        assert not long_running._is_conversational()
    finally:
        UiPathConfig.__dict__.pop("_config_data", None)
