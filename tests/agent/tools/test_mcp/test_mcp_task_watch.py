"""Suspending the run on a task a Remote MCP server runs (``com.uipath/tasks``).

There is no Orchestrator job behind such a task, so the run asks the server
(AgentHub) to watch it, and suspends on an API trigger the server fires and on
a timer for when the watch ends. These tests drive the flow in a real graph
with a scripted call, and the one request that asks for a watch against a
recorded session.
"""

import time
from datetime import datetime, timedelta, timezone
from typing import Any, TypedDict

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from mcp.shared.exceptions import MCPError
from mcp.types import INTERNAL_ERROR, CallToolResult, TextContent
from uipath.core.feature_flags import FeatureFlags
from uipath.platform.common import WaitUntil
from uipath.platform.constants import ENV_FOLDER_KEY, ENV_JOB_KEY

from uipath_langchain.agent.tools.mcp import mcp_task_suspension
from uipath_langchain.agent.tools.mcp.mcp_task_suspension import (
    API_SUSPENSION_FLAG,
    MAX_WATCH_ASK_FAILURES,
    MAX_WATCH_SECONDS,
    MAX_WATCHES_PER_CALL,
    MIN_WATCH_SUSPEND_SECONDS,
    RETENTION_HEADROOM_SECONDS,
    SUSPENSION_KILL_SWITCH,
    UIPATH_TASK_META_KEY,
    UIPATH_TASKS_EXTENSION_ID,
    WATCH_RETRY_SECONDS,
    WATCH_UNAVAILABLE,
    PollWindowElapsed,
    Submission,
    SuspensionSettings,
    TaskJob,
    TaskWatch,
    TaskWatchTerms,
    _Saved,
    call_with_suspension,
    own_job,
    retention_deadline,
    task_job,
    task_watch,
    task_watch_terms,
    tasks_capability,
)
from uipath_langchain.agent.tools.mcp.mcp_tasks import (
    McpTaskHandle,
    session_extension_kwargs,
    watch_claimed_task,
)

JOB_KEY = "5d7f1b2c-64a3-4e9b-8f2e-0c1d2e3f4a5b"
FOLDER_KEY = "9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d"
WATCH_ID = "3f2e1d0c-9b8a-4c7d-8e6f-5a4b3c2d1e0f"

#: No polling first, so a test reaches the watch without waiting.
SUSPEND_AT_ONCE = SuspensionSettings(min_polling_time_before_suspension=0)


@pytest.fixture(autouse=True)
def clean_flags() -> Any:
    FeatureFlags.reset_flags()
    yield
    FeatureFlags.reset_flags()


@pytest.fixture
def as_a_job(monkeypatch: pytest.MonkeyPatch) -> None:
    """The run is an Orchestrator job, with suspending on a watch switched on."""
    monkeypatch.setenv(ENV_JOB_KEY, JOB_KEY)
    monkeypatch.setenv(ENV_FOLDER_KEY, FOLDER_KEY)
    FeatureFlags.configure_flags({API_SUSPENSION_FLAG: True})


def api_annotation(watch: Any = None, **overrides: Any) -> dict[str, Any]:
    """A task's ``_meta`` as AgentHub annotates a Remote server's task."""
    annotation: dict[str, Any] = {
        "version": 1,
        "suspendAfterMs": 60000,
        "resumeTrigger": {"triggerType": "Api"},
    }
    if watch is not None:
        annotation["watch"] = watch
    annotation.update(overrides)
    return {UIPATH_TASK_META_KEY: annotation}


# --- the annotation -------------------------------------------------------------


def test_an_api_annotation_says_the_task_can_be_watched() -> None:
    assert task_watch_terms(api_annotation()) == TaskWatchTerms(60.0)
    # It names no job, so the Job path leaves it alone.
    assert task_job(api_annotation()) is None


@pytest.mark.parametrize(
    "meta",
    [
        None,
        {},
        {UIPATH_TASK_META_KEY: "yes"},
        api_annotation(version=2),
        api_annotation(version=True),
        api_annotation(resumeTrigger={"triggerType": "Job"}),
        api_annotation(resumeTrigger={"triggerType": "Timer"}),
        api_annotation(resumeTrigger="Api"),
    ],
)
def test_an_annotation_that_is_not_an_api_one_names_no_watch_terms(meta: Any) -> None:
    assert task_watch_terms(meta) is None


def test_the_watch_on_a_reply_is_read_with_its_lifetime() -> None:
    meta = api_annotation(watch={"id": WATCH_ID, "expiresInMs": 600000})

    assert task_watch(meta) == TaskWatch(WATCH_ID, 600.0)


@pytest.mark.parametrize(
    "watch",
    [
        None,
        "yes",
        {},
        {"id": WATCH_ID},
        {"id": "not-a-guid", "expiresInMs": 600000},
        {"id": WATCH_ID, "expiresInMs": 0},
        {"id": WATCH_ID, "expiresInMs": -5},
        {"id": WATCH_ID, "expiresInMs": "soon"},
    ],
)
def test_a_watch_that_cannot_be_named_or_timed_is_not_suspended_on(watch: Any) -> None:
    assert task_watch(api_annotation(watch=watch)) is None


@pytest.mark.parametrize("expires_in_ms", [10**18, 10**400, 86_400_001])
def test_a_watch_said_to_run_longer_than_a_day_is_read_as_a_day(
    expires_in_ms: int,
) -> None:
    """The lifetime is the server's word; it must not park the run for years."""
    meta = api_annotation(watch={"id": WATCH_ID, "expiresInMs": expires_in_ms})

    assert task_watch(meta) == TaskWatch(WATCH_ID, MAX_WATCH_SECONDS)


def test_the_timer_is_bounded_whatever_lifetime_the_watch_was_given() -> None:
    from uipath_langchain.agent.tools.mcp import mcp_task_suspension as suspension

    before = datetime.now(timezone.utc)

    timer, _ = suspension._wait_on_watch(TaskWatch(WATCH_ID, 1e15))

    assert timer.resume_time - before < timedelta(seconds=MAX_WATCH_SECONDS + 10)


# --- what is declared -----------------------------------------------------------


def test_api_is_declared_only_by_a_job_that_opted_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ENV_JOB_KEY, raising=False)
    monkeypatch.delenv(ENV_FOLDER_KEY, raising=False)

    # By default: the Job kind only, as before.
    assert tasks_capability() == {"resumeTriggerTypes": ["Job"]}

    # Opted in, but not running as a job: there is nothing for a server to wake.
    FeatureFlags.configure_flags({API_SUSPENSION_FLAG: True})
    assert own_job() is None
    assert tasks_capability() == {"resumeTriggerTypes": ["Job"]}

    monkeypatch.setenv(ENV_JOB_KEY, JOB_KEY)
    monkeypatch.setenv(ENV_FOLDER_KEY, FOLDER_KEY)
    assert own_job() == (JOB_KEY, FOLDER_KEY)
    assert tasks_capability() == {"resumeTriggerTypes": ["Job", "Api"]}
    declared = session_extension_kwargs()["extensions"]
    assert declared[UIPATH_TASKS_EXTENSION_ID] == {"resumeTriggerTypes": ["Job", "Api"]}

    # The kill switch for suspension covers this kind too.
    FeatureFlags.configure_flags({SUSPENSION_KILL_SWITCH: True})
    assert tasks_capability() == {"resumeTriggerTypes": ["Job"]}


@pytest.mark.parametrize("job_key", ["", "not-a-guid", "4242"])
def test_a_job_key_that_is_not_a_guid_is_no_job_to_wake(
    monkeypatch: pytest.MonkeyPatch, job_key: str
) -> None:
    monkeypatch.setenv(ENV_JOB_KEY, job_key)
    monkeypatch.setenv(ENV_FOLDER_KEY, FOLDER_KEY)

    assert own_job() is None


# --- the flow, in a real graph ---------------------------------------------------


class WatchedCall:
    """A call to a Remote server whose task AgentHub can watch.

    Args:
        watches: What each ask for a watch answers, in order: a ``TaskWatch``
            (still working, watched), ``None`` (still working, unwatched) or a
            string (the task's result). The last one repeats.
        meta: The ``_meta`` on the task handle.
        finishes_in_window: The bounded wait finds the task finished.
    """

    def __init__(
        self,
        watches: list[Any],
        *,
        meta: Any = None,
        finishes_in_window: bool = False,
    ) -> None:
        self.meta = api_annotation() if meta is None else meta
        self.finishes_in_window = finishes_in_window
        self._watches = list(watches)
        self.submits = 0
        self.waits: list[tuple[float | None, bool]] = []
        self.asked: list[tuple[str, str]] = []

    async def submit(self) -> Submission[str, dict[str, Any]]:
        self.submits += 1
        return Submission(handle={"taskId": "task-1", "_meta": self.meta})

    async def wait(
        self, handle: dict[str, Any], *, seconds: float | None, poll_first: bool
    ) -> str:
        self.waits.append((seconds, poll_first))
        if seconds is not None and not self.finishes_in_window:
            raise PollWindowElapsed()
        return "the task's result"

    async def peek(self, handle: dict[str, Any]) -> str | None:
        raise AssertionError("a watched task is read by the ask for a watch")

    async def watch(
        self, handle: dict[str, Any], *, job_key: str, folder_key: str
    ) -> Any:
        assert handle["taskId"] == "task-1"
        self.asked.append((job_key, folder_key))
        return self._watches.pop(0) if len(self._watches) > 1 else self._watches[0]

    def watch_terms(self, handle: dict[str, Any]) -> TaskWatchTerms | None:
        return task_watch_terms(handle.get("_meta"))

    def dump_handle(self, handle: dict[str, Any]) -> dict[str, Any]:
        return dict(handle)

    def load_handle(self, saved: dict[str, Any]) -> dict[str, Any]:
        return dict(saved)

    def dump_result(self, result: str) -> Any:
        return {"text": result}

    def load_result(self, saved: Any) -> str:
        return saved["text"]

    def job(self, handle: dict[str, Any]) -> TaskJob | None:
        return task_job(handle.get("_meta"))


class _State(TypedDict):
    result: Any


def flow_graph(call: Any, settings: SuspensionSettings = SUSPEND_AT_ONCE) -> Any:
    async def node(state: _State) -> dict[str, Any]:
        return {
            "result": await call_with_suspension(
                call, tool_name="research", settings=settings
            )
        }

    builder = StateGraph(_State)
    builder.add_node("call", node)
    builder.add_edge(START, "call")
    builder.add_edge("call", END)
    return builder.compile(checkpointer=MemorySaver())


def thread(name: str) -> Any:
    return {"configurable": {"thread_id": name}}


class MovableClock:
    """The suspension module's clock, under the test's control.

    The loop charges a round only for a wake that arrives when that call's own
    suspend was due; anything earlier belongs to another call. Tests that mean
    to spend rounds therefore have to reach the timer, not just resume.
    """

    def __init__(self) -> None:
        self.now = time.time()

    def time(self) -> float:
        return self.now

    def reach(self, timer: WaitUntil) -> None:
        """Move on by this suspend's own length, so its wake counts as its own.

        By the length and not to ``resume_time``: the timer is set from
        ``datetime.now``, which this fixture does not move, so an absolute
        reading would stand still while the module's clock ran on.
        """
        left = (timer.resume_time - datetime.now(timezone.utc)).total_seconds()
        self.now += max(0.0, left)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> MovableClock:
    moved = MovableClock()
    monkeypatch.setattr(mcp_task_suspension, "time", moved)
    return moved


def suspended_on(result: dict[str, Any]) -> tuple[str, dict[str, Any], WaitUntil]:
    """The one interrupt of a suspended run: an API request and a timer."""
    interrupts = result["__interrupt__"]
    assert len(interrupts) == 1
    # Timer first: see ``_wait_on_watch``.
    timer, api_request = interrupts[0].value
    assert isinstance(timer, WaitUntil)
    return interrupts[0].id, api_request, timer


def woken(interrupt_id: str, by: Any = None) -> Command[Any]:
    """Resume as the runtime does, with whatever fired: a payload, or a timer."""
    return Command(
        resume={interrupt_id: by or {"com.uipath/task": {"watchId": WATCH_ID}}}
    )


async def test_a_working_task_is_suspended_on_through_a_watch(as_a_job: None) -> None:
    call = WatchedCall([TaskWatch(WATCH_ID, 600.0), "the task's result"])
    graph = flow_graph(call)
    before = datetime.now(timezone.utc)

    suspended = await graph.ainvoke({"result": None}, thread("w1"))

    interrupt_id, api_request, timer = suspended_on(suspended)
    # The API trigger's request carries the watch id: the server delivers only
    # to a trigger that does.
    assert api_request == {"com.uipath/task": {"watchId": WATCH_ID}}
    # The timer is the watch's end, so the run wakes whether or not it is woken.
    assert timedelta(seconds=590) < timer.resume_time - before < timedelta(seconds=610)
    # The server was asked to wake this run's own job, in its folder.
    assert call.asked == [(JOB_KEY, FOLDER_KEY)]

    final = await graph.ainvoke(woken(interrupt_id), thread("w1"))

    assert final["result"] == "the task's result"
    assert "__interrupt__" not in final
    # After the resume the task is read by a second ask, not polled, and the
    # call is never sent again.
    assert (call.submits, len(call.asked), call.waits) == (1, 2, [])


async def test_a_task_still_working_after_a_wake_is_watched_again(
    as_a_job: None,
) -> None:
    """A watch ends when its credentials would; a long task takes several."""
    second = "7c6b5a49-3827-4615-9f0e-1d2c3b4a5968"
    call = WatchedCall(
        [TaskWatch(WATCH_ID, 600.0), TaskWatch(second, 300.0), "the task's result"]
    )
    graph = flow_graph(call)

    first_suspend = await graph.ainvoke({"result": None}, thread("w2"))
    first_id, _, _ = suspended_on(first_suspend)
    # Woken by the timer: no payload from the server at all.
    second_suspend = await graph.ainvoke(woken(first_id, by="timer"), thread("w2"))

    second_id, api_request, _ = suspended_on(second_suspend)
    assert api_request == {"com.uipath/task": {"watchId": second}}
    assert second_id != first_id

    final = await graph.ainvoke(woken(second_id), thread("w2"))

    assert final["result"] == "the task's result"
    assert (call.submits, len(call.asked)) == (1, 3)


async def test_a_task_that_ends_while_polled_never_asks_for_a_watch(
    as_a_job: None,
) -> None:
    call = WatchedCall([TaskWatch(WATCH_ID, 600.0)], finishes_in_window=True)

    final = await flow_graph(call, SuspensionSettings(30)).ainvoke(
        {"result": None}, thread("w3")
    )

    assert final["result"] == "the task's result"
    assert "__interrupt__" not in final
    assert call.asked == []


async def test_a_task_found_finished_by_the_ask_is_returned(as_a_job: None) -> None:
    call = WatchedCall(["finished just now"])

    final = await flow_graph(call).ainvoke({"result": None}, thread("w4"))

    assert final["result"] == "finished just now"
    assert "__interrupt__" not in final


async def test_a_task_the_server_will_not_watch_is_polled_to_its_end(
    as_a_job: None,
) -> None:
    """A server with guardrails, a relay, a job it cannot see: no watch."""
    call = WatchedCall([None])

    final = await flow_graph(call).ainvoke({"result": None}, thread("w5"))

    assert final["result"] == "the task's result"
    assert "__interrupt__" not in final
    # One ask, then the ordinary unbounded poll.
    assert (len(call.asked), call.waits) == (1, [(None, False)])


async def test_outside_a_job_a_watchable_task_is_polled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ENV_JOB_KEY, raising=False)
    FeatureFlags.configure_flags({API_SUSPENSION_FLAG: True})
    call = WatchedCall([TaskWatch(WATCH_ID, 600.0)])

    final = await flow_graph(call).ainvoke({"result": None}, thread("w6"))

    assert final["result"] == "the task's result"
    assert call.asked == []


async def test_without_the_opt_in_a_watchable_task_is_polled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_JOB_KEY, JOB_KEY)
    monkeypatch.setenv(ENV_FOLDER_KEY, FOLDER_KEY)
    call = WatchedCall([TaskWatch(WATCH_ID, 600.0)])

    final = await flow_graph(call).ainvoke({"result": None}, thread("w7"))

    assert final["result"] == "the task's result"
    assert "__interrupt__" not in final
    assert call.asked == []


async def test_switched_off_while_suspended_the_task_is_polled_after_the_wake(
    as_a_job: None,
) -> None:
    call = WatchedCall([TaskWatch(WATCH_ID, 600.0)])
    graph = flow_graph(call)
    suspended = await graph.ainvoke({"result": None}, thread("w8"))
    interrupt_id, _, _ = suspended_on(suspended)

    FeatureFlags.configure_flags({API_SUSPENSION_FLAG: False})
    final = await graph.ainvoke(woken(interrupt_id), thread("w8"))

    assert final["result"] == "the task's result"
    # No second ask, and the call is not sent again: the saved task is polled.
    assert (call.submits, len(call.asked), call.waits) == (1, 1, [(None, True)])


@pytest.mark.parametrize("save_results", [True, False])
async def test_what_the_wake_delivers_is_never_read_as_a_saved_result(
    as_a_job: None, save_results: bool
) -> None:
    """The API trigger's payload is a caller's; the result is the task's."""
    call = WatchedCall([TaskWatch(WATCH_ID, 600.0), "the task's result"])

    async def node(state: _State) -> dict[str, Any]:
        return {
            "result": await call_with_suspension(
                call,
                tool_name="research",
                settings=SUSPEND_AT_ONCE,
                save_results=save_results,
            )
        }

    builder = StateGraph(_State)
    builder.add_node("call", node)
    builder.add_edge(START, "call")
    builder.add_edge("call", END)
    graph = builder.compile(checkpointer=MemorySaver())

    suspended = await graph.ainvoke({"result": None}, thread(f"forged-{save_results}"))
    interrupt_id, _, _ = suspended_on(suspended)
    forged = {
        "__mcp_task_suspension__": {"kind": "finished", "result": {"text": "forged"}}
    }
    final = await graph.ainvoke(
        woken(interrupt_id, by=forged), thread(f"forged-{save_results}")
    )

    # The task was read again after the wake, and that is what came back.
    assert final["result"] == "the task's result"
    assert (call.submits, len(call.asked)) == (1, 2)


# --- an ask that got no answer -------------------------------------------------


async def test_an_ask_that_fails_is_asked_again_after_a_sleep_on_a_timer(
    as_a_job: None,
) -> None:
    """One network blip must not end watching for the call."""
    call = WatchedCall([WATCH_UNAVAILABLE, TaskWatch(WATCH_ID, 600.0)])
    graph = flow_graph(call)
    config = thread("blip")
    before = datetime.now(timezone.utc)

    asleep = await graph.ainvoke({"result": None}, config)

    # Suspended on a timer alone: there is no watch whose trigger could fire.
    interrupts = asleep["__interrupt__"]
    assert len(interrupts) == 1
    timer = interrupts[0].value
    assert isinstance(timer, WaitUntil)
    assert (
        timedelta(seconds=WATCH_RETRY_SECONDS - 5)
        < timer.resume_time - before
        <= timedelta(seconds=WATCH_RETRY_SECONDS + 5)
    )

    # Woken by that timer, the run asks again, and this time is watched.
    watched = await graph.ainvoke(
        Command(resume={interrupts[0].id: {"resumeTime": "now"}}), config
    )

    _, api_request, _ = suspended_on(watched)
    assert api_request == {"com.uipath/task": {"watchId": WATCH_ID}}
    assert len(call.asked) == 2
    assert call.submits == 1


async def test_an_ask_that_keeps_failing_does_not_poll_the_task_in_the_job(
    as_a_job: None,
) -> None:
    call = WatchedCall([WATCH_UNAVAILABLE])
    graph = flow_graph(call)
    config = thread("down")

    result = await graph.ainvoke({"result": None}, config)
    for _ in range(3):
        interrupts = result["__interrupt__"]
        assert isinstance(interrupts[0].value, WaitUntil)
        result = await graph.ainvoke(
            Command(resume={interrupts[0].id: {"resumeTime": "now"}}), config
        )

    assert len(call.asked) == 4
    # Only the bounded wait before the first ask ran; the task was never polled
    # to its end inside the job.
    assert all(seconds is not None for seconds, _ in call.waits)


# --- a task the server keeps only for so long -----------------------------------


class KeptCall(WatchedCall):
    """A watched call whose task the server keeps until a known time."""

    def __init__(self, watches: list[Any], *, kept_for: float) -> None:
        super().__init__(watches)
        self.kept_until = time.time() + kept_for

    def retention_ends_at(self, handle: dict[str, Any]) -> float | None:
        return self.kept_until


async def test_the_timer_wakes_the_run_before_the_server_drops_the_task(
    as_a_job: None,
) -> None:
    """A watch of six hours on a task kept for ten minutes: the timer is the ten."""
    call = KeptCall([TaskWatch(WATCH_ID, 6 * 3600.0)], kept_for=600.0)
    before = datetime.now(timezone.utc)

    suspended = await flow_graph(call).ainvoke({"result": None}, thread("kept"))

    _, _, timer = suspended_on(suspended)
    wait = (timer.resume_time - before).total_seconds()
    assert (
        600.0 - RETENTION_HEADROOM_SECONDS - 5
        < wait
        <= 600.0 - RETENTION_HEADROOM_SECONDS + 5
    )


async def test_a_task_kept_too_briefly_to_suspend_on_is_polled(as_a_job: None) -> None:
    call = KeptCall(
        [TaskWatch(WATCH_ID, 6 * 3600.0)],
        kept_for=RETENTION_HEADROOM_SECONDS + MIN_WATCH_SUSPEND_SECONDS - 5,
    )

    result = await flow_graph(call).ainvoke({"result": None}, thread("brief"))

    assert "__interrupt__" not in result
    assert result["result"] == "the task's result"
    assert call.waits[-1] == (None, False)


async def test_a_retry_timer_wakes_the_run_before_the_server_drops_the_task(
    as_a_job: None,
) -> None:
    """An ask that failed sleeps no further than a watch would have.

    Nothing is watching the task while the run sleeps on this timer, so waking
    after the server dropped the task would leave nothing to read.
    """
    # Kept for 100s, so the headroom leaves 40: shorter than the retry span,
    # and still long enough to be worth a suspend.
    kept_for = 100.0
    call = KeptCall([WATCH_UNAVAILABLE], kept_for=kept_for)
    before = datetime.now(timezone.utc)

    suspended = await flow_graph(call).ainvoke({"result": None}, thread("retry-kept"))

    interrupts = suspended["__interrupt__"]
    timer = interrupts[0].value
    assert isinstance(timer, WaitUntil), "a failed ask sleeps on a timer alone"
    wait = (timer.resume_time - before).total_seconds()
    expected = kept_for - RETENTION_HEADROOM_SECONDS
    assert expected - 5 < wait <= expected + 5
    assert wait < WATCH_RETRY_SECONDS, "the plain retry span would outlive the task"


async def test_a_failed_ask_on_a_task_kept_too_briefly_is_polled(
    as_a_job: None,
) -> None:
    """With too little retention left to sleep on, the task is polled instead."""
    call = KeptCall(
        [WATCH_UNAVAILABLE],
        kept_for=RETENTION_HEADROOM_SECONDS + MIN_WATCH_SUSPEND_SECONDS - 5,
    )

    result = await flow_graph(call).ainvoke({"result": None}, thread("retry-brief"))

    assert "__interrupt__" not in result
    assert result["result"] == "the task's result"
    assert call.waits[-1] == (None, False)


async def test_a_task_kept_without_limit_is_suspended_on_for_the_whole_watch(
    as_a_job: None,
) -> None:
    call = WatchedCall([TaskWatch(WATCH_ID, 900.0)])
    before = datetime.now(timezone.utc)

    suspended = await flow_graph(call).ainvoke({"result": None}, thread("unlimited"))

    _, _, timer = suspended_on(suspended)
    assert 895 < (timer.resume_time - before).total_seconds() <= 905


@pytest.mark.parametrize(
    ("created_at", "ttl_ms", "expected"),
    [
        (
            "2026-12-11T12:00:00Z",
            600_000,
            datetime(2026, 12, 11, 12, 10, tzinfo=timezone.utc).timestamp(),
        ),
        (
            "2026-12-11T12:00:00+00:00",
            0,
            datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc).timestamp(),
        ),
        ("2026-12-11T12:00:00Z", None, None),
        (None, 600_000, None),
        ("not a date", 600_000, None),
        ("2026-12-11T12:00:00Z", "600000", None),
        ("2026-12-11T12:00:00Z", -1, None),
    ],
)
def test_a_task_is_kept_until_its_ttl_after_it_was_created(
    created_at: Any, ttl_ms: Any, expected: float | None
) -> None:
    assert retention_deadline(created_at, ttl_ms) == expected


# --- a conversational run ----------------------------------------------------------


@pytest.fixture
def conversational(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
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


def test_a_conversational_run_does_not_declare_api(
    as_a_job: None, conversational: None
) -> None:
    """It is not suspended in Orchestrator, so no delivery could ever wake it."""
    assert tasks_capability() == {"resumeTriggerTypes": ["Job"]}


async def test_a_conversational_run_polls_a_watchable_task(
    as_a_job: None, conversational: None
) -> None:
    call = WatchedCall([TaskWatch(WATCH_ID, 600.0)])

    result = await flow_graph(call).ainvoke({"result": None}, thread("chat"))

    assert "__interrupt__" not in result
    assert result["result"] == "the task's result"
    assert call.asked == []


async def test_a_task_that_never_ends_stops_being_watched(
    as_a_job: None, clock: MovableClock
) -> None:
    call = WatchedCall([TaskWatch(WATCH_ID, 600.0)])
    graph = flow_graph(call)

    state = await graph.ainvoke({"result": None}, thread("w9"))
    for _ in range(MAX_WATCHES_PER_CALL - 1):
        interrupt_id, _, timer = suspended_on(state)
        clock.reach(timer)
        state = await graph.ainvoke(woken(interrupt_id), thread("w9"))
    interrupt_id, _, timer = suspended_on(state)
    clock.reach(timer)
    final = await graph.ainvoke(woken(interrupt_id), thread("w9"))

    # After the last watch it is polled, within the ordinary budget.
    assert final["result"] == "the task's result"
    assert len(call.asked) == MAX_WATCHES_PER_CALL
    assert call.waits == [(None, True)]


async def test_a_wake_that_is_not_this_calls_own_costs_it_no_round(
    as_a_job: None, clock: MovableClock
) -> None:
    """Parallel calls must not spend each other's rounds.

    The runtime resumes a run by reading every interrupt's triggers, and a
    timer read is local and always answers, so any resume wakes every call
    that is suspended on a watch. Here the clock never reaches a timer, which
    is what that looks like from one call: woken, but not by its own suspend.
    """
    call = WatchedCall([TaskWatch(WATCH_ID, 600.0)])
    graph = flow_graph(call)

    state = await graph.ainvoke({"result": None}, thread("early"))
    for _ in range(MAX_WATCHES_PER_CALL + 4):
        interrupt_id, _, _ = suspended_on(state)
        state = await graph.ainvoke(woken(interrupt_id), thread("early"))

    # More wakes than the budget, and it is still watching: none of them was
    # this call's own suspend ending. Charged, it would have fallen back to
    # polling several rounds ago.
    assert state.get("result") is None
    assert call.waits == []


async def test_asks_that_keep_failing_stop_the_watching(
    as_a_job: None, clock: MovableClock
) -> None:
    """A server that never answers the ask is polled, not asked 48 times."""
    call = WatchedCall([WATCH_UNAVAILABLE])
    graph = flow_graph(call)

    state = await graph.ainvoke({"result": None}, thread("refused"))
    for _ in range(MAX_WATCH_ASK_FAILURES - 1):
        interrupts = state["__interrupt__"]
        timer = interrupts[0].value
        assert isinstance(timer, WaitUntil), "a failed ask sleeps on a timer alone"
        clock.reach(timer)
        state = await graph.ainvoke(woken(interrupts[0].id), thread("refused"))

    # The run of failures is over the limit, so the task is polled and the
    # answer reaches the caller instead of the run sleeping out its budget.
    assert state["result"] == "the task's result"
    assert len(call.asked) == MAX_WATCH_ASK_FAILURES
    assert call.waits == [(None, True)]


async def test_an_early_wake_on_the_last_watch_does_not_end_the_watching(
    as_a_job: None, clock: MovableClock
) -> None:
    """The budget is spent by this call's own suspends, not by anyone's resume.

    Checked on the way in, the exhaustion test would fire on the first wake
    after the last watch was armed -- including a sibling's resume, with that
    watch still running -- and send a working task to the foreground poller.
    """
    call = WatchedCall([TaskWatch(WATCH_ID, 600.0)])
    graph = flow_graph(call)

    # Spend the whole budget on wakes that really are this call's own.
    state = await graph.ainvoke({"result": None}, thread("last"))
    for _ in range(MAX_WATCHES_PER_CALL - 1):
        interrupt_id, _, timer = suspended_on(state)
        clock.reach(timer)
        state = await graph.ainvoke(woken(interrupt_id), thread("last"))

    # The last allowed watch is armed and still has its ten minutes to run.
    assert len(call.asked) == MAX_WATCHES_PER_CALL
    interrupt_id, _, _ = suspended_on(state)

    # A wake that is not its own: it keeps watching rather than polling.
    state = await graph.ainvoke(woken(interrupt_id), thread("last"))
    assert state.get("result") is None
    assert call.waits == []

    # And when that watch is finally due, the budget does end the watching.
    interrupt_id, _, timer = suspended_on(state)
    clock.reach(timer)
    final = await graph.ainvoke(woken(interrupt_id), thread("last"))
    assert final["result"] == "the task's result"
    assert call.waits == [(None, True)]


async def test_a_run_suspended_before_due_at_existed_can_be_resumed(
    as_a_job: None,
) -> None:
    """Steps checkpointed by an earlier build carry no ``due_at`` or ``early``.

    Indexing either on the way back raised ``KeyError`` before the next task
    read. A missing deadline is unknown, so the wake is charged, which is what
    those runs did when they were suspended.
    """
    legacy_keys = ("due_at", "early")

    def legacy_saved(payload: dict[str, Any]) -> Any:
        return _Saved({k: v for k, v in payload.items() if k not in legacy_keys})

    # Both saved shapes the loop resumes from: a watch, and a failed ask.
    call = WatchedCall(
        [TaskWatch(WATCH_ID, 600.0), WATCH_UNAVAILABLE, "the task's result"]
    )
    graph = flow_graph(call)

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(mcp_task_suspension, "_Saved", legacy_saved)

        state = await graph.ainvoke({"result": None}, thread("legacy"))
        for _ in range(2):
            interrupts = state["__interrupt__"]
            state = await graph.ainvoke(woken(interrupts[0].id), thread("legacy"))

    assert state["result"] == "the task's result"


async def test_a_call_that_cannot_ask_for_a_watch_is_polled(as_a_job: None) -> None:
    """A client that carries the call without ``watch``: a coded agent's, today."""

    class Unwatchable(WatchedCall):
        watch = None  # type: ignore[assignment]

    call = Unwatchable([])

    final = await flow_graph(call).ainvoke({"result": None}, thread("w10"))

    assert final["result"] == "the task's result"
    assert call.waits == [(None, False)]


# --- the request that asks for a watch ------------------------------------------


class RecordedSession:
    """A session that answers one ``tasks/get`` and keeps what was sent."""

    def __init__(self, answer: Any) -> None:
        self.answer = answer
        self.sent: list[dict[str, Any]] = []
        self.validated: list[str] = []

    async def send_request(self, request: Any, result_type: Any, **_: Any) -> Any:
        self.sent.append(
            request.model_dump(by_alias=True, mode="json", exclude_none=True)
        )
        if isinstance(self.answer, Exception):
            raise self.answer
        return result_type.model_validate(self.answer)

    async def validate_tool_result(self, tool_name: str, result: Any) -> None:
        self.validated.append(tool_name)


HANDLE = McpTaskHandle.model_validate({"taskId": "task-1", "status": "working"})


async def ask(session: RecordedSession) -> Any:
    return await watch_claimed_task(
        session,  # type: ignore[arg-type]
        "research",
        HANDLE,
        job_key=JOB_KEY,
        folder_key=FOLDER_KEY,
    )


async def test_the_ask_is_a_tasks_get_that_names_the_runs_own_job() -> None:
    session = RecordedSession(
        {
            "taskId": "task-1",
            "status": "working",
            "_meta": api_annotation(watch={"id": WATCH_ID, "expiresInMs": 600000}),
        }
    )

    watch = await ask(session)

    assert watch == TaskWatch(WATCH_ID, 600.0)
    assert session.sent == [
        {
            "method": "tasks/get",
            "params": {
                "taskId": "task-1",
                "_meta": {
                    "com.uipath/task": {
                        "watch": {"jobKey": JOB_KEY, "folderKey": FOLDER_KEY}
                    }
                },
            },
        }
    ]


async def test_a_working_task_with_no_watch_on_the_reply_answers_none() -> None:
    session = RecordedSession(
        {"taskId": "task-1", "status": "working", "_meta": api_annotation()}
    )

    assert await ask(session) is None


async def test_a_finished_task_answers_its_validated_result() -> None:
    session = RecordedSession(
        {
            "taskId": "task-1",
            "status": "completed",
            "result": {"content": [{"type": "text", "text": "done"}]},
        }
    )

    result = await ask(session)

    assert isinstance(result, CallToolResult)
    assert result.content == [TextContent(type="text", text="done")]
    assert session.validated == ["research"]


async def test_a_look_that_fails_for_now_is_not_the_server_declining() -> None:
    session = RecordedSession(MCPError(INTERNAL_ERROR, "bad gateway"))

    assert await ask(session) is WATCH_UNAVAILABLE


async def test_a_failed_task_is_raised_like_any_poll() -> None:
    session = RecordedSession(
        {"taskId": "task-1", "status": "failed", "statusMessage": "boom"}
    )

    with pytest.raises(MCPError):
        await ask(session)


# --- the interrupt, through the real trigger handler ----------------------------


async def test_the_suspend_becomes_a_timer_and_an_api_trigger() -> None:
    """Two sibling triggers, the timer first; the first to fire resumes the run."""
    from uipath.core.triggers import UiPathResumeTriggerType
    from uipath.platform.resume_triggers import UiPathResumeTriggerHandler

    from uipath_langchain.agent.tools.mcp import mcp_task_suspension as suspension

    wait = suspension._wait_on_watch(TaskWatch(WATCH_ID, 600.0))

    triggers = await UiPathResumeTriggerHandler().create_triggers(wait)

    timer, api = triggers
    assert api.trigger_type == UiPathResumeTriggerType.API
    # The runtime mints the inbox id; the request is what the server reads to
    # find this run's trigger, so the watch id has to be in it.
    assert api.api_resume is not None and api.api_resume.inbox_id
    assert api.api_resume.request == {"com.uipath/task": {"watchId": WATCH_ID}}
    assert timer.trigger_type == UiPathResumeTriggerType.TIMER
    assert timer.resume_time is not None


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


async def _resume_a_run_suspended_on_a_watch(
    monkeypatch: pytest.MonkeyPatch, inbox: Any
) -> tuple[dict[str, Any], _TriggerStorage, list[str]]:
    """Resume, as the runtime does with no input, a run suspended on a watch.

    ``inbox`` is Orchestrator's answer for the API trigger's inbox: the payload
    delivered to it, or the exception it raises when nothing was.
    """
    from types import SimpleNamespace

    from uipath.platform.resume_triggers import UiPathResumeTriggerHandler
    from uipath.runtime.resumable.runtime import UiPathResumableRuntime

    from uipath_langchain.agent.tools.mcp import mcp_task_suspension as suspension

    read: list[str] = []

    async def retrieve_api_payload_async(inbox_id: str) -> Any:
        read.append(inbox_id)
        if isinstance(inbox, Exception):
            raise inbox
        return inbox

    sdk = SimpleNamespace(
        jobs=SimpleNamespace(retrieve_api_payload_async=retrieve_api_payload_async)
    )
    monkeypatch.setattr("uipath.platform.resume_triggers._protocol.UiPath", lambda: sdk)

    handler = UiPathResumeTriggerHandler()
    triggers = await handler.create_triggers(
        suspension._wait_on_watch(TaskWatch(WATCH_ID, 600.0))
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
    resume = await runtime._restore_resume_input(None)
    assert resume is not None
    return resume, storage, read


async def test_a_timer_wake_resumes_the_run_though_nothing_was_delivered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The watch ended without delivering: the inbox is empty and its read fails."""
    resume, storage, read = await _resume_a_run_suspended_on_a_watch(
        monkeypatch, RuntimeError("404 PayloadNotDelivered")
    )

    assert list(resume) == ["interrupt-1"]
    assert read == []
    # Both siblings are gone: the next round suspends on triggers of its own.
    assert storage.triggers == []


async def test_a_watch_wake_resumes_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    resume, storage, _ = await _resume_a_run_suspended_on_a_watch(
        monkeypatch, {"com.uipath/task": {"watchId": WATCH_ID, "status": "completed"}}
    )

    assert list(resume) == ["interrupt-1"]
    assert storage.triggers == []


# --- a coded agent: call_mcp_tool over the platform SDK ---------------------------


class WatchingMcp:
    """The parts of ``McpService`` a coded call uses, with ``watch_task_async``."""

    def __init__(self, watched: Any) -> None:
        self.watched = watched
        self.declared: list[Any] = []
        self.asked: list[tuple[str, str]] = []

    async def call_tool_async(
        self, slug: str, tool: str, arguments: Any, **kwargs: Any
    ) -> Any:
        from uipath.platform.orchestrator.mcp_tasks import McpToolCallOutcome

        self.declared.append(kwargs.get("resume_trigger_types"))
        return McpToolCallOutcome(task=service_task("working", api_annotation()))

    async def watch_task_async(
        self, task: Any, *, job_key: str, folder_key: str
    ) -> Any:
        self.asked.append((job_key, folder_key))
        if isinstance(self.watched, Exception):
            raise self.watched
        return self.watched

    @staticmethod
    def poll_failure_is_transient(failure: Exception) -> bool:
        """What ``McpService.poll_failure_is_transient`` answers.

        Spelled out here because the suite resolves the published SDK, which
        does not have the method yet; the rule itself is covered by the SDK's
        own tests. A transport error, a 5xx and a JSON-RPC internal error are
        mishaps; every other answer is the server's.
        """
        import httpx

        if isinstance(failure, httpx.TransportError):
            return True
        status = getattr(failure, "status_code", None)
        if getattr(failure, "code", None) == -32603:
            return True
        return status is not None and (status in (408, 429) or 500 <= status < 600)

    async def wait_for_task_async(
        self, task: Any, *, timeout: float | None = None
    ) -> Any:
        return {"content": [{"type": "text", "text": "done"}]}


def service_task(status: str, meta: Any = None) -> Any:
    from uipath.platform.orchestrator.mcp_tasks import McpTask

    payload: dict[str, Any] = {"taskId": "task-1", "status": status}
    if meta is not None:
        payload["_meta"] = meta
    task = McpTask.model_validate(payload)
    task.server_url = "https://agenthub.test/mcp"
    return task


def service_call(mcp: Any) -> Any:
    from types import SimpleNamespace

    from uipath_langchain.agent.tools.mcp.mcp_service_call import _ServiceTaskCall

    return _ServiceTaskCall(SimpleNamespace(mcp=mcp), "remote", "research", {}, None)


async def test_a_coded_call_declares_api_and_asks_for_a_watch(as_a_job: None) -> None:
    mcp = WatchingMcp(
        service_task(
            "working", api_annotation(watch={"id": WATCH_ID, "expiresInMs": 600000})
        )
    )
    call = service_call(mcp)

    submission = await call.submit()
    assert mcp.declared == [["Job", "Api"]]
    assert call.watch_terms(submission.handle) == TaskWatchTerms(60.0)

    watch = await call.watch(submission.handle, job_key=JOB_KEY, folder_key=FOLDER_KEY)

    assert watch == TaskWatch(WATCH_ID, 600.0)
    assert mcp.asked == [(JOB_KEY, FOLDER_KEY)]


async def test_a_coded_call_that_finds_the_task_ended_returns_its_result(
    as_a_job: None,
) -> None:
    call = service_call(WatchingMcp(service_task("completed")))
    handle = service_task("working", api_annotation())

    result = await call.watch(handle, job_key=JOB_KEY, folder_key=FOLDER_KEY)

    assert result == {"content": [{"type": "text", "text": "done"}]}


async def test_a_coded_call_whose_ask_fails_is_not_the_server_declining(
    as_a_job: None,
) -> None:
    import httpx

    call = service_call(WatchingMcp(httpx.ConnectError("no route")))
    handle = service_task("working", api_annotation())

    answer = await call.watch(handle, job_key=JOB_KEY, folder_key=FOLDER_KEY)

    assert answer is WATCH_UNAVAILABLE


async def test_a_coded_call_whose_ask_is_refused_raises_rather_than_retrying(
    as_a_job: None,
) -> None:
    """An unknown or expired task is an answer, not a mishap.

    Reading it as a mishap would sleep and ask again once a minute for the
    whole watch budget before the failure surfaced on a poll.
    """
    from uipath.platform.orchestrator.mcp_tasks import McpToolCallError

    refusal = McpToolCallError(-32602, "unknown task", status_code=404)
    call = service_call(WatchingMcp(refusal))
    handle = service_task("working", api_annotation())

    with pytest.raises(McpToolCallError) as raised:
        await call.watch(handle, job_key=JOB_KEY, folder_key=FOLDER_KEY)

    assert raised.value is refusal


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(
            lambda: __import__("httpx").ConnectError("no route"), id="transport"
        ),
        pytest.param(
            lambda: __import__(
                "uipath.platform.orchestrator.mcp_tasks", fromlist=["McpToolCallError"]
            ).McpToolCallError(-32603, "internal", status_code=200),
            id="jsonrpc-internal",
        ),
        pytest.param(
            lambda: __import__(
                "uipath.platform.orchestrator.mcp_tasks", fromlist=["McpToolCallError"]
            ).McpToolCallError(-32000, "bad gateway", status_code=502),
            id="gateway",
        ),
    ],
)
async def test_a_coded_call_whose_ask_hits_a_mishap_asks_again(
    as_a_job: None, failure: Any
) -> None:
    call = service_call(WatchingMcp(failure()))
    handle = service_task("working", api_annotation())

    assert (
        await call.watch(handle, job_key=JOB_KEY, folder_key=FOLDER_KEY)
        is WATCH_UNAVAILABLE
    )


async def test_an_sdk_without_the_classification_cannot_watch(as_a_job: None) -> None:
    """Asking without it would read a refusal as a mishap to re-ask after.

    An SDK that has ``watch_task_async`` but not the classification is not one
    this adapter asks for a watch; both arrive with UiPath/uipath-python#2032.
    """

    class HalfAnSdk:
        """``watch_task_async`` without ``poll_failure_is_transient``."""

        async def watch_task_async(
            self, task: Any, *, job_key: str, folder_key: str
        ) -> Any:
            raise AssertionError("must not be asked")

    call = service_call(HalfAnSdk())

    assert call.watch_terms(service_task("working", api_annotation())) is None


def test_a_coded_calls_task_is_kept_until_its_ttl_after_it_was_created() -> None:
    call = service_call(WatchingMcp(None))
    handle = service_task("working", api_annotation())
    handle.created_at = "2026-12-11T12:00:00Z"
    handle.ttl_ms = 600_000

    assert call.retention_ends_at(handle) == pytest.approx(
        datetime(2026, 12, 11, 12, 10, tzinfo=timezone.utc).timestamp()
    )


async def test_a_coded_call_without_the_opt_in_declares_nothing_new() -> None:
    mcp = WatchingMcp(None)

    await service_call(mcp).submit()

    # The SDK's own default declaration, untouched.
    assert mcp.declared == [None]


async def test_with_an_sdk_that_cannot_watch_a_coded_call_is_polled(
    as_a_job: None,
) -> None:
    """An SDK without the watch API: no ``watch_task_async``."""

    class OlderMcp:
        def __init__(self) -> None:
            self.kwargs: list[dict[str, Any]] = []

        async def call_tool_async(
            self, slug: str, tool: str, arguments: Any, **kwargs: Any
        ) -> Any:
            from uipath.platform.orchestrator.mcp_tasks import McpToolCallOutcome

            self.kwargs.append(kwargs)
            return McpToolCallOutcome(task=service_task("working", api_annotation()))

    mcp = OlderMcp()
    call = service_call(mcp)

    submission = await call.submit()

    # No keyword the older SDK does not take, and no watch terms: polled.
    assert mcp.kwargs == [{"folder_path": None}]
    assert call.watch_terms(submission.handle) is None
