"""Suspend the run while a long MCP task finishes (``com.uipath/tasks``).

``com.uipath/tasks`` is the UiPath name of the MCP Tasks protocol: same
``resultType: "task"``, same ``tasks/get``. A UiPath MCP server that serves it
also says, on the task, which Orchestrator job is behind it. A caller that is
itself an Orchestrator job can then stop holding compute while that job runs:
it suspends on a Job-type resume trigger and is started again when the job
ends. Polling (``mcp_tasks.py``) keeps the run awake for the whole wait;
this module is what lets it sleep.

Suspending is not free -- a resume starts the runtime again, and the trigger
can take minutes to fire -- so it is not done at once. The task is polled for
``minPollingTimeBeforeSuspension`` first, and the run suspends only if it is
still working after that. A call that finishes inside that time never costs a
suspend. How long that is comes, in this order, from the caller's own setting
(the ``McpTasksMinPollingTimeBeforeSuspensionSeconds`` flag), from the server
(``suspendAfterMs`` on the job annotation), or from the default of a minute
(:func:`polling_time_before_suspension`).

How a suspended call survives the resume. On resume the tool node runs again
from its first line, so every step that must not happen twice is a
``@durable_interrupt`` step, whose saved value is returned instead of running
its body:

1. ``submit`` sends ``tools/call`` once. For a task it saves the task handle
   -- the task id, the poll interval, the job annotation and when the call
   was sent. That is everything needed to go on polling ``tasks/get`` after a
   resume, in a new process, on a new connection.
2. ``park``, only for a task that names a job, polls the task for whatever is
   left of the polling time and, if it is still working, returns the
   ``WaitJobRaw`` that suspends the run on the job. The polling is inside the
   step so that a resumed run does not do it again.
3. ``collect`` polls the task to its end: after the resume, or from the start
   for a task that names no job.

Whichever step ends the call saves the result with it (``save_results``), so
that a coded node which suspends later on something else gets it back on the
replay: the call is not sent again and the task is not polled again, which
matters once the server no longer keeps it. A tool node runs one call and
nothing after it, so it saves only the handle.

After the resume the task is read with ``tasks/get`` like any other poll, so
the result still comes through the server and its guardrail screening. The
resume trigger only says *when* to look; it is never the source of the result.

The steps run in that order on every pass, which keeps their indexes in
step with LangGraph's interrupt counter. Which of them run is decided by what
``submit`` and ``park`` saved, so a replay takes the same path as the first
pass. The kill switch does not change the path of a call that is
already under way: a call being replayed stays on these steps
(:func:`durable_call_in_play`), and the switch only stops ``park`` from
starting a new suspend.

One limit, from ``@durable_interrupt`` itself: its steps are counted from the
start of the node, and LangGraph's own ``interrupt()`` is not part of that
count. A node that calls ``interrupt()`` *before* a call made here cannot
resume it. In a coded agent, make the call first or give the interrupt its own
node.
"""

import logging
import math
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Generic, Mapping, Protocol, TypeVar

import anyio
from langgraph._internal._constants import CONFIG_KEY_SCRATCHPAD
from langgraph.config import get_config
from uipath.core.feature_flags import FeatureFlags
from uipath.platform.common import UiPathConfig, WaitJobRaw, WaitUntil
from uipath.platform.orchestrator.job import Job
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain._utils.durable_interrupt import (
    SkipInterruptValue,
    durable_interrupt,
)
from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)

logger: logging.Logger = logging.getLogger(__name__)

UIPATH_TASKS_EXTENSION_ID = "com.uipath/tasks"

#: The ``_meta`` key on a task that names the Orchestrator job behind it.
UIPATH_TASK_META_KEY = "com.uipath/task"

#: The version of that annotation read here.
UIPATH_TASK_ANNOTATION_VERSION = 1

#: The resume-trigger kind a run can suspend on here. The server may name other
#: kinds later; a task annotated with one of those is polled.
JOB_TRIGGER_TYPE = "Job"

#: The resume-trigger kind for a task the server does not run itself: a Remote
#: MCP server's own task. There is no Orchestrator job to wait on, so the run
#: suspends on an API trigger, which AgentHub fires when the task has ended.
API_TRIGGER_TYPE = "Api"

#: Under ``com.uipath/task``: on a ``tasks/get`` request, the ask that the
#: server watch the task for this run's job; on the reply, the watch it started.
WATCH_KEY = "watch"

#: Under ``com.uipath/task`` in the API trigger's request: the watch the run is
#: suspended on. The server delivers only to a trigger that carries it.
WATCH_ID_KEY = "watchId"

#: The ``com.uipath/tasks`` declaration: the trigger kinds this client handles.
#: A server names a job only to a client whose list includes ``Job``.
UIPATH_TASKS_CAPABILITY: dict[str, Any] = {"resumeTriggerTypes": [JOB_TRIGGER_TYPE]}

#: Opt-in; set it to ``true`` to also suspend on a Remote server's task.
API_SUSPENSION_FLAG = "EnableMcpTasksApiSuspension"

#: How many times one call suspends on a watch. A watch ends when the
#: credentials it runs on would, so a long task takes several; this bounds a
#: task that never ends. After the last one the task is polled like any other.
MAX_WATCHES_PER_CALL = 48

#: The longest one suspend on a watch lasts, in seconds. The lifetime is the
#: server's word, read off a reply; this bounds the timer set from it, so a
#: reply cannot park the run for longer than a day. A watch said to run longer
#: is taken for this long: the run wakes, reads the task and asks again.
MAX_WATCH_SECONDS = 24 * 60 * 60.0

#: How long before the server drops a task the run must be awake again, in
#: seconds. The timer of a suspend on a watch is set no later than this far
#: ahead of the task's retention deadline (``createdAt`` + ``ttlMs``), so that
#: a watch which fails to deliver never wakes the run to a task that is gone.
RETENTION_HEADROOM_SECONDS = 60.0

#: A suspend shorter than this is not worth making; the task is polled instead.
MIN_WATCH_SUSPEND_SECONDS = 30.0

#: How long the run sleeps, suspended on a timer alone, after an ask for a
#: watch that failed to get an answer, before it asks again. Capped by the
#: task's retention deadline the same way a suspend on a watch is, and the
#: task is polled instead when what is left is too short to sleep on.
WATCH_RETRY_SECONDS = 60.0

#: How many asks in a row may fail to get a watch before the task is polled
#: instead. Without it a server that always refuses this one request keeps the
#: run suspending and resuming for ``MAX_WATCHES_PER_CALL`` rounds -- about
#: three quarters of an hour at ``WATCH_RETRY_SECONDS`` -- before the failure
#: shows anywhere. The poll loop gives up after the same number in a row
#: (``MAX_POLL_FAILURES``), so the two paths give up alike.
MAX_WATCH_ASK_FAILURES = 5

#: How far before its own due time a wake still counts as that suspend ending,
#: in seconds. Absorbs the gap between setting a timer and the clock being read
#: on the way back, and any small difference between the two machines' clocks.
EARLY_WAKE_SLACK_SECONDS = 5.0

#: A ceiling on turns of the watch loop, counted or not, so that wakes which
#: cost no round can never spin it forever. Only reached if nearly every wake
#: is an early one; the real bound is ``MAX_WATCHES_PER_CALL``.
MAX_WATCH_LOOP_TURNS = MAX_WATCHES_PER_CALL * 8

#: Kill switch; set it to ``true`` to keep polling and never suspend.
SUSPENSION_KILL_SWITCH = "DisableMcpTasksSuspension"

#: ``minPollingTimeBeforeSuspension``, in seconds.
MIN_POLLING_TIME_FLAG = "McpTasksMinPollingTimeBeforeSuspensionSeconds"

# A suspend costs a runtime start on the way back and waits on a trigger that
# is not instant, so it only pays for a job that runs for a while. There is
# nothing to tell a long job from a short one but time: a task still working
# after this long is taken to be a long one. The same minute the long-running
# A2A call polls for before it suspends.
DEFAULT_MIN_POLLING_TIME_BEFORE_SUSPENSION = 60.0

_PAYLOAD_KEY = "__mcp_task_suspension__"

ResultT = TypeVar("ResultT")
HandleT = TypeVar("HandleT")


class PollWindowElapsed(Exception):
    """A bounded wait on a task ended with the task still working."""


@dataclass(frozen=True)
class SuspensionSettings:
    """When a task call suspends the run.

    Attributes:
        min_polling_time_before_suspension: Seconds. How long a task is polled
            before the run suspends on its job. Zero suspends without polling.
            ``None`` leaves it to the server, and to the default when the
            server names none (:func:`polling_time_before_suspension`).
    """

    min_polling_time_before_suspension: float | None = None


@dataclass(frozen=True)
class TaskJob:
    """The Orchestrator job behind a task, from its ``com.uipath/task`` annotation.

    Attributes:
        job_key: The job to suspend on.
        folder_key: The folder the job runs in. The resume reads the job
            there, so a job named without one is not suspended on.
        suspend_after: Seconds. How long the server suggests polling the task
            before suspending (``suspendAfterMs``), or ``None`` when it sent
            none, or one that cannot be used.
    """

    job_key: str
    folder_key: str
    suspend_after: float | None = None


@dataclass(frozen=True)
class TaskWatchTerms:
    """That a task can be suspended on through a watch, from its annotation.

    Attributes:
        suspend_after: Seconds. How long the server suggests polling the task
            before suspending (``suspendAfterMs``), or ``None``.
    """

    suspend_after: float | None = None


@dataclass(frozen=True)
class TaskWatch:
    """A watch the server started on a task, from a ``tasks/get`` reply.

    Attributes:
        watch_id: Names the watch. The run suspends with it, and the server
            wakes only a run that did.
        expires_in: Seconds. How long the watch runs. The run wakes itself
            then, whether or not the server has woken it.
    """

    watch_id: str
    expires_in: float


class _WatchUnavailable:
    """An ask for a watch that got no answer: neither a watch nor a refusal."""

    def __repr__(self) -> str:
        return "WATCH_UNAVAILABLE"


#: What ``TaskCall.watch`` returns when the request itself failed in a way a
#: later one may not (a network error, a timeout, a server error). It is not
#: ``None``: the server did not decline, so the run asks again later instead
#: of giving up on watches for the rest of the call.
WATCH_UNAVAILABLE = _WatchUnavailable()


def retention_deadline(created_at: Any, ttl_ms: Any) -> float | None:
    """Until when the server keeps a task, as epoch seconds.

    ``createdAt`` + ``ttlMs`` of the task. ``None`` when either is missing or
    not what is expected, or when the task is kept without limit (``ttlMs``
    null): there is then no deadline to respect.
    """
    ttl = _as_seconds(ttl_ms)
    if ttl is None or not isinstance(created_at, str):
        return None
    try:
        created = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    except ValueError:
        return None
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    return created.timestamp() + ttl


def _as_seconds(milliseconds: Any) -> float | None:
    """A whole, non-negative number of milliseconds as seconds, else ``None``.

    The same rule as ``McpTaskJob.suspend_after_ms`` in uipath-platform.
    """
    if isinstance(milliseconds, bool) or not isinstance(milliseconds, (int, float)):
        return None
    # An int is whole and finite whatever its size; only a float needs asking.
    if isinstance(milliseconds, float) and not milliseconds.is_integer():
        return None
    if milliseconds < 0:
        return None
    try:
        return milliseconds / 1000
    except OverflowError:
        # A JSON integer too large for a float: longer than any bound applied
        # to it afterwards, which is all that needs to be known about it.
        return math.inf


def _as_key(value: Any) -> str | None:
    """``value`` as a GUID string, or ``None`` when it is not one."""
    if not isinstance(value, str):
        return None
    try:
        return str(uuid.UUID(value))
    except ValueError:
        return None


def task_job(meta: Any) -> TaskJob | None:
    """Read the job annotation off a task's ``_meta``.

    The annotation comes from the server and ends up in a resume trigger and an
    Orchestrator request, so anything that is not exactly what is expected
    yields ``None``: a missing or malformed annotation costs the suspend, and
    the task is polled instead. It never fails the call. The same goes for an
    annotation at another version, or one that names a trigger other than a
    Job one.
    """
    # TODO: read this through ``McpTask.job`` once the uipath-platform floor is
    # 0.3.19, which parses the same annotation and applies the same version
    # and trigger-kind rule. Two things then stay here:
    # the folder is required (``McpTask.job`` names a job without one, which is
    # right for a reader but not for a caller about to suspend on it), and the
    # polling time is bounded (``polling_time_before_suspension``).
    if not isinstance(meta, Mapping):
        return None
    annotation = meta.get(UIPATH_TASK_META_KEY)
    if not isinstance(annotation, Mapping):
        return None

    # Read only at the version known here, and only when the trigger named is
    # a Job one. Anything else is a kind of resume not implemented here, so
    # the task is polled rather than suspended on by a guess.
    version = annotation.get("version")
    if type(version) is not int or version != UIPATH_TASK_ANNOTATION_VERSION:
        return None
    trigger = annotation.get("resumeTrigger")
    if (
        not isinstance(trigger, Mapping)
        or trigger.get("triggerType") != JOB_TRIGGER_TYPE
    ):
        return None

    job_key = _as_key(annotation.get("jobKey"))
    # Without the folder the resume would look for the job in the run's own
    # folder, and fault the run when it is somewhere else.
    folder_key = _as_key(annotation.get("folderKey"))
    if job_key is None or folder_key is None:
        return None

    # Only a hint: one that cannot be used is dropped and the job kept.
    return TaskJob(job_key, folder_key, _as_seconds(annotation.get("suspendAfterMs")))


def _annotation(meta: Any, trigger_type: str) -> Mapping[str, Any] | None:
    """The ``com.uipath/task`` annotation, if it is one this client reads."""
    if not isinstance(meta, Mapping):
        return None
    annotation = meta.get(UIPATH_TASK_META_KEY)
    if not isinstance(annotation, Mapping):
        return None
    version = annotation.get("version")
    if type(version) is not int or version != UIPATH_TASK_ANNOTATION_VERSION:
        return None
    trigger = annotation.get("resumeTrigger")
    if not isinstance(trigger, Mapping) or trigger.get("triggerType") != trigger_type:
        return None
    return annotation


def task_watch_terms(meta: Any) -> TaskWatchTerms | None:
    """Read an ``Api`` annotation off a task's ``_meta``.

    The same rule as :func:`task_job`: anything that is not exactly what is
    expected yields ``None``, and the task is polled.
    """
    annotation = _annotation(meta, API_TRIGGER_TYPE)
    if annotation is None:
        return None
    return TaskWatchTerms(_as_seconds(annotation.get("suspendAfterMs")))


def task_watch(meta: Any) -> TaskWatch | None:
    """Read the watch the server started off a ``tasks/get`` reply's ``_meta``.

    ``None`` when the reply names none, or one that cannot be used: an id that
    is not a GUID, or a lifetime that is not a positive number. The run then
    keeps polling; it never suspends on a watch it cannot name or time. A
    lifetime longer than :data:`MAX_WATCH_SECONDS` is read as that long.
    """
    annotation = _annotation(meta, API_TRIGGER_TYPE)
    if annotation is None:
        return None
    watch = annotation.get(WATCH_KEY)
    if not isinstance(watch, Mapping):
        return None
    watch_id = _as_key(watch.get("id"))
    expires_in = _as_seconds(watch.get("expiresInMs"))
    if watch_id is None or expires_in is None or not expires_in > 0:
        return None
    return TaskWatch(watch_id, min(expires_in, MAX_WATCH_SECONDS))


def watch_request(job_key: str, folder_key: str) -> dict[str, Any]:
    """The ``_meta`` of a ``tasks/get`` that asks the server for a watch."""
    return {
        UIPATH_TASK_META_KEY: {
            WATCH_KEY: {"jobKey": job_key, "folderKey": folder_key},
        }
    }


def api_suspension_enabled() -> bool:
    """Whether a run may suspend on a Remote server's task (default: no).

    Set the ``EnableMcpTasksApiSuspension`` flag to ``true`` -- programmatically
    or via ``UIPATH_FEATURE_EnableMcpTasksApiSuspension``. It only has an
    effect where suspension itself is on (:func:`suspension_enabled`).
    """
    return suspension_enabled() and FeatureFlags.is_flag_enabled(
        API_SUSPENSION_FLAG, default=False
    )


def tasks_capability() -> dict[str, Any]:
    """The ``com.uipath/tasks`` declaration for this run.

    ``Api`` is listed only when the run could act on it, so a server never
    holds a reply to annotate it for a caller that would not suspend.
    """
    kinds = [JOB_TRIGGER_TYPE]
    if api_suspension_enabled() and own_job() is not None:
        kinds.append(API_TRIGGER_TYPE)
    return {"resumeTriggerTypes": kinds}


def is_conversational_run() -> bool:
    """Whether this run is a conversational one (its config names a conversation)."""
    return getattr(UiPathConfig, "conversation_id", None) is not None


def own_job() -> tuple[str, str] | None:
    """This run's own Orchestrator job and its folder, as GUID strings.

    The server wakes this job, in this folder. ``None`` outside a job (a local
    run), where there is nothing to wake and so nothing to suspend. ``None``
    in a conversational run as well: it is not suspended in Orchestrator (its
    runtime holds an API trigger open as a tool call waiting on the user), so a
    delivery to the trigger would never reach it.
    """
    if is_conversational_run():
        return None
    job_key = _as_key(UiPathConfig.job_key)
    folder_key = _as_key(UiPathConfig.folder_key)
    if job_key is None or folder_key is None:
        return None
    return job_key, folder_key


def suspension_enabled() -> bool:
    """Whether a task call may suspend the run (default: yes).

    Set the ``DisableMcpTasksSuspension`` flag to ``true`` -- programmatically
    or via ``UIPATH_FEATURE_DisableMcpTasksSuspension`` -- to keep every task
    polled. Whether a task can be suspended on at all is the server's call: a
    server that does not serve ``com.uipath/tasks`` never names a job.
    """
    return not FeatureFlags.is_flag_enabled(SUSPENSION_KILL_SWITCH, default=False)


def _seconds_flag(name: str) -> float | None:
    """A duration flag in seconds, or ``None`` when unset or unusable."""
    value = FeatureFlags.get_flag(name)
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        logger.warning(f"Ignoring unparseable {name}={value!r}")
        return None
    # Zero is a real setting here ("suspend at once"); a negative one is not.
    return parsed if math.isfinite(parsed) and parsed >= 0 else None


def suspension_settings() -> SuspensionSettings:
    """The caller's own settings, from their flag; unset where it has none."""
    return SuspensionSettings(
        min_polling_time_before_suspension=_seconds_flag(MIN_POLLING_TIME_FLAG),
    )


def polling_time_before_suspension(
    settings: SuspensionSettings, job: TaskJob | TaskWatchTerms
) -> float:
    """How long to poll a task, in seconds, before suspending on it.

    The caller's own setting comes first, so that one run can be tuned without
    the server. Then the server's suggestion for this task, which it knows
    best. Then the default.

    The server's value is bounded by the poll budget: that is as long as a
    call is polled when it cannot suspend at all, so nothing the server sends
    can keep a run awake longer than it would have been without this module.
    """
    if settings.min_polling_time_before_suspension is not None:
        return settings.min_polling_time_before_suspension
    if job.suspend_after is not None:
        # Imported here: ``mcp_tasks`` imports this module.
        from .mcp_tasks import task_poll_budget_seconds

        return min(job.suspend_after, task_poll_budget_seconds())
    return DEFAULT_MIN_POLLING_TIME_BEFORE_SUSPENSION


def _scratchpad() -> Any:
    try:
        configurable = get_config().get("configurable") or {}
    except RuntimeError:
        return None
    return configurable.get(CONFIG_KEY_SCRATCHPAD)


def can_suspend() -> bool:
    """Whether this call runs inside a graph node that can raise an interrupt."""
    return _scratchpad() is not None


def durable_call_in_play() -> bool:
    """Whether a call made now has to go through :func:`call_with_suspension`.

    It does where the run can suspend and suspension is on. It also does, with
    suspension switched off, when the node is being replayed with saved step
    values: one of them may be this call's, sent before the switch was thrown.
    Taking the plain path then would send ``tools/call`` a second time for
    work that is already running. On the durable path the saved task is read
    back instead, and the switch only keeps a new suspend from starting.
    """
    scratchpad = _scratchpad()
    if scratchpad is None:
        return False
    return suspension_enabled() or bool(getattr(scratchpad, "resume", None))


@dataclass(frozen=True)
class Submission(Generic[ResultT, HandleT]):
    """What sending the call produced: a result at once, or a task handle."""

    result: ResultT | None = None
    handle: HandleT | None = None


class TaskCall(Protocol[ResultT, HandleT]):
    """One tool call, as the suspend flow drives it.

    The flow is the same whichever client carries the call -- the agent tool
    layer's MCP session or the platform SDK's stateless ``McpService`` -- so
    the client is behind this protocol.
    """

    async def submit(self) -> Submission[ResultT, HandleT]:
        """Send ``tools/call``. Runs once per call, never on a replay."""

    async def wait(
        self, handle: HandleT, *, seconds: float | None, poll_first: bool
    ) -> ResultT:
        """Poll the task to its end.

        Args:
            handle: The task.
            seconds: How long to poll, or ``None`` for the client's own bound.
            poll_first: Ask for the task before the first sleep.

        Raises:
            PollWindowElapsed: ``seconds`` passed with the task still working.
        """

    async def peek(self, handle: HandleT) -> ResultT | None:
        """Ask for the task once: its result, or ``None`` while it works."""

    def dump_handle(self, handle: HandleT) -> dict[str, Any]:
        """The handle as plain JSON, to be saved in the checkpoint."""

    def load_handle(self, saved: dict[str, Any]) -> HandleT:
        """The handle back from what ``dump_handle`` saved."""

    def dump_result(self, result: ResultT) -> Any:
        """A result as plain JSON, to be saved in the checkpoint."""

    def load_result(self, saved: Any) -> ResultT:
        """The result back from what ``dump_result`` saved."""

    def job(self, handle: HandleT) -> TaskJob | None:
        """The job behind the task, when the server named one."""

    # Optional, for a client that can suspend on a Remote server's task:
    #
    #   def watch_terms(self, handle) -> TaskWatchTerms | None
    #       That the task can be watched, from its annotation.
    #   async def watch(self, handle, *, job_key, folder_key) -> ResultT | TaskWatch | None
    #       One ``tasks/get`` that asks for a watch: the task's result when it
    #       has ended, the watch the server started, ``None`` when it is still
    #       working and the server started none, or ``WATCH_UNAVAILABLE`` when
    #       the request itself failed in a way a later one may not.
    #   def retention_ends_at(self, handle) -> float | None
    #       Until when the server keeps the task (see ``retention_deadline``).
    #
    # A call without them is never suspended on a watch.


def _safe_suspend_seconds(call: Any, handle: Any, expires_in: float) -> float | None:
    """How long the run may stay suspended on a watch, or ``None`` for not at all.

    No longer than the watch runs, and not past the task's retention deadline
    less a headroom: the timer is what wakes the run when the watch does not,
    and a run woken after the server dropped the task has nothing to read.
    """
    seconds = min(expires_in, MAX_WATCH_SECONDS)
    ends_at = getattr(call, "retention_ends_at", None)
    deadline = ends_at(handle) if ends_at is not None else None
    if deadline is not None:
        seconds = min(seconds, deadline - time.time() - RETENTION_HEADROOM_SECONDS)
    return seconds if seconds >= MIN_WATCH_SUSPEND_SECONDS else None


def _watch_terms_of(call: Any, handle: Any) -> TaskWatchTerms | None:
    """The call's watch terms, for a client that can ask for a watch."""
    if getattr(call, "watch", None) is None:
        return None
    read_terms = getattr(call, "watch_terms", None)
    return read_terms(handle) if read_terms is not None else None


@dataclass
class _Saved(SkipInterruptValue):
    """A step value kept in the checkpoint instead of suspending the run."""

    payload: dict[str, Any]

    @property
    def resume_value(self) -> dict[str, Any]:
        return {_PAYLOAD_KEY: self.payload}


def _read_payload(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict) and isinstance(value.get(_PAYLOAD_KEY), dict):
        return value[_PAYLOAD_KEY]
    return None


def _saved_due_at(found: dict[str, Any]) -> float | None:
    """When the suspend a saved ``look`` armed is due, if that step recorded it.

    Steps checkpointed before the field existed carry no ``due_at``. A missing
    deadline is *unknown*, not "already due": read as ``None`` it makes the
    next wake count as that suspend ending, which is what those runs did
    before the field was added. Indexing it instead would raise ``KeyError``
    on the way back into a run suspended under an earlier build.
    """
    due = found.get("due_at")
    try:
        return None if due is None else float(due)
    except (TypeError, ValueError):
        return None


def _wait_on_job(job: TaskJob) -> WaitJobRaw:
    """The interrupt that suspends the run until ``job`` ends.

    ``WaitJobRaw`` rather than ``WaitJob``: on resume the plain one reads the
    job's output and faults the run when the job did not succeed. Neither is
    wanted here -- the result is read with ``tasks/get``, which also reports a
    faulted or stopped job the way the tool layer expects -- so the resume only
    has to say the job has ended.
    """
    return WaitJobRaw(
        job=Job(key=job.job_key, folder_key=job.folder_key, id=0),
        process_folder_key=job.folder_key,
    )


def _wait_on_watch(watch: TaskWatch) -> list[Any]:
    """The interrupt that suspends the run until the server's watch wakes it.

    Two triggers, and the first to fire resumes the run. The API trigger's
    request carries the watch id, which is how the server finds this run's
    trigger among a job's. The timer is set to when the watch ends: a watch
    that could not deliver, or whose credentials ran out, never strands the
    run. Either way the run then reads the task itself.

    The timer comes first because of how the run is resumed: the runtime reads
    the triggers in this order and takes the first that answers. Reading the
    timer is local and always answers. Reading an API trigger nobody delivered
    to is an error from Orchestrator, which would fail the resume in exactly
    the case the timer is there for.
    """
    # Bounded here as well as where a reply is read, so that no caller can set
    # a timer that is years away or past what a date can hold.
    seconds = min(watch.expires_in, MAX_WATCH_SECONDS)
    return [
        WaitUntil(resume_time=datetime.now(timezone.utc) + timedelta(seconds=seconds)),
        {UIPATH_TASK_META_KEY: {WATCH_ID_KEY: watch.watch_id}},
    ]


async def call_with_suspension(
    call: TaskCall[ResultT, HandleT],
    *,
    tool_name: str,
    settings: SuspensionSettings | None = None,
    save_results: bool = True,
) -> ResultT:
    """Run one tool call, suspending the run while its task is long.

    Must run inside a graph node (see :func:`can_suspend`). A call the server
    answers at once and a task with no job named behave exactly as a polled
    call does.

    Args:
        call: The call and the client that carries it.
        tool_name: The tool, for log lines.
        settings: When to suspend; read from its flag when omitted.
        save_results: Save each result with the step that produced it, so that
            a node which suspends *later*, on something else, gets it back on
            the replay without the call being sent or the task polled again.
            A coded node needs that. A tool node runs one call and nothing
            after it, so it passes ``False`` and keeps results -- which can be
            large -- out of the checkpoint; only the task handle is saved.

    Returns:
        The tool's result.
    """
    settings = settings or suspension_settings()

    # Results of this pass that are not saved with their step (``save_results``).
    kept: list[ResultT] = []

    def finished(result: ResultT) -> _Saved:
        if save_results:
            return _Saved({"kind": "finished", "result": call.dump_result(result)})
        kept.append(result)
        return _Saved({"kind": "finished"})

    def not_resumable() -> AgentRuntimeError:
        # A step value that is not this call's, or a result that was not saved
        # with its step. Sending the call again here could run the tool twice,
        # so the call fails instead.
        return AgentRuntimeError(
            code=AgentRuntimeErrorCode.STATE_ERROR,
            title=f"MCP tool '{tool_name}' could not be resumed",
            detail=(
                f"The saved state of the call to MCP tool '{tool_name}' could not "
                "be read back on resume. This happens when the node calls "
                "interrupt() before the tool call; make the tool call first, or "
                "move the interrupt to a node of its own."
            ),
            category=UiPathErrorCategory.SYSTEM,
        )

    def result_of(step_value: Any) -> ResultT:
        payload = _read_payload(step_value)
        if payload is None or payload.get("kind") != "finished":
            raise not_resumable()
        if "result" in payload:
            return call.load_result(payload["result"])
        if kept:
            return kept[-1]
        raise not_resumable()

    @durable_interrupt
    async def submit() -> _Saved:
        # The polling time runs from when the call was sent, so the time the
        # server took to answer with a task counts towards it.
        submitted_at = time.time()
        submission = await call.submit()
        if submission.handle is None:
            return finished(submission.result)  # type: ignore[arg-type]
        return _Saved(
            {
                "kind": "task",
                "handle": call.dump_handle(submission.handle),
                "submitted_at": submitted_at,
            }
        )

    sent = await submit()
    submitted = _read_payload(sent)
    if submitted is None or submitted.get("kind") != "task":
        return result_of(sent)

    handle = call.load_handle(submitted["handle"])
    job = call.job(handle)
    resumed = False

    if job is not None:
        polling_ends_at = float(
            submitted["submitted_at"]
        ) + polling_time_before_suspension(settings, job)

        @durable_interrupt
        async def park() -> _Saved | WaitJobRaw:
            # Everything that comes before a suspend is part of this step, so a
            # replay after the resume skips it along with the suspend itself.
            if not suspension_enabled():
                # Switched off since the call was sent: no new suspend is
                # started, and the task is polled to its end.
                return finished(await call.wait(handle, seconds=None, poll_first=False))

            # The polling time runs from when the call was sent.
            remaining = polling_ends_at - time.time()
            if remaining > 0:
                try:
                    return finished(
                        await call.wait(handle, seconds=remaining, poll_first=False)
                    )
                except PollWindowElapsed:
                    # The poller stops when its next poll would not fit, which
                    # can be well before the time is up -- at once, for a poll
                    # interval longer than the polling time. The rest is waited
                    # out here.
                    remaining = polling_ends_at - time.time()
                    if remaining > 0:
                        await anyio.sleep(remaining)

            # One last look, so that a task which has finished by now costs a
            # poll and not a suspend.
            result = await call.peek(handle)
            if result is not None:
                return finished(result)
            logger.info(
                f"MCP task for tool '{tool_name}' is still working; suspending the "
                f"run until Orchestrator job {job.job_key} ends"
            )
            return _wait_on_job(job)

        parked = await park()
        if (_read_payload(parked) or {}).get("kind") == "finished":
            return result_of(parked)
        resumed = True

    # A task the server does not run itself (a Remote server's) names no job.
    # It is suspended on through a watch instead: the server is asked to watch
    # the task and wake this run's job. Decided from what ``submit`` saved and
    # from the run's own identity, so a replay takes the same path.
    terms = None if job is not None else _watch_terms_of(call, handle)
    owner = own_job() if terms is not None else None
    if terms is not None and owner is not None:
        job_key, folder_key = owner
        watch_polling_ends_at = float(
            submitted["submitted_at"]
        ) + polling_time_before_suspension(settings, terms)

        # ``rounds_used`` and not the turn number bounds the loop. The runtime
        # resumes a run by reading every interrupt's triggers, and reading a
        # timer is local and always answers, so when a job resumes for any
        # reason -- another parallel call's watch firing, say -- every call
        # suspended on a watch wakes with it. Those wakes are not this call's
        # suspend ending, and charging them would let several long tasks in one
        # step spend each other's rounds and fall back to polling early.
        rounds_used = 0
        ask_failures = 0
        due_at: float | None = None

        for turn in range(MAX_WATCH_LOOP_TURNS):
            # Two steps a round. ``look`` reads the task and asks for a watch,
            # and always saves what it found. ``sleep_on_watch`` is the suspend
            # itself, and what it returns is whatever was delivered to the API
            # trigger: a caller's payload, not this module's. Kept apart so
            # that such a payload is never read as a saved step, where one
            # shaped like a finished call would be returned as the tool's
            # result with no ``tasks/get`` behind it.

            @durable_interrupt
            async def look(
                first: bool = turn == 0,
                due: float | None = due_at,
                spent: bool = rounds_used >= MAX_WATCHES_PER_CALL,
            ) -> _Saved:
                if not api_suspension_enabled():
                    # Switched off since the call was sent: no new suspend.
                    return _Saved({"kind": "unwatched"})

                # Decided here, inside the step, so that the checkpoint holds
                # the answer: read on a replay it would be a fresh clock
                # reading, and the loop would count a different number of
                # rounds than the run it is replaying.
                early = due is not None and time.time() < due - EARLY_WAKE_SLACK_SECONDS

                if spent and not early:
                    # The budget is spent and this wake is this call's own
                    # suspend ending, so the watching stops here. Decided
                    # after the wake is classified and inside the step, not
                    # on the way into the turn: tested there it would fire on
                    # the first wake after the last watch was armed, a
                    # sibling's resume included, and send a task whose watch
                    # is still running to the foreground poller. Asking for a
                    # watch first and discarding it would cost an ask the
                    # call is not going to use.
                    logger.info(
                        f"MCP task for tool '{tool_name}' has used its "
                        f"{MAX_WATCHES_PER_CALL} watches; polling it instead"
                    )
                    return _Saved({"kind": "unwatched"})

                if first:
                    # Polled first, as for a job. After a resume there is
                    # nothing to wait out: the watch has just ended.
                    remaining = watch_polling_ends_at - time.time()
                    if remaining > 0:
                        try:
                            return finished(
                                await call.wait(
                                    handle, seconds=remaining, poll_first=False
                                )
                            )
                        except PollWindowElapsed:
                            remaining = watch_polling_ends_at - time.time()
                            if remaining > 0:
                                await anyio.sleep(remaining)

                # One ``tasks/get`` does both: it reads the task, and asks for
                # a watch if it is still working.
                outcome = await call.watch(  # type: ignore[attr-defined]
                    handle, job_key=job_key, folder_key=folder_key
                )
                if outcome is WATCH_UNAVAILABLE:
                    # The ask got no answer. That is not a refusal: the run
                    # sleeps on a timer and asks again, rather than polling a
                    # long task in the job until its budget runs out.
                    #
                    # That sleep is bounded like a suspend on a watch: nothing
                    # is watching the task meanwhile, so waking after the
                    # server dropped it would leave nothing to read.
                    retry_in = _safe_suspend_seconds(call, handle, WATCH_RETRY_SECONDS)
                    if retry_in is None:
                        logger.info(
                            f"MCP task for tool '{tool_name}' is too close to the "
                            f"end of its retention to sleep on again; polling it"
                        )
                        return _Saved({"kind": "unwatched"})
                    return _Saved(
                        {
                            "kind": "retry",
                            "retry_in": retry_in,
                            "due_at": time.time() + retry_in,
                            "early": early,
                        }
                    )
                if outcome is None:
                    # Still working and the server started no watch (it cannot
                    # for this server, or this job): polled to its end.
                    return _Saved({"kind": "unwatched"})
                if isinstance(outcome, TaskWatch):
                    seconds = _safe_suspend_seconds(call, handle, outcome.expires_in)
                    if seconds is None:
                        logger.info(
                            f"MCP task for tool '{tool_name}' is kept by its server "
                            f"for too short a time to suspend on; polling it"
                        )
                        return _Saved({"kind": "unwatched"})
                    logger.info(
                        f"MCP task for tool '{tool_name}' is still working; "
                        f"suspending the run on watch {outcome.watch_id} for up to "
                        f"{seconds:.0f}s"
                    )
                    return _Saved(
                        {
                            "kind": "watch",
                            "watch_id": outcome.watch_id,
                            "expires_in": seconds,
                            # What ``_wait_on_watch`` will set its timer to,
                            # so the next turn can tell this suspend ending
                            # from a wake that belongs to another call.
                            "due_at": time.time() + min(seconds, MAX_WATCH_SECONDS),
                            "early": early,
                        }
                    )
                return finished(outcome)

            looked = await look()
            found = _read_payload(looked) or {}
            kind = found.get("kind")
            if kind == "finished":
                return result_of(looked)
            if kind == "unwatched":
                break

            # A wake that came before this call's own suspend was due was not
            # that suspend ending, so it costs no round -- and it is no reason
            # to stop either. ``look`` applies the budget itself, once it has
            # classified the wake, and answers ``unwatched`` when it is spent.
            if not found.get("early"):
                rounds_used += 1

            if kind == "retry":
                # Taken from the step that was saved, so a replay sleeps for
                # what that step decided and not for a freshly computed span.
                retry_seconds = float(found.get("retry_in", WATCH_RETRY_SECONDS))

                # Asks that fail in a row are counted: a server that refuses
                # this request every time would otherwise keep the run asleep
                # for the whole budget before the failure reached anyone.
                ask_failures += 1
                if ask_failures >= MAX_WATCH_ASK_FAILURES:
                    logger.info(
                        f"MCP task for tool '{tool_name}': {ask_failures} asks for a "
                        f"watch in a row got no answer; polling it instead"
                    )
                    break

                @durable_interrupt
                async def sleep_before_asking_again(
                    seconds: float = retry_seconds,
                ) -> WaitUntil:
                    return WaitUntil(
                        resume_time=datetime.now(timezone.utc)
                        + timedelta(seconds=seconds)
                    )

                await sleep_before_asking_again()
                resumed = True
                due_at = _saved_due_at(found)
                continue
            if kind != "watch":
                raise not_resumable()
            # The server answered, so the run of failures is over.
            ask_failures = 0
            watch = TaskWatch(str(found["watch_id"]), float(found["expires_in"]))

            @durable_interrupt
            async def sleep_on_watch(watch: TaskWatch = watch) -> list[Any]:
                return _wait_on_watch(watch)

            # Woken by the server or by the timer. Which one does not matter,
            # and neither does what the wake carried: it is not read. The next
            # round reads the task and, if it still works, asks again.
            await sleep_on_watch()
            resumed = True
            due_at = _saved_due_at(found)

    @durable_interrupt
    async def collect() -> _Saved:
        # A step of its own, so that a node which suspends later on something
        # else gets this result back instead of polling the task again -- by
        # then the server may no longer have it.
        if resumed:
            # The job has ended, so the first poll is normally the last one.
            logger.info(f"Resumed for tool '{tool_name}'; reading its MCP task")
        return finished(await call.wait(handle, seconds=None, poll_first=resumed))

    return result_of(await collect())
