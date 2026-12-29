"""Tool dispatch at the boundary between the agent and the QuickJS interpreter."""

import asyncio
import multiprocessing
import queue
import threading
import traceback
from collections.abc import Iterator
from multiprocessing.queues import Queue
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from langchain.agents.middleware.types import ToolCallRequest
from langchain.tools import ToolRuntime
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from uipath_langchain.agent.advanced import code_interpreter


@pytest.fixture(autouse=True)
def _cold_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(code_interpreter, "_WARMED_UP", threading.Event())


def _request(name: str) -> ToolCallRequest:
    state: dict[str, object] = {}
    return ToolCallRequest(
        tool_call={"name": name, "args": {}, "id": "c1", "type": "tool_call"},
        tool=None,
        state=state,
        runtime=ToolRuntime(
            state=state,
            context=None,
            config={},
            stream_writer=lambda _: None,
            tool_call_id="c1",
            store=None,
        ),
    )


def test_c4_eval_warms_on_the_calling_thread_before_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    middleware = code_interpreter.EvalWarmUpMiddleware()
    request = _request("eval")
    response = ToolMessage(content="320", tool_call_id="c1")
    caller = threading.get_ident()
    events: list[tuple[str, int]] = []

    def warm() -> None:
        events.append(("warm", threading.get_ident()))

    def handler(received: ToolCallRequest) -> ToolMessage:
        assert received is request
        events.append(("handler", threading.get_ident()))
        return response

    monkeypatch.setattr(code_interpreter, "warm_code_interpreter", warm)
    assert middleware.wrap_tool_call(request, handler) is response
    assert events == [("warm", caller), ("handler", caller)]


@pytest.mark.asyncio
async def test_c5_async_eval_warms_off_the_event_loop_before_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    middleware = code_interpreter.EvalWarmUpMiddleware()
    request = _request("eval")
    response: Command[str] = Command(update={"messages": []})
    event_loop_thread = threading.get_ident()
    events: list[tuple[str, int]] = []

    def warm() -> None:
        events.append(("warm", threading.get_ident()))

    async def handler(received: ToolCallRequest) -> Command[str]:
        assert received is request
        events.append(("handler", threading.get_ident()))
        return response

    monkeypatch.setattr(code_interpreter, "warm_code_interpreter", warm)
    assert await middleware.awrap_tool_call(request, handler) is response
    assert [name for name, _ in events] == ["warm", "handler"]
    assert events[0][1] != event_loop_thread
    assert events[1][1] == event_loop_thread


def test_c4_later_evals_skip_the_warm_up(monkeypatch: pytest.MonkeyPatch) -> None:
    middleware = code_interpreter.EvalWarmUpMiddleware()
    warm = Mock()
    handler = Mock(return_value=ToolMessage(content="320", tool_call_id="c1"))
    monkeypatch.setattr(code_interpreter, "warm_code_interpreter", warm)

    middleware.wrap_tool_call(_request("eval"), handler)
    middleware.wrap_tool_call(_request("eval"), handler)

    warm.assert_called_once_with()
    assert handler.call_count == 2


@pytest.mark.asyncio
async def test_c5_later_async_evals_skip_the_thread_hop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    middleware = code_interpreter.EvalWarmUpMiddleware()
    warm = Mock()
    hops: list[Any] = []
    to_thread = asyncio.to_thread

    async def record_hop(func: Any, *args: Any) -> Any:
        hops.append(func)
        return await to_thread(func, *args)

    handler = AsyncMock(return_value=ToolMessage(content="320", tool_call_id="c1"))
    monkeypatch.setattr(code_interpreter, "warm_code_interpreter", warm)
    monkeypatch.setattr(asyncio, "to_thread", record_hop)

    await middleware.awrap_tool_call(_request("eval"), handler)
    await middleware.awrap_tool_call(_request("eval"), handler)

    warm.assert_called_once_with()
    assert len(hops) == 1
    assert handler.await_count == 2


def test_c7_failed_warm_up_is_retried_on_the_next_eval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    middleware = code_interpreter.EvalWarmUpMiddleware()
    warm = Mock(side_effect=[RuntimeError("wasmtime unavailable"), None])
    handler = Mock(return_value=ToolMessage(content="320", tool_call_id="c1"))
    monkeypatch.setattr(code_interpreter, "warm_code_interpreter", warm)

    with pytest.raises(RuntimeError):
        middleware.wrap_tool_call(_request("eval"), handler)
    middleware.wrap_tool_call(_request("eval"), handler)
    middleware.wrap_tool_call(_request("eval"), handler)

    assert warm.call_count == 2
    assert handler.call_count == 2


@pytest.mark.parametrize("name", ["read_invoice", "read_file", "task"])
def test_c6_other_tools_pass_through_without_warming(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(name)
    response: Command[str] = Command(update={"messages": []})
    handler = Mock(return_value=response)
    warm = Mock()
    monkeypatch.setattr(code_interpreter, "warm_code_interpreter", warm)

    result = code_interpreter.EvalWarmUpMiddleware().wrap_tool_call(request, handler)

    assert result is response
    handler.assert_called_once_with(request)
    assert handler.call_args.args[0] is request
    warm.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["read_invoice", "read_file", "task"])
async def test_c6_async_other_tools_pass_through_without_warming(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(name)
    response = ToolMessage(content="done", tool_call_id="c1")
    handler = AsyncMock(return_value=response)
    warm = Mock()
    monkeypatch.setattr(code_interpreter, "warm_code_interpreter", warm)

    result = await code_interpreter.EvalWarmUpMiddleware().awrap_tool_call(
        request, handler
    )

    assert result is response
    handler.assert_called_once_with(request)
    assert handler.call_args.args[0] is request
    warm.assert_not_called()


def test_c7_failed_warm_up_propagates_before_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure = RuntimeError("wasmtime unavailable")
    monkeypatch.setattr(
        code_interpreter, "warm_code_interpreter", Mock(side_effect=failure)
    )
    handler = Mock()

    with pytest.raises(RuntimeError, match="wasmtime unavailable") as raised:
        code_interpreter.EvalWarmUpMiddleware().wrap_tool_call(
            _request("eval"), handler
        )

    assert raised.value is failure
    handler.assert_not_called()


@pytest.mark.asyncio
async def test_c7_async_failed_warm_up_propagates_before_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure = RuntimeError("wasmtime unavailable")
    monkeypatch.setattr(
        code_interpreter, "warm_code_interpreter", Mock(side_effect=failure)
    )
    handler = AsyncMock()

    with pytest.raises(RuntimeError, match="wasmtime unavailable") as raised:
        await code_interpreter.EvalWarmUpMiddleware().awrap_tool_call(
            _request("eval"), handler
        )

    assert raised.value is failure
    handler.assert_not_called()


_OverlapResult = tuple[int, list[int], ToolMessage | Command[Any] | BaseException]


def _exercise_overlapping_evals(
    hooks: tuple[str, str], fail_first: bool
) -> _OverlapResult:
    import quickjs_rs

    compiling = threading.Event()
    contender_started = threading.Event()
    duplicate_compile = threading.Event()
    attempts: list[str] = []
    handled: list[int] = []

    def transform(name: str, source: str, *, flags: object) -> str:
        attempts.append(name)
        if compiling.is_set():
            duplicate_compile.set()
        else:
            compiling.set()
            assert contender_started.wait(timeout=5), "second eval did not start"
            # Give an unlocked contender time to enter the same cold transform.
            duplicate_compile.wait(timeout=0.5)
            if fail_first:
                raise RuntimeError("wasmtime unavailable")
        return source

    async def dispatch(index: int) -> ToolMessage | Command[Any]:
        middleware = code_interpreter.EvalWarmUpMiddleware()
        request = _request("eval")

        def handler(received: ToolCallRequest) -> ToolMessage:
            assert received is request
            assert code_interpreter.warm_code_interpreter.cache_info().currsize == 1
            handled.append(index)
            return ToolMessage(content="done", tool_call_id="c1")

        async def async_handler(received: ToolCallRequest) -> ToolMessage:
            return handler(received)

        if index == 1:
            assert await asyncio.to_thread(compiling.wait, 5), (
                "first compile did not start"
            )
            contender_started.set()
        if hooks[index] == "async":
            return await middleware.awrap_tool_call(request, async_handler)
        return await asyncio.to_thread(middleware.wrap_tool_call, request, handler)

    async def run_pair() -> ToolMessage | Command[Any] | BaseException:
        first, second = await asyncio.wait_for(
            asyncio.gather(dispatch(0), dispatch(1), return_exceptions=True),
            timeout=15,
        )
        assert isinstance(second, ToolMessage), repr(second)
        return first

    code_interpreter.warm_code_interpreter.cache_clear()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(code_interpreter, "_WARMED_UP", threading.Event())
        patch.setattr(quickjs_rs, "transform_source", transform)
        first = asyncio.run(run_pair())
    return len(attempts), sorted(handled), first


def _serve_overlapping_evals(
    requests: "Queue[tuple[tuple[str, str], bool] | None]",
    results: "Queue[tuple[bool, _OverlapResult | str]]",
) -> None:
    for hooks, fail_first in iter(requests.get, None):
        try:
            results.put((True, _exercise_overlapping_evals(hooks, fail_first)))
        except BaseException:
            results.put((False, traceback.format_exc()))


class _OverlapWorker:
    """Runs overlap scenarios in one spawned process.

    A worker stuck on a leaked lock can also hang event-loop executor shutdown,
    so a scenario that does not answer in time replaces the process.
    """

    def __init__(self) -> None:
        self._start()

    def _start(self) -> None:
        context = multiprocessing.get_context("spawn")
        self._requests: Queue[tuple[tuple[str, str], bool] | None] = context.Queue()
        self._results: Queue[tuple[bool, _OverlapResult | str]] = context.Queue()
        self._process = context.Process(
            target=_serve_overlapping_evals,
            args=(self._requests, self._results),
            daemon=True,
        )
        self._process.start()

    def run(self, hooks: tuple[str, str], fail_first: bool) -> _OverlapResult:
        self._requests.put((hooks, fail_first))
        try:
            succeeded, outcome = self._results.get(timeout=30)
        except queue.Empty:
            self.close()
            self._start()
            pytest.fail("overlapping evals deadlocked")
        if not succeeded:
            assert isinstance(outcome, str)
            pytest.fail(outcome)
        assert not isinstance(outcome, str)
        return outcome

    def close(self) -> None:
        self._requests.put(None)
        self._process.join(timeout=5)
        if self._process.is_alive():
            self._process.kill()
            self._process.join(timeout=5)
        self._requests.close()
        self._results.close()


@pytest.fixture(scope="module")
def overlap_worker() -> Iterator[_OverlapWorker]:
    worker = _OverlapWorker()
    yield worker
    worker.close()


@pytest.mark.parametrize(
    "hooks",
    [("sync", "sync"), ("async", "async"), ("sync", "async")],
    ids=["sync-sync", "async-async", "sync-async"],
)
def test_c15_overlapping_cold_evals_compile_once_before_both_handlers(
    hooks: tuple[str, str], overlap_worker: _OverlapWorker
) -> None:
    compiles, handled, first = overlap_worker.run(hooks, fail_first=False)
    assert compiles == 1
    assert handled == [0, 1]
    assert isinstance(first, ToolMessage), repr(first)


@pytest.mark.parametrize("hook", ["sync", "async"])
def test_c15_waiting_eval_can_retry_after_the_first_compile_fails(
    hook: str, overlap_worker: _OverlapWorker
) -> None:
    compiles, handled, first = overlap_worker.run((hook, hook), fail_first=True)
    assert compiles == 2
    assert handled == [1]
    assert isinstance(first, RuntimeError)
    assert str(first) == "wasmtime unavailable"
