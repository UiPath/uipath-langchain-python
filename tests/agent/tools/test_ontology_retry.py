"""Tests for the transient-failure retry around Ontology grounding reads."""

import httpx
import pytest

from uipath_langchain.agent.tools.datafabric_tool.ontology import ontology_retry
from uipath_langchain.agent.tools.datafabric_tool.ontology.ontology_grounding import (
    GraphGroundingSource,
)
from uipath_langchain.agent.tools.datafabric_tool.ontology.ontology_retry import (
    MAX_ATTEMPTS,
    MAX_DELAY_SECONDS,
    backoff_delay,
    call_with_retry,
    is_transient,
    parse_retry_after,
)


class _ServiceError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def _throttled(retry_after: str) -> Exception:
    request = httpx.Request("GET", "https://example.test/ontology/o1")
    response = httpx.Response(
        429, headers={"Retry-After": retry_after}, request=request
    )
    error = _ServiceError(429)
    error.__cause__ = httpx.HTTPStatusError(
        "throttled", request=request, response=response
    )
    return error


class _Flaky:
    def __init__(self, failures: list[Exception], result: str = "ok") -> None:
        self.failures = list(failures)
        self.result = result
        self.calls = 0

    async def __call__(self) -> str:
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return self.result


class _Sleeps:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


@pytest.mark.parametrize(
    "value, expected",
    [
        ("3", 3.0),
        (" 1.5 ", 1.5),
        ("0", 0.0),
        ("-2", None),
        ("soon", None),
        (None, None),
    ],
)
def test_parse_retry_after_reads_numeric_seconds_only(value, expected):
    assert parse_retry_after(value) == expected


def test_backoff_grows_with_each_attempt():
    first = backoff_delay(1)
    third = backoff_delay(3)
    assert 0.5 <= first < 1.5
    assert 2.0 <= third < 3.0


@pytest.mark.parametrize("status", [408, 429, 502, 503, 504])
def test_throttling_and_availability_statuses_are_transient(status):
    assert is_transient(_ServiceError(status))


@pytest.mark.parametrize("status", [400, 401, 403, 404, 500])
def test_other_statuses_are_not_transient(status):
    assert not is_transient(_ServiceError(status))


def test_connect_failures_are_transient():
    assert is_transient(httpx.ConnectError("refused"))
    assert not is_transient(ValueError("bad"))


async def test_returns_the_result_without_sleeping_when_the_call_succeeds():
    sleeps = _Sleeps()
    flaky = _Flaky([])
    assert await call_with_retry(flaky, sleep=sleeps) == "ok"
    assert flaky.calls == 1
    assert sleeps.delays == []


async def test_retries_a_transient_failure_then_returns_the_result():
    sleeps = _Sleeps()
    flaky = _Flaky([_ServiceError(503), _ServiceError(502)])
    assert await call_with_retry(flaky, sleep=sleeps) == "ok"
    assert flaky.calls == 3
    assert len(sleeps.delays) == 2


async def test_honours_retry_after_and_caps_it():
    sleeps = _Sleeps()
    flaky = _Flaky([_throttled("2"), _throttled("600")])
    await call_with_retry(flaky, sleep=sleeps)
    assert sleeps.delays == [2.0, MAX_DELAY_SECONDS]


async def test_does_not_retry_a_permanent_failure():
    sleeps = _Sleeps()
    flaky = _Flaky([_ServiceError(404)])
    with pytest.raises(_ServiceError):
        await call_with_retry(flaky, sleep=sleeps)
    assert flaky.calls == 1
    assert sleeps.delays == []


async def test_gives_up_after_the_last_attempt():
    sleeps = _Sleeps()
    flaky = _Flaky([_ServiceError(503) for _ in range(MAX_ATTEMPTS + 2)])
    with pytest.raises(_ServiceError):
        await call_with_retry(flaky, sleep=sleeps)
    assert flaky.calls == MAX_ATTEMPTS
    assert len(sleeps.delays) == MAX_ATTEMPTS - 1


async def test_grounding_reads_retry_a_throttled_graph(monkeypatch):
    monkeypatch.setattr(ontology_retry, "backoff_delay", lambda attempt: 0.0)

    class _Client:
        calls = 0

        async def get_graph_async(self, ontology_id):
            self.calls += 1
            if self.calls == 1:
                raise _ServiceError(503)
            return {"objects": [], "relationships": []}

    client = _Client()
    details = type("D", (), {"display_name": None, "name": "Orders"})()
    grounding = await GraphGroundingSource().ground(client, "o1", details)  # type: ignore[arg-type]
    assert client.calls == 2
    assert grounding.summary == "0 objects, 0 relationships"
