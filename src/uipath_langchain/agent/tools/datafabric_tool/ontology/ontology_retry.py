"""Retry for transient Ontology service failures while grounding the tool.

Grounding reads the schema file or the graph once per ontology. A throttled or
briefly unavailable service should not fail the whole tool call, so those reads
wait and try again, honouring a numeric ``Retry-After`` when the service sends one.
"""

import asyncio
import logging
import random
from typing import Awaitable, Callable, TypeVar

import httpx

logger = logging.getLogger(__name__)

T = TypeVar("T")

RETRYABLE_STATUS_CODES = frozenset({408, 429, 502, 503, 504})
MAX_ATTEMPTS = 4
INITIAL_BACKOFF_SECONDS = 0.5
MAX_DELAY_SECONDS = 10.0


def parse_retry_after(value: str | None) -> float | None:
    """Seconds from a numeric ``Retry-After`` value; ``None`` for dates or junk."""
    if value is None:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


def backoff_delay(attempt: int) -> float:
    """Exponential delay with jitter before retry number ``attempt`` (from 1)."""
    return INITIAL_BACKOFF_SECONDS * (2 ** (attempt - 1)) + random.uniform(0, 1.0)


def _retry_after_of(error: BaseException) -> float | None:
    current: BaseException | None = error
    while current is not None:
        if isinstance(current, httpx.HTTPStatusError):
            parsed = parse_retry_after(current.response.headers.get("retry-after"))
            if parsed is not None:
                return parsed
        current = current.__cause__
    return None


def is_transient(error: BaseException) -> bool:
    """True for connection failures and the throttling or availability statuses."""
    if isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout)):
        return True
    return getattr(error, "status_code", None) in RETRYABLE_STATUS_CODES


async def call_with_retry(
    call: Callable[[], Awaitable[T]],
    *,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Run ``call``, retrying transient failures up to ``MAX_ATTEMPTS`` times."""
    attempt = 1
    while True:
        try:
            return await call()
        except Exception as error:
            if attempt >= MAX_ATTEMPTS or not is_transient(error):
                raise
            retry_after = _retry_after_of(error)
            delay = retry_after if retry_after is not None else backoff_delay(attempt)
            delay = min(delay, MAX_DELAY_SECONDS)
            logger.warning(
                "Ontology service call failed (attempt %d/%d); retrying in %.1fs.",
                attempt,
                MAX_ATTEMPTS,
                delay,
            )
            await sleep(delay)
            attempt += 1
