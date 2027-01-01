import base64
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import MagicMock

STREAM_DOWNLOAD = "uipath_langchain.agent.multimodal.utils._stream_download"


class _Response:
    def __init__(self, data: bytes, chunk_size: int) -> None:
        self.headers: dict[str, str] = {}
        self._data = data
        self._chunk_size = chunk_size

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        for start in range(0, len(self._data), self._chunk_size):
            yield self._data[start : start + self._chunk_size]


def streamed_download(data: bytes, chunk_size: int = 7) -> MagicMock:
    """A stand-in for the size-limited download that streams ``data`` in chunks."""

    @asynccontextmanager
    async def download(*args: Any, **kwargs: Any) -> AsyncIterator[_Response]:
        yield _Response(data, chunk_size)

    return MagicMock(side_effect=download)


def streamed_download_base64(base64_data: str, chunk_size: int = 7) -> MagicMock:
    return streamed_download(base64.b64decode(base64_data), chunk_size)


def streamed_download_by_url(
    data_for_url: Callable[[str], bytes], chunk_size: int = 7
) -> MagicMock:
    """Like :func:`streamed_download`, streaming ``data_for_url(url)`` for each URL."""

    @asynccontextmanager
    async def download(url: str, *args: Any, **kwargs: Any) -> AsyncIterator[_Response]:
        yield _Response(data_for_url(url), chunk_size)

    return MagicMock(side_effect=download)
