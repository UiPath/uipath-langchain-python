"""Fixtures for the low-code guardrail tests."""

import ssl

import pytest
from uipath.platform.common import _http_config

_SSL_CONTEXT = ssl.create_default_context()


@pytest.fixture(autouse=True)
def _one_ssl_context(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every SDK client these tests create the same SSL context.

    The services are faked at the SDK boundary, so no client ever connects. The
    suites build thousands of clients, and one SSL context each made later
    tests fail to create one on Windows with Python 3.13.
    """
    monkeypatch.setattr(_http_config, "create_ssl_context", lambda cafile: _SSL_CONTEXT)
