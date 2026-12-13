"""Fixtures for the low-code guardrail tests."""

import pytest


@pytest.fixture(autouse=True)
def _no_ssl_contexts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the SDK from building an SSL context for every client these tests create.

    The services are faked at the SDK boundary, so no client ever connects. The
    suites build thousands of clients, and that many system trust stores make
    later tests fail on Windows.
    """
    monkeypatch.setenv("UIPATH_DISABLE_SSL_VERIFY", "true")
