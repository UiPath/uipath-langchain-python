import os
from collections.abc import Iterator
from unittest.mock import patch

import pytest
from uipath.core.guardrails import (
    GuardrailValidationResult,
    GuardrailValidationResultType,
)


@pytest.fixture(autouse=True)
def _restore_environ() -> Iterator[None]:
    """Put back ``os.environ`` after each CLI test; several of them clear it."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture
def mock_env_vars(empty_llm_discovery):
    return {
        "UIPATH_URL": "http://example.com",
        "UIPATH_ACCESS_TOKEN": "eyJhbGciOiAiSFMyNTYiLCAidHlwIjogIkpXVCJ9.eyJzdWIiOiAidGVzdCIsICJpc3MiOiAidGVzdCJ9.signature",
        "UIPATH_TENANT_ID": "test-tenant-id",
        "UIPATH_ORGANIZATION_ID": "test-org-id",
    }


@pytest.fixture
def mock_guardrails_service():
    """Mock the guardrails service to avoid HTTP errors in tests."""

    def mock_evaluate_guardrail(
        text,
        guardrail,
        *,
        attachments=None,
        termination_mode=None,
        scope=None,
        execution_stage=None,
        action_type=None,
    ):
        """Mock guardrail evaluation - always passes validation."""
        return GuardrailValidationResult(
            result=GuardrailValidationResultType.PASSED,
            reason="",
        )

    with patch(
        "uipath.platform.guardrails.GuardrailsService.evaluate_guardrail",
        side_effect=mock_evaluate_guardrail,
    ) as mock:
        yield mock
