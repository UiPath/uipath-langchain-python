"""Tests for business_rule_tool.py: outcome mapping, error mapping and metadata."""

from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from uipath.agent.models.agent import AgentBusinessRuleToolResourceConfig
from uipath.platform.business_rules import (
    BusinessRuleDecision,
    BusinessRuleError,
    BusinessRuleRunResult,
    BusinessRuleStatus,
)
from uipath.platform.errors import EnrichedException
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import AgentRuntimeError
from uipath_langchain.agent.tools.business_rule_tool import create_business_rule_tool

_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"creditScore": {"type": "number"}},
    "required": ["creditScore"],
}

_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "Loan Decision": {
            "type": "object",
            "properties": {"decision": {"type": "string"}},
        }
    },
}


def _resource(**properties: Any) -> AgentBusinessRuleToolResourceConfig:
    props = {
        "businessRuleName": "Loan Pricing",
        "folderPath": "Finance",
        "entryPointPath": "/Rule.dmn#decision_1",
        "decisionNames": ["Loan Decision"],
        "version": "1.2.0",
        **properties,
    }
    return AgentBusinessRuleToolResourceConfig.model_validate(
        {
            "$resourceType": "tool",
            "name": "LoanPricing",
            "description": "Prices a loan",
            "type": "BusinessRule",
            "inputSchema": _INPUT_SCHEMA,
            "outputSchema": _OUTPUT_SCHEMA,
            "properties": props,
        }
    )


def _http_error(status: int, message: str) -> EnrichedException:
    request = httpx.Request(
        "POST", "https://cloud.uipath.com/businessrules_/v1/evaluate"
    )
    response = httpx.Response(status, json={"message": message}, request=request)
    return EnrichedException(
        httpx.HTTPStatusError(message, request=request, response=response)
    )


def _decision(name: str, outputs: Any = None, error: BusinessRuleError | None = None):
    return BusinessRuleDecision(decisionName=name, outputs=outputs, error=error)


def _patch_run(result: Any) -> Any:
    """Patch UiPath().business_rules.run_async to return (or raise) ``result``."""
    client = MagicMock()
    client.business_rules.run_async = AsyncMock(
        side_effect=result if isinstance(result, Exception) else None,
        return_value=None if isinstance(result, Exception) else result,
    )
    return patch(
        "uipath_langchain.agent.tools.business_rule_tool.UiPath", return_value=client
    ), client


async def _invoke(resource, result) -> Any:
    patcher, client = _patch_run(result)
    with patcher:
        tool = create_business_rule_tool(resource)
        coroutine = cast(Any, tool.coroutine)
        return await coroutine(creditScore=740), client


class TestOutcomeMapping:
    @pytest.mark.anyio
    async def test_success_returns_the_decision_keyed_object(self):
        result = BusinessRuleRunResult(
            status=BusinessRuleStatus.SUCCESS,
            decisions=[_decision("Loan Decision", {"decision": "approve"})],
        )

        output, _ = await _invoke(_resource(), result)

        assert output == {"Loan Decision": {"decision": "approve"}}

    @pytest.mark.anyio
    async def test_partial_success_keeps_the_failed_decision_in_its_own_slot(self):
        """A usable partial answer is returned rather than faulting the step."""
        result = BusinessRuleRunResult(
            status=BusinessRuleStatus.PARTIAL_SUCCESS,
            decisions=[
                _decision("Loan Decision", {"decision": "approve"}),
                _decision(
                    "Risk Band",
                    error=BusinessRuleError(
                        code="EVAL_FAILED", message="divide by zero"
                    ),
                ),
            ],
        )

        output, _ = await _invoke(_resource(), result)

        assert output["Loan Decision"] == {"decision": "approve"}
        assert output["Risk Band"] == {
            "error": {"code": "EVAL_FAILED", "message": "divide by zero"}
        }

    @pytest.mark.anyio
    async def test_all_failed_faults_the_step(self):
        result = BusinessRuleRunResult(
            status=BusinessRuleStatus.ALL_FAILED,
            decisions=[
                _decision(
                    "Loan Decision",
                    error=BusinessRuleError(
                        code="EVAL_FAILED", message="divide by zero"
                    ),
                )
            ],
        )

        resource = _resource()

        with pytest.raises(AgentRuntimeError) as excinfo:
            await _invoke(resource, result)

        assert "divide by zero" in str(excinfo.value)
        assert excinfo.value.error_info.category == UiPathErrorCategory.USER

    @pytest.mark.anyio
    async def test_input_level_errors_fault_the_step(self):
        """A non-empty `errors` means nothing was evaluated, whatever the decisions say."""
        result = BusinessRuleRunResult(
            status=BusinessRuleStatus.ALL_FAILED,
            decisions=[],
            errors=[
                BusinessRuleError(code="INPUT_MISMATCH", message="creditScore missing")
            ],
        )

        resource = _resource()

        with pytest.raises(AgentRuntimeError) as excinfo:
            await _invoke(resource, result)

        assert "creditScore missing" in str(excinfo.value)

    @pytest.mark.anyio
    async def test_top_level_error_faults_the_step(self):
        result = BusinessRuleRunResult(
            status=BusinessRuleStatus.SUCCESS,
            decisions=[],
            top_level_error="RULE_NOT_ACTIVE",
        )

        resource = _resource()

        with pytest.raises(AgentRuntimeError) as excinfo:
            await _invoke(resource, result)

        assert "RULE_NOT_ACTIVE" in str(excinfo.value)


class TestRouting:
    @pytest.mark.anyio
    async def test_sends_the_configured_rule_version_and_decisions(self):
        result = BusinessRuleRunResult(status=BusinessRuleStatus.SUCCESS, decisions=[])

        _, client = await _invoke(_resource(), result)

        client.business_rules.run_async.assert_awaited_once()
        args, kwargs = client.business_rules.run_async.call_args
        assert args[0] == "Loan Pricing"
        assert args[1] == {"creditScore": 740.0}
        assert kwargs["version"] == "1.2.0"
        assert kwargs["decision_names"] == ["Loan Decision"]
        assert kwargs["folder_path"] == "Finance"

    @pytest.mark.anyio
    async def test_sends_no_folder_when_the_tool_names_none(self):
        """Naming any folder tells the service to run a deployed rule, so defaulting one would stop
        a debug session reaching the undeployed rule in the solution being debugged. The service
        falls back to the execution folder itself when none is sent."""
        result = BusinessRuleRunResult(status=BusinessRuleStatus.SUCCESS, decisions=[])

        _, client = await _invoke(_resource(folderPath=None), result)

        assert client.business_rules.run_async.call_args.kwargs["folder_path"] is None

    @pytest.mark.anyio
    @pytest.mark.parametrize("sentinel", ["solution_folder", ".", ""])
    async def test_sends_no_folder_for_a_rule_that_lives_in_the_solution(
        self, sentinel
    ):
        """The designer stores a sentinel until the solution is deployed and the folder is known.

        Forwarding it would have the service look up a folder by that literal name, and naming any
        folder also defeats the debug route the rule can only be reached through.
        """
        result = BusinessRuleRunResult(status=BusinessRuleStatus.SUCCESS, decisions=[])

        _, client = await _invoke(_resource(folderPath=sentinel), result)

        assert client.business_rules.run_async.call_args.kwargs["folder_path"] is None


class TestErrorMapping:
    @pytest.mark.anyio
    async def test_missing_rule_is_reported_as_a_user_error(self):
        enriched = _http_error(404, "not found")

        resource = _resource()

        with pytest.raises(AgentRuntimeError) as excinfo:
            await _invoke(resource, enriched)

        assert "Loan Pricing" in str(excinfo.value)
        assert excinfo.value.error_info.category == UiPathErrorCategory.USER

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        ("status", "server_message", "expected_phrase"),
        [
            (400, "creditScore must be a number", "rejected the input sent by tool"),
            (403, "no permission on Finance", "Not allowed to run business rule"),
        ],
    )
    async def test_a_rejected_call_is_reported_as_a_user_error(
        self, status, server_message, expected_phrase
    ):
        """A 400 or 403 is the author's to fix, so it names the rule and the server's reason."""
        enriched = _http_error(status, server_message)

        resource = _resource()

        with pytest.raises(AgentRuntimeError) as excinfo:
            await _invoke(resource, enriched)

        detail = str(excinfo.value)
        assert expected_phrase in detail
        assert "Loan Pricing" in detail
        assert server_message in detail
        assert excinfo.value.error_info.category == UiPathErrorCategory.USER

    @pytest.mark.anyio
    async def test_an_unmapped_status_reraises_the_original(self):
        enriched = _http_error(500, "boom")

        resource = _resource()

        with pytest.raises(EnrichedException):
            await _invoke(resource, enriched)


class TestToolShape:
    def test_metadata_and_name(self):
        tool = create_business_rule_tool(_resource())
        metadata = cast(dict[str, Any], tool.metadata)

        assert tool.name == "LoanPricing"
        assert tool.description == "Prices a loan"
        assert metadata["tool_type"] == "business_rule"
        assert metadata["display_name"] == "Loan Pricing"
        assert metadata["decision_names"] == ["Loan Decision"]

    def test_does_not_suspend_the_run(self):
        """Evaluation is a direct call, so the graph never waits on a job."""
        from uipath_langchain._utils.durable_interrupt import SUSPENDS_RUN

        tool = create_business_rule_tool(_resource())

        assert SUSPENDS_RUN not in cast(dict[str, Any], tool.metadata)
