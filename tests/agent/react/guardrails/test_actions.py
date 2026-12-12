"""The low-code Block and Log actions raise and log what the old action nodes did."""

import logging
from typing import Any

import pytest
from uipath.core.guardrails import (
    GuardrailValidationErrorType,
    GuardrailValidationResult,
)
from uipath.platform.guardrails import GuardrailAttachment, GuardrailScope
from uipath.platform.guardrails.decorators import GuardrailExecutionStage

from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.agent.react.guardrails._builder import (
    build_react_agent_guardrails,
)
from uipath_langchain.guardrails.middlewares._stages import GuardrailStages

from ._fixtures import block, log, parsed, tools, validator

CV = GuardrailAttachment(
    id="0B6F3A2D-5E4C-4B1A-8F9E-1D2C3B4A5F60",
    file_name="cv\n.pdf",
    mime_type="application/pdf",
)
NOTES = GuardrailAttachment(
    id="1c7a4b3e-6f5d-4c2b-9a0f-2e3d4c5b6a71",
    file_name="notes.txt",
    mime_type="text/plain",
)


def _stages(action: dict[str, Any]) -> GuardrailStages:
    (react,) = build_react_agent_guardrails(
        parsed(validator("PII", ["Agent"], action)), tools()
    ).guardrails
    return react.stages


def _verdict(
    result: dict[str, Any], attachments: list[GuardrailAttachment] | None = None
) -> dict[str, Any]:
    verdict: dict[str, Any] = {
        "result": GuardrailValidationResult.model_validate(result).model_dump(
            mode="json"
        ),
        "payload": "Ada Lovelace",
        "checked_at": 1,
    }
    if attachments:
        verdict["attachments"] = [a.model_dump(mode="json") for a in attachments]
    return verdict


def _act(stages: GuardrailStages, verdict: dict[str, Any]) -> Any:
    return stages.act(
        verdict,
        verdict["payload"],
        scope=GuardrailScope.AGENT,
        stage=GuardrailExecutionStage.PRE,
    )


def test_block_raises_the_old_violation() -> None:
    with pytest.raises(AgentRuntimeError) as raised:
        _act(
            _stages(block("PII found.")),
            _verdict({"result": "validation_failed", "reason": "Ada"}),
        )

    info = raised.value.error_info
    assert info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
    )
    assert info.title == "Guardrail violation"
    assert info.detail == (
        "Execution was blocked by guardrail [PII], with reason: PII found."
    )
    assert info.category == "User"


def test_block_names_the_flagged_files_it_sent() -> None:
    verdict = _verdict(
        {
            "result": "validation_failed",
            "reason": "Bad file.",
            "flaggedAttachmentIds": [CV.id.lower()],
        },
        [NOTES, CV],
    )

    with pytest.raises(AgentRuntimeError) as raised:
        _act(_stages(block("PII found.")), verdict)

    assert raised.value.error_info.detail == (
        "Execution was blocked by guardrail [PII], with reason: PII found."
        "\nFlagged files: cv .pdf"
    )


def test_log_writes_the_old_line_under_the_old_logger(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="uipath_langchain"):
        edited = _act(
            _stages(log("Error")),
            _verdict({"result": "validation_failed", "reason": "Ada"}),
        )

    assert edited is None
    assert [(r.name, r.levelno, r.getMessage()) for r in caplog.records] == [
        (
            "uipath_langchain.agent.guardrails.actions.log_action",
            logging.ERROR,
            "Guardrail [PII] validation failed for [AGENT] [PRE_EXECUTION] with "
            "the following reason: Ada",
        )
    ]


def test_log_says_when_the_guardrail_could_not_be_evaluated(
    caplog: pytest.LogCaptureFixture,
) -> None:
    verdict = _verdict(
        {
            "result": "validation_failed",
            "reason": "Provider down.",
            "errorType": GuardrailValidationErrorType.PROVIDER_ERROR.value,
        }
    )

    with caplog.at_level(logging.INFO, logger="uipath_langchain"):
        _act(_stages(log()), verdict)

    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert record.getMessage().endswith(
        "with the following reason: Guardrail could not be evaluated "
        f"({GuardrailValidationErrorType.PROVIDER_ERROR.value}): Provider down."
    )


def test_log_writes_a_configured_message(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="uipath_langchain"):
        _act(
            _stages(log("Info", message="Person seen.")),
            _verdict({"result": "validation_failed", "reason": "Ada"}),
        )

    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.INFO, "Person seen.")
    ]
