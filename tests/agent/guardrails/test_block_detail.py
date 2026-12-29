"""What a chat may be told about a block, never what the validator found."""

from typing import Any

import pytest
from uipath.core.guardrails import DeterministicGuardrail
from uipath.platform.guardrails import BuiltInValidatorGuardrail

from uipath_langchain.agent.guardrails.block_detail import block_detail


def _built_in(
    validator: str, entities: list[str] | None = None, byo: str | None = None
) -> BuiltInValidatorGuardrail:
    return BuiltInValidatorGuardrail.model_validate(
        {
            "$guardrailType": "builtInValidator",
            "id": "g",
            "name": "Internal name",
            "description": "d",
            "enabledForEvals": True,
            "selector": {"scopes": ["Agent"]},
            "validatorType": validator,
            "byoValidatorName": byo,
            "validatorParameters": [
                {"$parameterType": "enum-list", "id": "entities", "value": entities}
            ]
            if entities is not None
            else [],
        }
    )


_REASON = (
    "PII detected: Email: jane@example.com, PhoneNumber: 555 0100 "
    "(in file.pdf) (total: 2 detections)"
)


@pytest.mark.parametrize(
    ("entities", "reason", "detail"),
    [
        (["Email", "PhoneNumber"], _REASON, "PII (email, phone number)"),
        (["Email", "Address"], _REASON, "PII (email)"),
        (["Address"], _REASON, "PII"),
        ([], _REASON, "PII"),
        (["Email"], None, "PII"),
        (["IPAddress"], "PII detected: IPAddress: 10.0.0.1", "PII (IP address)"),
        (
            ["USSocialSecurityNumber", "URL"],
            "PII detected: USSocialSecurityNumber: 078-05-1120, URL: a.example",
            "PII (US social security number, URL)",
        ),
        # A configured value that isn't an entity's name is never repeated.
        (["jane@example.com: "], _REASON, "PII"),
        (["Number"], _REASON, "PII"),
    ],
)
def test_pii_names_only_configured_entities_the_reason_lists(
    entities: list[str], reason: str | None, detail: str
) -> None:
    assert block_detail(_built_in("pii_detection", entities), reason) == detail


@pytest.mark.parametrize(
    ("guardrail", "detail"),
    [
        (_built_in("harmful_content"), "harmful content"),
        (_built_in("intellectual_property"), "protected material"),
        (_built_in("prompt_injection"), None),
        (_built_in("user_prompt_attacks"), None),
        (_built_in("llm_as_judge"), None),
        (_built_in("classifier"), None),
        (_built_in("pii_detection", ["Email"], byo="mine"), None),
        (
            DeterministicGuardrail.model_validate(
                {
                    "$guardrailType": "custom",
                    "id": "r",
                    "name": "Internal name",
                    "description": "d",
                    "enabledForEvals": True,
                    "selector": {"scopes": ["Tool"], "matchNames": ["t"]},
                    "rules": [],
                }
            ),
            None,
        ),
    ],
)
def test_other_guardrails_say_fixed_words_or_nothing(
    guardrail: Any, detail: str | None
) -> None:
    assert block_detail(guardrail, _REASON) == detail
