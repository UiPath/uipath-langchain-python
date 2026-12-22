"""What a chat may be told about why a guardrail blocked.

A validator's reason quotes what it found, so none of it is ever repeated: a
chat gets fixed words and, for PII, the names of the configured entities that
the reason lists.
"""

import re

from uipath.platform.guardrails import BaseGuardrail, BuiltInValidatorGuardrail

_FIXED_DETAILS = {
    "harmful_content": "harmful content",
    "intellectual_property": "protected material",
}
_ENTITY_NAME = re.compile(r"[A-Za-z0-9]{1,64}")
_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")


def block_detail(guardrail: BaseGuardrail, reason: str | None) -> str | None:
    """The allow-listed detail of a block, or ``None`` to say nothing more."""
    if not isinstance(guardrail, BuiltInValidatorGuardrail) or getattr(
        guardrail, "byo_validator_name", None
    ):
        return None
    if guardrail.validator_type == "pii_detection":
        return _pii_detail(guardrail, reason or "")
    return _FIXED_DETAILS.get(guardrail.validator_type)


def _pii_detail(guardrail: BuiltInValidatorGuardrail, reason: str) -> str:
    configured = [
        entity
        for parameter in guardrail.validator_parameters
        if parameter.id == "entities" and isinstance(parameter.value, list)
        for entity in parameter.value
        if isinstance(entity, str) and _ENTITY_NAME.fullmatch(entity)
    ]
    # The reason reads "PII detected: Email: <value>, PhoneNumber: <value> ...".
    found = [
        _humanized(entity)
        for entity in configured
        if re.search(rf"(?<![A-Za-z0-9]){entity}: ", reason)
    ]
    return f"PII ({', '.join(found)})" if found else "PII"


def _humanized(entity: str) -> str:
    """``PhoneNumber`` as "phone number", keeping acronyms such as "IP"."""
    return " ".join(
        word if len(word) > 1 and word.isupper() else word.lower()
        for word in _WORD.findall(entity)
    )
