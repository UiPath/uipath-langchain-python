"""``agent.json`` guardrails and tools for the low-code guard node tests."""

import copy
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field, TypeAdapter
from uipath.agent.models.agent import AgentGuardrail

LOOKUP = "lookup_customer"
NOTIFY = "notify_team"

_GUARDRAIL = TypeAdapter(AgentGuardrail)

_LEGACY_NODES = Path(__file__).parent / "goldens" / "legacy_nodes.json"


def legacy(name: str) -> Any:
    """What the removed legacy nodes produced for ``name``, recorded before removal."""
    return json.loads(_LEGACY_NODES.read_text())[name]


def error_view(error: Any) -> dict[str, Any]:
    """The parts of an agent error's info a legacy recording holds."""
    info = error.error_info
    return {
        "code": info.code,
        "title": info.title,
        "detail": info.detail,
        "category": getattr(info.category, "value", info.category),
        "status": info.status,
    }


def validator(
    name: str,
    scopes: Sequence[str],
    action: dict[str, Any],
    *,
    validator_type: str = "pii_detection",
    tools: Sequence[str] | None = None,
    detection_scope: str | None = None,
    enabled_for_evals: bool = True,
) -> dict[str, Any]:
    """An ``agent.json`` built-in validator guardrail."""
    parameters: list[dict[str, Any]] = [
        {"$parameterType": "enum-list", "id": "entities", "value": ["Person"]}
    ]
    if detection_scope is not None:
        parameters.append(
            {"$parameterType": "enum", "id": "detectionScope", "value": detection_scope}
        )
    selector: dict[str, Any] = {"scopes": list(scopes)}
    if tools is not None:
        selector["matchNames"] = list(tools)
    return {
        "$guardrailType": "builtInValidator",
        "id": f"id-{name}",
        "name": name,
        "description": f"Checks {name}.",
        "enabledForEvals": enabled_for_evals,
        "selector": selector,
        "validatorType": validator_type,
        "validatorParameters": parameters,
        "action": action,
    }


def custom(
    name: str,
    action: dict[str, Any],
    *,
    enabled_for_evals: bool = True,
    scopes: Sequence[str] = ("Tool", "Llm"),
    rules: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """An ``agent.json`` custom guardrail on the lookup tool; one rule by default."""
    return {
        "$guardrailType": "custom",
        "id": f"id-{name}",
        "name": name,
        "description": f"Rules {name}.",
        "enabledForEvals": enabled_for_evals,
        "selector": {"scopes": list(scopes), "matchNames": [LOOKUP]},
        "rules": list(rules or [always_rule("input")]),
        "action": action,
    }


def always_rule(source: str) -> dict[str, Any]:
    """A rule that always fires for the stage of ``source``."""
    return {"$ruleType": "always", "applyTo": source}


def word_rule(
    path: str, source: str, operator: str, value: str | None
) -> dict[str, Any]:
    """A word rule on one field of a tool's input or output."""
    rule: dict[str, Any] = {
        "$ruleType": "word",
        "fieldSelector": {
            "$selectorType": "specific",
            "fields": [{"path": path, "source": source}],
        },
        "operator": operator,
    }
    if value is not None:
        rule["value"] = value
    return rule


def block(reason: str = "Not allowed.") -> dict[str, Any]:
    return {"$actionType": "block", "reason": reason}


def log(severity: str = "Warning", message: str | None = None) -> dict[str, Any]:
    action: dict[str, Any] = {"$actionType": "log", "severityLevel": severity}
    if message is not None:
        action["message"] = message
    return action


def filter_fields(*fields: tuple[str, str]) -> dict[str, Any]:
    removed = fields or (("note", "input"),)
    return {
        "$actionType": "filter",
        "fields": [{"path": path, "source": source} for path, source in removed],
    }


def escalate() -> dict[str, Any]:
    return {
        "$actionType": "escalate",
        "app": {"name": "Review", "folderName": "/Shared", "version": 1},
        "recipient": {"type": "UserEmail", "value": "a@b.test", "displayName": "A"},
    }


def parsed(*definitions: dict[str, Any]) -> list[AgentGuardrail]:
    """``definitions`` as the agent definition holds them, each a fresh copy."""
    return [_GUARDRAIL.validate_python(copy.deepcopy(d)) for d in definitions]


class _LookupArgs(BaseModel):
    name: str = Field(description="Who to look up.")
    note: str = Field(default="", description="A note.")


class _NotifyArgs(BaseModel):
    message: str = Field(description="What to say.")


def tools() -> list[BaseTool]:
    """The lookup and notify tools; each returns ``ok``."""
    return [
        StructuredTool.from_function(
            func=lambda **kwargs: "ok",
            name=name,
            description=f"The {name} tool.",
            args_schema=schema,
        )
        for name, schema in ((LOOKUP, _LookupArgs), (NOTIFY, _NotifyArgs))
    ]
