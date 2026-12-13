"""Random low-code guardrail jobs, every choice drawn from a seed.

``plan(seed)`` draws a job: one to three of the harness tools and what each call
returns (JSON objects, nested objects, text, empty, arrays, numbers, JSON strings,
objects naming a file, or a wait on a task of its own); one to three model turns of
zero to two calls (the same tool twice in one answer, or again later), with and
without text, and a final answer that may hand back a file; one to four guardrails
in ``agent.json`` order: built-in validators of the types and scopes Agent Builder
allows, with detection scope Text, Files or Both, and custom rules of every kind on
a tool's input and output, with Log (every severity), Block, Filter (fields that
exist or not, nested, on input and output) or Escalate (every recipient kind,
including ones that fail to resolve); names with punctuation, brackets, spaces,
non-ASCII letters, a tool's name, or another guardrail's name in another case;
whether the job input carries a file and a reviewer; whether the job runs as an
evaluation and which guardrails run in one; and the faults around it (Action
Center failing to create a task, an asset recipient failing to resolve, the rule
engine raising).

``scenario(plan)`` turns it into a harness ``Scenario`` whose service verdicts and
review decisions are functions of the seed, the guardrail's name, the scope, the
stage and how often that check ran (or which task is reviewed), so a smaller plan
of the same seed keeps the verdicts of the guardrails it keeps. ``shrink`` drops
what a plan does not need to still fail.

Not drawn: conversational, voice, coded and advanced agents; tools other than the
harness's three; BYO validators; more than two files; two text-only answers in a
row (the runtime forces a tool after the first); tools that return a ``Command``.
"""

import json
import random
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.types import interrupt
from uipath.core.guardrails import (
    GuardrailValidationErrorType,
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.action_center.tasks import Task
from uipath.platform.common import WaitEscalation

from ._harness import (
    _INPUT_SCHEMA,
    CV_ID,
    FILES,
    LOOKUP,
    NOTIFY,
    Outcome,
    Scenario,
    World,
    answer,
    call,
    connection_error,
    custom,
    escalate,
    failed,
    filter_fields,
    http_error,
    log,
    not_entitled,
    passed,
    timeout,
)
from ._harness import (
    block as block_action,
)

TOOLS = (LOOKUP, NOTIFY, FILES)
NAMES = ("Ada", "Grace", "Alan", "Edsger")
SUSPEND = "<waits for its own task>"
REPORT_ID = "9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d"
CV = {"ID": CV_ID, "FullName": "cv.pdf", "MimeType": "application/pdf"}
REPORT = {"ID": REPORT_ID, "FullName": "report.pdf", "MimeType": "application/pdf"}
OUTPUT_WITH_FILE: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "report": {"$ref": "#/definitions/job-attachment"},
    },
    "required": ["answer"],
    "definitions": _INPUT_SCHEMA["definitions"],
}
FAULTS = ("task_creation", "recipient_lookup", "rules")

_INPUT_FIELDS: dict[str, tuple[tuple[str, str], ...]] = {
    LOOKUP: (("name", "word"), ("note", "word"), ("urgent", "boolean")),
    NOTIFY: (("message", "word"),),
    FILES: (("question", "word"),),
}
_OUTPUT_FIELDS = (
    ("name", "word"),
    ("ssn", "word"),
    ("age", "number"),
    ("active", "boolean"),
    ("address.city", "word"),
)
_OUTPUTS: tuple[tuple[str, Callable[[str], Any]], ...] = (
    (
        "object",
        lambda name: {
            "name": name,
            "ssn": "123-45-6789",
            "age": 36,
            "active": True,
            "address": {"city": "London"},
        },
    ),
    (
        "object as JSON",
        lambda name: json.dumps({"name": name, "ssn": "987-65-4321", "age": 41}),
    ),
    ("small object", lambda name: {"name": name, "status": "found"}),
    ("text", lambda name: f"{name}: 1815"),
    ("empty", lambda name: ""),
    ("array", lambda name: json.dumps([name, 1815])),
    ("number", lambda name: "42"),
    ("JSON string", lambda name: json.dumps(name)),
    ("input file", lambda name: {"name": name, "report": dict(CV)}),
    ("new file", lambda name: {"name": name, "report": dict(REPORT)}),
)
_VALIDATORS: dict[str, tuple[tuple[str, ...], bool]] = {
    # validator -> the scopes Agent Builder allows, whether it can check files
    "pii_detection": (("Agent", "Llm", "Tool"), True),
    "harmful_content": (("Agent", "Llm", "Tool"), True),
    "llm_as_judge": (("Agent", "Llm", "Tool"), True),
    "prompt_injection": (("Llm",), True),
    "user_prompt_attacks": (("Llm",), False),
    "intellectual_property": (("Agent", "Llm"), False),
}
_PARAMETERS: dict[str, list[dict[str, Any]]] = {
    "pii_detection": [
        {"$parameterType": "enum-list", "id": "entities", "value": ["Person"]}
    ],
    "harmful_content": [
        {
            "$parameterType": "enum-list",
            "id": "harmfulContentEntities",
            "value": ["Violence"],
        }
    ],
    "llm_as_judge": [
        {"$parameterType": "text", "id": "guardrailText", "value": "No names."},
        {"$parameterType": "number", "id": "threshold", "value": 0.5},
    ],
    "prompt_injection": [{"$parameterType": "number", "id": "threshold", "value": 0.5}],
    "user_prompt_attacks": [],
    "intellectual_property": [
        {"$parameterType": "enum-list", "id": "ipEntities", "value": ["Text"]}
    ],
}
_WORD_OPERATORS = (
    ("contains", "secret"),
    ("contains", "Ada"),
    ("doesNotContain", "Ada"),
    ("equals", "Ada"),
    ("doesNotEqual", "Grace"),
    ("startsWith", "A"),
    ("endsWith", "e"),
    ("doesNotStartWith", "G"),
    ("doesNotEndWith", "x"),
    ("matchesRegex", "^[A-G]"),
    ("isEmpty", None),
    ("isNotEmpty", None),
)
_NUMBER_OPERATORS = (
    "equals",
    "doesNotEqual",
    "greaterThan",
    "greaterThanOrEqual",
    "lessThan",
    "lessThanOrEqual",
)
_RECIPIENTS: tuple[tuple[str, dict[str, Any] | None], ...] = (
    ("email", None),
    ("user id", {"type": "UserId", "value": "user-7", "displayName": "Reviewer"}),
    ("group id", {"type": "GroupId", "value": "group-3", "displayName": "Team"}),
    ("group", {"type": "GroupName", "value": "Reviewers", "displayName": "Reviewers"}),
    (
        "asset email",
        {"type": "AssetUserEmail", "assetName": "Rev", "folderPath": "/Shared"},
    ),
    (
        "asset group",
        {"type": "AssetGroupName", "assetName": "Revs", "folderPath": "/Shared"},
    ),
    ("argument", {"type": "ArgumentEmail", "argumentName": "reviewer"}),
    ("argument group", {"type": "ArgumentGroupName", "argumentName": "reviewer"}),
    ("missing argument", {"type": "ArgumentEmail", "argumentName": "approver"}),
    ("workload", {"type": "Workload", "value": "w-1", "displayName": "Workload"}),
    ("round robin", {"type": "RoundRobin", "value": "r-1", "displayName": "Robin"}),
    ("custom", {"type": "CustomAssignees", "value": "a@x.test", "displayName": "A"}),
)


@dataclass(frozen=True)
class Call:
    """One tool call of a turn and what it returns (``SUSPEND``: it waits)."""

    tool: str
    args: Mapping[str, Any]
    output: Any


@dataclass(frozen=True)
class Turn:
    """One model answer: its tool calls and its text."""

    calls: tuple[Call, ...]
    text: str


@dataclass(frozen=True)
class Plan:
    """A random job, before it becomes a scenario.

    Attributes:
        seed: The seed it was drawn from; verdicts and decisions derive from it.
        tools: The agent's tools.
        turns: The model's answers before the final one.
        final_text: The answer the final ``end_execution`` call gives.
        final_content: The text of the final answer beside its call.
        final_file: The file the final answer hands back, if any.
        guardrails: ``agent.json`` guardrails, in order.
        files: Whether the job's input carries a file.
        reviewer: Whether the job's input names a reviewer.
        evals: Whether the job runs as an evaluation.
        prompt: The user message content, or ``None`` for the input's task.
        faults: The services around the job that fail.
        heavy: Whether it was drawn heavy: more turns, guardrails, violations
            and waiting tools.
    """

    seed: int
    tools: tuple[str, ...]
    turns: tuple[Turn, ...]
    final_text: str
    final_content: str
    final_file: Mapping[str, Any] | None
    guardrails: tuple[Mapping[str, Any], ...]
    files: bool
    reviewer: bool
    evals: bool
    prompt: Any
    faults: frozenset[str] = field(default_factory=frozenset)
    heavy: bool = False


# --- Drawing a plan ---


def plan(seed: int, heavy: bool = False) -> Plan:
    """The job of ``seed``; a heavy one has more of everything that can fail."""
    rng = random.Random(f"plan:{seed}:heavy" if heavy else f"plan:{seed}")
    pool = list(TOOLS)
    rng.shuffle(pool)
    tools = tuple(pool[: rng.randint(1, 3)])
    files = rng.random() < 0.45
    suspends = 0
    turns: list[Turn] = []
    number = 0
    for _ in range(rng.randint(2, 4) if heavy else rng.randint(1, 3)):
        calls: list[Call] = []
        after_text = bool(turns) and not turns[-1].calls
        weights = (0, 5, 3) if after_text else (1, 5, 3)
        for _ in range(rng.choices((0, 1, 2), weights=weights)[0]):
            number += 1
            tool = rng.choice(tools)
            if calls and rng.random() < 0.3:
                tool = calls[-1].tool
            elif turns and rng.random() < 0.3:
                earlier = [c.tool for t in turns for c in t.calls]
                tool = rng.choice(earlier) if earlier else tool
            output = _output(rng, suspends < (2 if heavy else 1), heavy)
            suspends += output == SUSPEND
            args = _args(rng, tool, number, files)
            if rng.random() < 0.04:
                tool = next(t for t in (*TOOLS, "search_web") if t not in tools)
            calls.append(Call(tool, args, output))
        text = rng.choice(("", "", "Let me check."))
        turns.append(Turn(tuple(calls), text or ("" if calls else "Thinking.")))
    guardrails: list[dict[str, Any]] = []
    for index in range(1, (rng.randint(3, 6) if heavy else rng.randint(1, 4)) + 1):
        guardrail = _guardrail(rng, index, tools)
        guardrail["name"] = _guardrail_name(
            rng, guardrail["name"], [g["name"] for g in guardrails]
        )
        guardrail["id"] = f"id-{index}"
        guardrails.append(guardrail)
    final_file = None
    if rng.random() < 0.2:
        final_file = dict(rng.choice((CV, REPORT)))
    return Plan(
        seed=seed,
        tools=tools,
        turns=tuple(turns),
        final_text=rng.choice(("Done.", "Done.", "Ada is a customer.", "")),
        final_content=rng.choice(("", "", "Here it is.")),
        final_file=final_file,
        guardrails=tuple(guardrails),
        files=files,
        reviewer=rng.random() < 0.7,
        evals=rng.random() < 0.15,
        prompt=_prompt(rng, files),
        faults=_faults(rng, tuple(guardrails)),
        heavy=heavy,
    )


def _prompt(rng: random.Random, files: bool) -> Any:
    roll = rng.random()
    if files and roll < 0.2:
        return ""
    if roll < 0.05:
        return [{"type": "text", "text": "Look up Ada Lovelace."}]
    return None


def _guardrail_name(rng: random.Random, base: str, earlier: list[str]) -> str:
    forms: list[Callable[[], str]] = [
        lambda: base,
        lambda: f"{base} (off in evals)",
        lambda: f"[{base}] check",
        lambda: f"{base}: email!",
        lambda: f'{base} "quoted"',
        lambda: f"{base}/v2",
        lambda: f" {base} ",
        lambda: f"{base}  ",
        lambda: f"{base}  twice",
        lambda: f"9 {base}",
        lambda: f"Prüfung {base} é",
        lambda: f"{base}_",
        lambda: rng.choice(TOOLS),
        lambda: rng.choice(earlier).upper() if earlier else base,
        lambda: rng.choice(earlier).lower() if earlier else base,
        lambda: rng.choice(earlier) + "!" if earlier else base,
        lambda: rng.choice(earlier).replace(" ", "-") if earlier else base,
    ]
    weights = [12, *([1] * (len(forms) - 1))]
    name = rng.choices(forms, weights)[0]()
    return name if name not in earlier else f"{name} {len(earlier) + 1}"


def _args(rng: random.Random, tool: str, number: int, files: bool) -> dict[str, Any]:
    name = rng.choice(NAMES)
    if tool == LOOKUP:
        args: dict[str, Any] = {"name": name}
        if rng.random() < 0.5:
            args["note"] = rng.choice(("secret plan", f"call {number}", ""))
        if rng.random() < 0.3:
            args["urgent"] = rng.random() < 0.5
        return args
    if tool == NOTIFY:
        return {"message": rng.choice((f"{name} found", "secret", ""))}
    attachment = rng.choice(
        [{"ID": CV_ID}, dict(CV), dict(REPORT)] if files else [dict(REPORT)]
    )
    return {"attachment": attachment, "question": rng.choice(("Skills?", "Ada?"))}


def _output(rng: random.Random, may_suspend: bool, heavy: bool = False) -> Any:
    if may_suspend and rng.random() < (0.25 if heavy else 0.08):
        return SUSPEND
    _, make = rng.choice(_OUTPUTS)
    return make(rng.choice(NAMES))


def _guardrail(
    rng: random.Random, index: int, tools: tuple[str, ...]
) -> dict[str, Any]:
    if rng.random() < 0.3:
        return _custom_guardrail(rng, index, tools)
    validator_type = rng.choice(list(_VALIDATORS))
    allowed, file_support = _VALIDATORS[validator_type]
    count = 1 if rng.random() < 0.75 else rng.randint(1, len(allowed))
    scopes = sorted(rng.sample(allowed, count), key=allowed.index)
    selector: dict[str, Any] = {"scopes": scopes}
    matched: list[str] = []
    if "Tool" in scopes:
        matched = rng.sample(tools, rng.randint(1, len(tools)))
        names = list(matched)
        if rng.random() < 0.05:
            names.append(next(t for t in (*TOOLS, "removed_tool") if t not in tools))
        selector["matchNames"] = names
    parameters = [dict(p) for p in _PARAMETERS[validator_type]]
    if file_support and rng.random() < 0.6:
        parameters.append(
            {
                "$parameterType": "enum",
                "id": "detectionScope",
                "value": rng.choice(("Text", "Files", "Both")),
            }
        )
    name = f"{validator_type} {index}"
    return {
        "$guardrailType": "builtInValidator",
        "id": f"id-{name}",
        "name": name,
        "description": f"Checks {name}.",
        "enabledForEvals": rng.random() < 0.8,
        "selector": selector,
        "validatorType": validator_type,
        "validatorParameters": parameters,
        "action": _action(rng, scopes == ["Tool"], matched),
    }


def _custom_guardrail(
    rng: random.Random, index: int, tools: tuple[str, ...]
) -> dict[str, Any]:
    tool = rng.choice(tools)
    rules = [_rule(rng, tool) for _ in range(rng.randint(1, 2))]
    guardrail = custom(f"rules {index}", tool, rules, _action(rng, True, [tool]))
    guardrail["enabledForEvals"] = rng.random() < 0.8
    return guardrail


def _rule(rng: random.Random, tool: str) -> dict[str, Any]:
    kind = rng.choices(("word", "number", "boolean", "always"), (6, 2, 2, 1))[0]
    if kind == "always":
        return {
            "$ruleType": "always",
            "applyTo": rng.choice(("input", "output", "inputAndOutput")),
        }
    fields = [
        (path, "input", typ) for path, typ in _INPUT_FIELDS[tool] if typ == kind
    ] + [(path, "output", typ) for path, typ in _OUTPUT_FIELDS if typ == kind]
    if rng.random() < 0.2:
        sources = rng.choice((["input"], ["output"], ["input", "output"]))
        selector: dict[str, Any] = {"$selectorType": "all", "sources": sources}
    else:
        path, source, _ = rng.choice(fields)
        selector = {
            "$selectorType": "specific",
            "fields": [{"path": path, "source": source}],
        }
    rule: dict[str, Any] = {"$ruleType": kind, "fieldSelector": selector}
    if kind == "word":
        operator, value = rng.choice(_WORD_OPERATORS)
        rule["operator"] = operator
        if value is not None:
            rule["value"] = value
    elif kind == "number":
        rule["operator"] = rng.choice(_NUMBER_OPERATORS)
        rule["value"] = rng.choice((0, 36, 100))
    else:
        rule["operator"] = "equals"
        rule["value"] = rng.random() < 0.5
    return rule


def _action(rng: random.Random, tool_only: bool, tools: list[str]) -> dict[str, Any]:
    kinds = ["log", "block", "escalate"] + (["filter"] if tool_only else [])
    kind = rng.choices(kinds, (3, 2, 5, 3)[: len(kinds)])[0]
    if kind == "log":
        return log(
            rng.choice(("Info", "Warning", "Error")),
            "Flagged by a guardrail." if rng.random() < 0.3 else None,
        )
    if kind == "block":
        return block_action(rng.choice(("Not allowed.", "PII found.")))
    if kind == "filter":
        return filter_fields(*_filter_fields(rng, tools))
    _, recipient = rng.choice(_RECIPIENTS)
    return escalate(dict(recipient) if recipient else None)


def _filter_fields(rng: random.Random, tools: list[str]) -> list[tuple[str, str]]:
    candidates = [
        (path, "input") for tool in tools for path, _ in _INPUT_FIELDS[tool]
    ] + [
        ("ssn", "output"),
        ("address.city", "output"),
        ("address", "output"),
        ("missing", "input"),
        ("missing", "output"),
    ]
    picked = rng.sample(candidates, rng.randint(1, 2))
    return sorted(set(picked), key=picked.index)


def _faults(
    rng: random.Random, guardrails: tuple[Mapping[str, Any], ...]
) -> frozenset[str]:
    if rng.random() >= 0.15:
        return frozenset()
    options = ["task_creation", "recipient_lookup"]
    if any(g["$guardrailType"] == "custom" for g in guardrails):
        options.append("rules")
    return frozenset({rng.choice(options)})


# --- Verdicts and decisions ---


def _verdict_of(
    seed: int, heavy: bool = False
) -> Callable[[Mapping[str, Any], int], Outcome]:
    def verdict(request: Mapping[str, Any], count: int) -> Outcome:
        name = request["guardrailName"]
        tempers = (0.5, 0.8, 0.95) if heavy else (0.15, 0.4, 0.75)
        fails = random.Random(f"temper:{seed}:{name}").choice(tempers)
        rng = random.Random(
            f"verdict:{seed}:{name}:{request['scope']}:"
            f"{request['executionStage']}:{count}"
        )
        sent = [a["id"] for a in request.get("attachments") or []]
        roll = rng.random()
        if roll < 0.015:
            return http_error(rng.choice((500, 503)))
        if roll < 0.025:
            return http_error(429, '{"message": "Too many requests"}')
        if roll < 0.035:
            return timeout(name)
        if roll < 0.045:
            return connection_error()
        if roll < 0.065 and sent:
            return http_error(400, '{"message": "Bad file references"}')
        if roll < 0.075:
            return not_entitled()
        if roll < 0.085:
            return not_entitled(GuardrailValidationResultType.FEATURE_DISABLED, "")
        if roll < 0.1:
            return failed(
                "The provider failed.",
                error_type=GuardrailValidationErrorType.PROVIDER_ERROR,
            )
        if roll < 0.15 and sent:
            return GuardrailValidationResult.model_validate(
                {
                    "result": "passed",
                    "reason": "No readable content.",
                    "inspectedAttachmentIds": [],
                    "notEvaluatedReason": "noReadableFileContent",
                }
            )
        if rng.random() < fails:
            flagged = sent[:1] if sent and rng.random() < 0.6 else None
            return failed(f"{name}: Ada Lovelace", flagged=flagged)
        if sent and rng.random() < 0.3:
            return GuardrailValidationResult.model_validate(
                {
                    "result": "passed",
                    "reason": "No issues found.",
                    "inspectedAttachmentIds": sent[:1],
                }
            )
        return passed()

    return verdict


def _review_of(seed: int) -> Callable[[Any], Any]:
    def review_of(value: Any) -> Any:
        if not isinstance(value, WaitEscalation):
            return "yes"
        task = value.action
        assert isinstance(task, Task) and task.id is not None
        return decision(seed, task.id, task.data or {})

    return review_of


def decision(seed: int, task_id: int, data: Mapping[str, Any]) -> Task:
    """How the reviewer of task ``task_id`` decides, seeing the task's ``data``."""
    rng = random.Random(f"decision:{seed}:{task_id}")
    by = {"displayName": "Reviewer One", "emailAddress": "reviewer@parity.test"}
    roll = rng.random()
    if roll < 0.15:
        return Task(
            id=task_id,
            action="Reject",
            data={"Reason": "Not this customer."},
            status=2,
            completed_by_user=by,
        )
    if roll < 0.2:
        return Task(id=task_id, action="Reject", data={}, status=2)
    if roll < 0.26:
        return Task(id=task_id, action=None, data={}, status=2)
    if roll < 0.31:
        return Task(id=task_id, action=None, data={}, status=0, is_deleted=True)
    if roll < 0.36:
        action = rng.choice(("approve", "APPROVE", "reject", "REJECT"))
        return Task(id=task_id, action=action, data={}, status=2, completed_by_user=by)
    if roll < 0.6 or "ExecutionStage" not in data:
        return Task(id=task_id, action="Approve", data={}, status=2)
    output = data.get("ExecutionStage") == "PostExecution"
    shown = data.get("Outputs" if output else "Inputs")
    edit = rng.choices(
        (
            "object",
            "wrong type",
            "extra field",
            "not object",
            "not json",
            "empty",
            "cleared",
        ),
        (6, 1, 1, 1, 1, 1, 1),
    )[0]
    text = {
        "object": json.dumps(edited(shown, marker(task_id))),
        "wrong type": json.dumps(edited(shown, 7)),
        "extra field": json.dumps(_with_field(edited(shown, marker(task_id)))),
        "not object": json.dumps([marker(task_id)]),
        "not json": "not json {",
        "empty": '""',
        "cleared": "",
    }[edit]
    if rng.random() < 0.08:
        output = not output
    key = "ReviewedOutputs" if output else "ReviewedInputs"
    return Task(
        id=task_id, action="Approve", data={key: text}, status=2, completed_by_user=by
    )


def marker(task_id: int) -> str:
    """The text a reviewer's edit of task ``task_id`` puts in place."""
    return f"Edited in task {task_id}"


def _with_field(value: Any) -> Any:
    return {**value, "added": "by the reviewer"} if isinstance(value, dict) else value


def edited(shown: Any, text: Any) -> Any:
    """``shown`` with its first text replaced by ``text``."""
    if isinstance(shown, str):
        try:
            parsed = json.loads(shown)
        except ValueError:
            return text
        return edited(parsed, text) if isinstance(parsed, (dict, list)) else text
    if isinstance(shown, dict):
        result = dict(shown)
        for key, value in result.items():
            if isinstance(value, (str, dict, list)):
                result[key] = edited(value, text)
                return result
        return {**result, "edited": text}
    if isinstance(shown, list) and shown:
        return [edited(shown[0], text), *shown[1:]]
    return text


# --- Scenario ---


def _tool_output_of(current: Plan) -> Callable[[str, Mapping[str, Any]], Any]:
    table = {
        (c.tool, _key(c.args)): c.output for turn in current.turns for c in turn.calls
    }

    def output(tool: str, args: Mapping[str, Any]) -> Any:
        known = table.get((tool, _key(args)), None)
        if known is None:
            rng = random.Random(f"output:{current.seed}:{tool}:{_key(args)}")
            known = _output(rng, False)
        if known == SUSPEND:
            return f"confirmed: {interrupt({'confirm': tool})}"
        return json.loads(json.dumps(known))

    return output


def _key(args: Mapping[str, Any]) -> str:
    return json.dumps(args, sort_keys=True, default=str)


def scenario(current: Plan, name: str | None = None) -> Scenario:
    """The harness scenario of ``current``."""
    answers: list[AIMessage] = []
    number = 0
    for turn in current.turns:
        calls: list[dict[str, Any]] = []
        for c in turn.calls:
            number += 1
            calls.append(call(c.tool, json.loads(json.dumps(c.args)), f"c{number}"))
        answers.append(answer(*calls, text=turn.text))
    final: dict[str, Any] = {"answer": current.final_text}
    if current.final_file is not None:
        final["report"] = dict(current.final_file)
    answers.append(
        answer(call("end_execution", final, "end"), text=current.final_content)
    )
    agent_input: dict[str, Any] = {"task": "Find Ada Lovelace's account."}
    if current.reviewer:
        agent_input["reviewer"] = "lead@parity.test"
    if current.files:
        agent_input["cv"] = dict(CV)
    output_of = _tool_output_of(current)
    tool_outputs = {
        tool: tuple(partial(output_of, tool) for _ in range(16))
        for tool in current.tools
    }
    rule_seed = current.seed
    return Scenario(
        name=name or f"seed_{current.seed}",
        guardrails=tuple(json.loads(json.dumps(g)) for g in current.guardrails),
        answers=tuple(answers),
        tool_outputs=tool_outputs,
        agent_input=agent_input,
        prompt=current.prompt,
        for_evals=current.evals,
        tools=current.tools,
        output_schema=OUTPUT_WITH_FILE if current.final_file else None,
        world=World(
            verdict_of=_verdict_of(current.seed, current.heavy),
            review_of=_review_of(current.seed),
            task_creation_fails="task_creation" in current.faults,
            asset_value=(
                None if "recipient_lookup" in current.faults else "asset@parity.test"
            ),
            rule_fails=(
                (
                    lambda name, stage, count: (
                        random.Random(
                            f"rules:{rule_seed}:{name}:{stage}:{count}"
                        ).random()
                        < 0.5
                    )
                )
                if "rules" in current.faults
                else None
            ),
        ),
    )


def generate(seed: int) -> Scenario:
    """The random scenario of ``seed``."""
    return scenario(plan(seed))


# --- Shrinking ---


def smaller(current: Plan) -> Iterator[Plan]:
    """Every plan one step smaller than ``current``, the biggest steps first."""
    for index in range(len(current.guardrails)):
        yield replace(
            current,
            guardrails=current.guardrails[:index] + current.guardrails[index + 1 :],
        )
    for index in range(len(current.turns)):
        yield replace(current, turns=current.turns[:index] + current.turns[index + 1 :])
    for tool in current.tools:
        if len(current.tools) > 1 and not _used(current, tool):
            yield replace(current, tools=tuple(t for t in current.tools if t != tool))
    for t, turn in enumerate(current.turns):
        for index in range(len(turn.calls)):
            calls = turn.calls[:index] + turn.calls[index + 1 :]
            fewer = replace(turn, calls=calls, text=turn.text or ("" if calls else "x"))
            yield replace(
                current, turns=current.turns[:t] + (fewer,) + current.turns[t + 1 :]
            )
    if current.faults:
        yield replace(current, faults=frozenset())
    if current.files:
        yield replace(current, files=False, prompt=None)
    if current.final_file is not None:
        yield replace(current, final_file=None)
    if current.evals:
        yield replace(current, evals=False)
    if current.reviewer:
        yield replace(current, reviewer=False)
    for index, guardrail in enumerate(current.guardrails):
        for simpler in _simpler_guardrails(guardrail):
            yield replace(
                current,
                guardrails=current.guardrails[:index]
                + (simpler,)
                + current.guardrails[index + 1 :],
            )


def _realistic(candidate: Plan) -> bool:
    """Whether a model could answer as ``candidate`` scripts: no text-only answer
    right after another, since the next call forces a tool; files in tool-call
    arguments only when the job has them."""
    if any(
        not (earlier.calls or later.calls)
        for earlier, later in zip(candidate.turns, candidate.turns[1:], strict=False)
    ):
        return False
    if not candidate.files:
        return all(
            c.args.get("attachment", REPORT)["ID"] != CV_ID
            for turn in candidate.turns
            for c in turn.calls
        )
    return True


def _used(current: Plan, tool: str) -> bool:
    if any(c.tool == tool for turn in current.turns for c in turn.calls):
        return True
    return any(
        tool in (g.get("selector") or {}).get("matchNames", [])
        for g in current.guardrails
    )


def _simpler_guardrails(guardrail: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    selector = guardrail.get("selector") or {}
    scopes = selector.get("scopes", [])
    if len(scopes) > 1:
        for scope in scopes:
            narrowed = {**selector, "scopes": [scope]}
            if scope != "Tool":
                narrowed.pop("matchNames", None)
            if guardrail["action"]["$actionType"] == "filter" and scope != "Tool":
                continue
            yield {**guardrail, "selector": narrowed}
    names = selector.get("matchNames", [])
    if len(names) > 1 and guardrail["$guardrailType"] != "custom":
        for name in names:
            yield {**guardrail, "selector": {**selector, "matchNames": [name]}}
    rules = guardrail.get("rules") or []
    if len(rules) > 1:
        for index in range(len(rules)):
            yield {**guardrail, "rules": rules[:index] + rules[index + 1 :]}
    if not guardrail.get("enabledForEvals", True):
        yield {**guardrail, "enabledForEvals": True}


def shrink(start: Plan, fails: Callable[[Plan], bool], budget: int = 300) -> Plan:
    """The smallest plan reachable from ``start`` one step at a time that still
    ``fails``, trying at most ``budget`` plans."""
    current = start
    tried = 0
    progress = True
    while progress and tried < budget:
        progress = False
        for candidate in smaller(current):
            if not _realistic(candidate):
                continue
            tried += 1
            if fails(candidate):
                current = candidate
                progress = True
                break
            if tried >= budget:
                break
    return current


def describe(current: Plan) -> str:
    """A readable account of a plan."""
    lines = [
        f"seed {current.seed}: tools={list(current.tools)} files={current.files} "
        f"reviewer={current.reviewer} evals={current.evals} "
        f"prompt={current.prompt!r} faults={sorted(current.faults)} "
        f"heavy={current.heavy}",
    ]
    for number, turn in enumerate(current.turns, 1):
        calls = "; ".join(
            f"{c.tool}({json.dumps(dict(c.args))}) -> {json.dumps(c.output)}"
            for c in turn.calls
        )
        lines.append(f"turn {number}: text={turn.text!r} calls: {calls or '-'}")
    lines.append(
        f"final: {current.final_text!r} file={json.dumps(current.final_file)} "
        f"text={current.final_content!r}"
    )
    for guardrail in current.guardrails:
        lines.append("guardrail: " + json.dumps(guardrail, ensure_ascii=False))
    return "\n".join(lines)


__all__ = [
    "Call",
    "Plan",
    "Turn",
    "decision",
    "describe",
    "edited",
    "generate",
    "marker",
    "plan",
    "scenario",
    "shrink",
]
