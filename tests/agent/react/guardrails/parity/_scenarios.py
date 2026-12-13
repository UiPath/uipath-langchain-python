"""The low-code guardrail scenarios both guardrail paths must run the same way.

Each scenario names the plan rows (``Design Documents/AL-776-plan.md``, section 4)
it covers.
"""

from typing import Any

from langgraph.types import Command, interrupt
from uipath.core.guardrails import (
    GuardrailValidationErrorType,
    GuardrailValidationResultType,
)

from ._harness import (
    CV_ID,
    FILES,
    LOOKUP,
    NOTIFY,
    Scenario,
    always_rule,
    answer,
    block,
    call,
    connection_error,
    custom,
    escalate,
    failed,
    filter_fields,
    finish,
    http_error,
    log,
    not_entitled,
    passed,
    review,
    timeout,
    validator,
    word_rule,
)

CV = {"ID": CV_ID, "FullName": "cv.pdf", "MimeType": "application/pdf"}

_LOOKUP_ADA = answer(call(LOOKUP, {"name": "Ada"}, "c1"))
_ONE_TOOL_TURN = (_LOOKUP_ADA, finish())


def _scope_scenarios() -> list[Scenario]:
    """A built-in validator with Block and Log at every scope and stage."""
    stages: list[tuple[str, list[str], list[str] | None, int]] = [
        # name, scopes, tools, index of the request that fails
        ("agent_input", ["Agent"], None, 0),
        ("agent_output", ["Agent"], None, 1),
        ("llm_input", ["Llm"], None, 0),
        ("llm_output", ["Llm"], None, 1),
        ("tool_input", ["Tool"], [LOOKUP], 0),
        ("tool_output", ["Tool"], [LOOKUP], 1),
    ]
    scenarios = []
    for stage, scopes, tools, failing in stages:
        for action_name, action in (("block", block("PII found.")), ("log", log())):
            guardrail = validator("PII", scopes, action, tools=tools)
            scenarios.append(
                Scenario(
                    name=f"{stage}_{action_name}_pass",
                    guardrails=(guardrail,),
                    answers=_ONE_TOOL_TURN,
                    rows=("A1", "B1", "C1", "B8"),
                )
            )
            outcomes = (*(passed(),) * failing, failed("Person: Ada Lovelace"))
            scenarios.append(
                Scenario(
                    name=f"{stage}_{action_name}_violation",
                    guardrails=(guardrail,),
                    answers=_ONE_TOOL_TURN,
                    verdicts={"PII": outcomes},
                    rows=("A1", "B1", "C1", "D2"),
                )
            )
    return scenarios


def _order_scenarios() -> list[Scenario]:
    two_log = (
        validator("First check", ["Llm", "Agent"], log("Info")),
        validator("Second check", ["Llm", "Agent"], log("Error")),
    )
    return [
        Scenario(
            name="two_guardrails_one_stage",
            guardrails=two_log,
            answers=_ONE_TOOL_TURN,
            verdicts={
                "First check": tuple(failed("first") for _ in range(6)),
                "Second check": tuple(failed("second") for _ in range(6)),
            },
            rows=("A2", "D2"),
        ),
        Scenario(
            name="several_tool_calls_one_answer",
            guardrails=(validator("PII", ["Tool"], log(), tools=[LOOKUP]),),
            answers=(
                answer(
                    call(LOOKUP, {"name": "Ada"}, "c1"),
                    call(NOTIFY, {"message": "Found Ada."}, "c2"),
                    call(LOOKUP, {"name": "Grace"}, "c3"),
                ),
                finish(),
            ),
            verdicts={"PII": (passed(), passed(), failed("Grace"), passed())},
            tool_outputs={LOOKUP: ("Ada: 1815", "Grace: 1906")},
            rows=("A3",),
        ),
        Scenario(
            name="same_tool_twice_block_second",
            guardrails=(validator("PII", ["Tool"], block(), tools=[LOOKUP]),),
            answers=(
                answer(
                    call(LOOKUP, {"name": "Ada"}, "c1"),
                    call(LOOKUP, {"name": "Grace"}, "c2"),
                ),
                finish(),
            ),
            verdicts={"PII": (passed(), passed(), failed("Grace"))},
            rows=("A3", "D2"),
        ),
    ]


def _rule_scenarios() -> list[Scenario]:
    """Custom rules on Tool input and output with Block, Log and Filter."""
    secret_note = word_rule("note", "input", "contains", "secret")
    ssn_output = word_rule("ssn", "output", "isNotEmpty", None)
    record = '{"name": "Ada", "ssn": "123-45-6789"}'
    noted = answer(call(LOOKUP, {"name": "Ada", "note": "secret plan"}, "c1"))
    scenarios = [
        Scenario(
            name=f"rule_tool_input_{name}",
            guardrails=(custom("Secret note", LOOKUP, [secret_note], action),),
            answers=(noted, finish()),
            rows=("D3",) if name == "filter" else ("C1",),
        )
        for name, action in (
            ("block", block("Secret note.")),
            ("log", log()),
            ("filter", filter_fields(("note", "input"))),
        )
    ]
    scenarios += [
        Scenario(
            name=f"rule_tool_output_{name}",
            guardrails=(custom("SSN out", LOOKUP, [ssn_output], action),),
            answers=_ONE_TOOL_TURN,
            tool_outputs={LOOKUP: (record,)},
            rows=("D3",) if name == "filter" else ("C1",),
        )
        for name, action in (
            ("block", block("SSN in output.")),
            ("log", log()),
            ("filter", filter_fields(("ssn", "output"))),
        )
    ]
    scenarios.append(
        Scenario(
            name="rule_tool_input_pass",
            guardrails=(custom("Secret note", LOOKUP, [secret_note], block()),),
            answers=_ONE_TOOL_TURN,
            rows=("C1",),
        )
    )
    scenarios.append(
        Scenario(
            name="empty_tool_outputs",
            guardrails=(
                custom("Every output", LOOKUP, [always_rule("output")], log()),
                validator("PII", ["Tool"], log(), tools=[LOOKUP]),
            ),
            answers=(
                answer(
                    call(LOOKUP, {"name": "a"}, "c1"),
                    call(LOOKUP, {"name": "b"}, "c2"),
                    call(LOOKUP, {"name": "c"}, "c3"),
                    call(LOOKUP, {"name": "d"}, "c4"),
                ),
                finish(),
            ),
            tool_outputs={
                LOOKUP: ("", "[]", "{}", Command(update={"messages": []}), "late")
            },
            rows=("B4", "B3"),
        )
    )
    return scenarios


def _payload_scenarios() -> list[Scenario]:
    every_action = (
        validator("With block", ["Tool"], block(), tools=[LOOKUP]),
        validator("With log", ["Tool"], log(), tools=[LOOKUP]),
        validator(
            "With filter", ["Tool"], filter_fields(("note", "input")), tools=[LOOKUP]
        ),
        validator("With escalate", ["Tool"], escalate(), tools=[LOOKUP]),
    )
    return [
        Scenario(
            name="tool_payload_text",
            guardrails=(validator("PII", ["Tool"], log(), tools=[LOOKUP]),),
            answers=(
                answer(
                    call(LOOKUP, {"name": "Zoë", "urgent": True}, "c1"),
                    call(LOOKUP, {"name": "Ada"}, "c2"),
                ),
                finish(),
            ),
            tool_outputs={LOOKUP: ('{"a": 1, "ok": true}', "hello")},
            rows=("B2", "B3"),
        ),
        Scenario(
            name="agent_payload_text",
            guardrails=(validator("PII", ["Agent"], log()),),
            answers=(finish("Ada was born in 1815."),),
            rows=("B5", "B6"),
        ),
        Scenario(
            name="agent_input_list_content",
            guardrails=(validator("PII", ["Agent"], log()),),
            answers=(finish(),),
            prompt=[{"type": "text", "text": "Look up Ada."}],
            rows=("B5",),
        ),
        Scenario(
            name="agent_input_empty",
            guardrails=(validator("PII", ["Agent"], log()),),
            answers=(finish(),),
            prompt="",
            rows=("B7",),
        ),
        Scenario(
            name="termination_mode_per_action",
            guardrails=every_action,
            answers=_ONE_TOOL_TURN,
            rows=("B8",),
        ),
    ]


def _escalate_scenarios() -> list[Scenario]:
    stages: list[tuple[str, list[str], list[str] | None, int, dict[str, str]]] = [
        ("agent_input", ["Agent"], None, 0, {"reviewed_inputs": '"Find Grace."'}),
        (
            "agent_output",
            ["Agent"],
            None,
            1,
            {"reviewed_outputs": '{"answer": "Edited by the reviewer."}'},
        ),
        (
            "llm_input",
            ["Llm"],
            None,
            0,
            {"reviewed_inputs": '{"User prompt": "Task: Find Grace."}'},
        ),
        (
            "llm_output",
            ["Llm"],
            None,
            1,
            {"reviewed_outputs": '{"lookup_customer": {"name": "Grace"}}'},
        ),
        ("tool_input", ["Tool"], [LOOKUP], 0, {"reviewed_inputs": '{"name": "Grace"}'}),
        ("tool_output", ["Tool"], [LOOKUP], 1, {"reviewed_outputs": "Grace: 1906"}),
    ]
    scenarios = []
    for stage, scopes, tools, failing, edit in stages:
        guardrail = validator("PII", scopes, escalate(), tools=tools)
        verdicts = {"PII": (*(passed(),) * failing, failed("Person: Ada Lovelace"))}
        for outcome, task in (
            ("approve", review()),
            ("approve_edit", review(**edit)),
            ("reject_reason", review("Reject", reason="Not this customer.")),
            ("reject_no_reason", review("Reject")),
            ("missing_outcome", review(None, by=None)),
        ):
            scenarios.append(
                Scenario(
                    name=f"escalate_{stage}_{outcome}",
                    guardrails=(guardrail,),
                    answers=_ONE_TOOL_TURN,
                    verdicts=verdicts,
                    reviews=(task,),
                    tool_outputs={LOOKUP: ("Ada: 1815",)},
                    rows=("E1", "E2", "E4", "E5", "E6"),
                )
            )
    pending = Scenario(
        name="escalate_tool_input_pending",
        guardrails=(validator("PII", ["Tool"], escalate(), tools=[LOOKUP]),),
        answers=_ONE_TOOL_TURN,
        verdicts={"PII": (failed("Ada"),)},
        rows=("E1", "E2"),
    )
    argument_recipient = Scenario(
        name="escalate_argument_recipient",
        guardrails=(
            validator(
                "PII",
                ["Agent"],
                escalate({"type": "ArgumentEmail", "argumentName": "reviewer"}),
            ),
        ),
        answers=(finish(),),
        verdicts={"PII": (failed("Ada"),)},
        agent_input={"task": "Find Ada.", "reviewer": "lead@parity.test"},
        reviews=(review(),),
        rows=("E3",),
    )
    filter_then_escalate = Scenario(
        name="filter_then_escalate_tool_input",
        guardrails=(
            custom(
                "Secret note",
                LOOKUP,
                [word_rule("note", "input", "contains", "secret")],
                filter_fields(("note", "input")),
            ),
            validator("PII", ["Tool"], escalate(), tools=[LOOKUP]),
        ),
        answers=(
            answer(call(LOOKUP, {"name": "Ada", "note": "secret"}, "c1")),
            finish(),
        ),
        verdicts={"PII": (failed("Ada"),)},
        reviews=(review(),),
        rows=("D3", "E2", "A2"),
    )
    edit_then_second = Scenario(
        name="escalate_edit_then_second_guardrail",
        guardrails=(
            validator("PII", ["Tool"], escalate(), tools=[LOOKUP]),
            validator(
                "Judge", ["Tool"], log(), tools=[LOOKUP], validator_type="llm_as_judge"
            ),
        ),
        answers=_ONE_TOOL_TURN,
        verdicts={"PII": (failed("Ada"),), "Judge": (failed("still a person"),)},
        reviews=(review(reviewed_inputs='{"name": "Grace", "note": "edited"}'),),
        rows=("A2", "E6"),
    )

    def suspend(args: dict[str, Any]) -> Any:
        return f"confirmed: {interrupt({'confirm': args['name']})}"

    suspending_tool = Scenario(
        name="suspending_tool_behind_input_escalate",
        guardrails=(validator("PII", ["Tool"], escalate(), tools=[LOOKUP]),),
        answers=_ONE_TOOL_TURN,
        verdicts={"PII": (failed("Ada"),)},
        tool_outputs={LOOKUP: (suspend, suspend)},
        reviews=(review(), "yes"),
        rows=("A5",),
    )
    unapplied = [
        Scenario(
            name="escalate_llm_input_edit_unmapped",
            guardrails=(validator("PII", ["Llm"], escalate()),),
            answers=_ONE_TOOL_TURN,
            verdicts={"PII": (failed("Ada"),)},
            reviews=(review(reviewed_inputs='{"Elsewhere": "x"}'),),
            rows=("E7",),
        ),
        Scenario(
            name="escalate_llm_output_edit_empty",
            guardrails=(validator("PII", ["Llm"], escalate()),),
            answers=(answer(text="Ada is in the CRM."),),
            verdicts={"PII": (passed(), failed("Ada"))},
            reviews=(review(reviewed_outputs='""'),),
            rows=("E7",),
        ),
    ]
    return [
        *scenarios,
        *unapplied,
        pending,
        argument_recipient,
        filter_then_escalate,
        edit_then_second,
        suspending_tool,
    ]


def _error_scenarios() -> list[Scenario]:
    tool_pii = validator("PII", ["Tool"], block(), tools=[LOOKUP])
    llm_pii = validator("PII", ["Llm"], log())
    agent_pii = validator("PII", ["Agent"], block())
    provider = GuardrailValidationErrorType.PROVIDER_ERROR
    return [
        Scenario(
            name="service_http_500",
            guardrails=(tool_pii,),
            answers=_ONE_TOOL_TURN,
            verdicts={"PII": (http_error(500),)},
            rows=("C2",),
        ),
        Scenario(
            name="service_http_400_text",
            guardrails=(tool_pii,),
            answers=_ONE_TOOL_TURN,
            verdicts={"PII": (http_error(400, '{"message": "Bad input"}'),)},
            rows=("C2",),
        ),
        Scenario(
            name="service_timeout",
            guardrails=(llm_pii,),
            answers=_ONE_TOOL_TURN,
            verdicts={"PII": (timeout("PII"),)},
            rows=("C2",),
        ),
        Scenario(
            name="service_connection_error",
            guardrails=(agent_pii,),
            answers=_ONE_TOOL_TURN,
            verdicts={"PII": (connection_error(),)},
            rows=("C2",),
        ),
        Scenario(
            name="entitlements_missing",
            guardrails=(agent_pii,),
            answers=_ONE_TOOL_TURN,
            verdicts={"PII": (not_entitled(),)},
            rows=("C1",),
        ),
        Scenario(
            name="feature_disabled",
            guardrails=(llm_pii,),
            answers=_ONE_TOOL_TURN,
            verdicts={
                "PII": (
                    not_entitled(GuardrailValidationResultType.FEATURE_DISABLED, ""),
                )
            },
            rows=("C1",),
        ),
        Scenario(
            name="fail_closed_log",
            guardrails=(llm_pii,),
            answers=_ONE_TOOL_TURN,
            verdicts={"PII": (failed("Provider down.", error_type=provider),)},
            rows=("C5",),
        ),
        Scenario(
            name="fail_closed_escalate",
            guardrails=(validator("PII", ["Tool"], escalate(), tools=[LOOKUP]),),
            answers=_ONE_TOOL_TURN,
            verdicts={"PII": (failed("Provider down.", error_type=provider),)},
            reviews=(review(),),
            rows=("C5", "E2"),
        ),
        Scenario(
            name="fail_closed_block",
            guardrails=(tool_pii,),
            answers=_ONE_TOOL_TURN,
            verdicts={"PII": (failed("Provider down.", error_type=provider),)},
            rows=("C5",),
        ),
        Scenario(
            name="unknown_guardrail_and_action",
            guardrails=(
                {"$guardrailType": "unknown", "raw": {"name": "Future"}},
                validator("Odd action", ["Agent"], {"$actionType": "unknown"}),
                validator("No tools", ["Tool"], block()),
            ),
            answers=_ONE_TOOL_TURN,
            rows=("C7",),
        ),
        Scenario(
            name="filter_on_llm_scope",
            guardrails=(validator("PII", ["Llm"], filter_fields(("x", "input"))),),
            answers=_ONE_TOOL_TURN,
            verdicts={"PII": (failed("Ada"),)},
            rows=("D4",),
        ),
        *[
            Scenario(
                name=f"invalid_custom_disabled_for_evals_{'eval' if evals else 'run'}",
                guardrails=(
                    custom(
                        "Wrong scope",
                        LOOKUP,
                        [always_rule("input")],
                        block(),
                        scopes=("Tool", "Llm"),
                        enabled_for_evals=False,
                    ),
                ),
                answers=_ONE_TOOL_TURN,
                for_evals=evals,
                rows=("C6", "G2"),
            )
            for evals in (False, True)
        ],
        *[
            Scenario(
                name=f"disabled_for_evals_{'eval' if evals else 'run'}",
                guardrails=(
                    validator("PII", ["Agent"], block(), enabled_for_evals=False),
                ),
                answers=_ONE_TOOL_TURN,
                verdicts={"PII": (failed("Ada"),)},
                for_evals=evals,
                rows=("G2",),
            )
            for evals in (False, True)
        ],
    ]


def _file_scenarios() -> list[Scenario]:
    with_cv = {"task": "Screen the CV.", "cv": CV}
    read_cv = answer(
        call(FILES, {"attachment": {"ID": CV_ID}, "question": "Skills?"}, "c1")
    )
    return [
        Scenario(
            name="files_every_stage_both",
            guardrails=(
                validator("Files", ["Agent", "Llm"], log(), detection_scope="Both"),
                validator(
                    "Tool files", ["Tool"], log(), tools=[FILES], detection_scope="Both"
                ),
            ),
            answers=(read_cv, finish()),
            agent_input=with_cv,
            tool_outputs={FILES: ("Python, LangGraph",)},
            rows=("B9", "B10", "B11"),
        ),
        Scenario(
            name="files_llm_input_not_resent",
            guardrails=(validator("Files", ["Llm"], log(), detection_scope="Files"),),
            answers=(read_cv, finish()),
            agent_input=with_cv,
            rows=("B11",),
        ),
        Scenario(
            name="files_llm_input_unread_resent",
            guardrails=(validator("Files", ["Llm"], log(), detection_scope="Files"),),
            answers=(read_cv, finish()),
            agent_input=with_cv,
            verdicts={"Files": (passed("Not evaluated: no supported file."),)},
            rows=("B11",),
        ),
        Scenario(
            name="files_block_names_flagged_files",
            guardrails=(
                validator("Files", ["Agent"], block(), detection_scope="Files"),
            ),
            answers=(finish(),),
            agent_input=with_cv,
            verdicts={"Files": (failed("Bad file.", flagged=[CV_ID]),)},
            rows=("D1",),
        ),
        Scenario(
            name="files_rejected_retried_as_text",
            guardrails=(validator("Files", ["Agent"], log(), detection_scope="Both"),),
            answers=(finish(),),
            agent_input=with_cv,
            verdicts={"Files": (http_error(400, '{"message": "Bad refs"}'),)},
            rows=("C2", "B9"),
        ),
        Scenario(
            name="files_only_check_rejected",
            guardrails=(validator("Files", ["Llm"], log(), detection_scope="Files"),),
            answers=(finish(),),
            agent_input=with_cv,
            prompt="",
            verdicts={"Files": (http_error(400, '{"message": "Bad refs"}'),)},
            rows=("C4",),
        ),
        Scenario(
            name="files_escalate_task_lists_files",
            guardrails=(
                validator("Files", ["Agent"], escalate(), detection_scope="Both"),
            ),
            answers=(finish(),),
            agent_input=with_cv,
            verdicts={"Files": (failed("Bad file.", flagged=[CV_ID]),)},
            reviews=(review(),),
            rows=("E8", "B9"),
        ),
    ]


SCENARIOS: list[Scenario] = [
    *_scope_scenarios(),
    *_order_scenarios(),
    *_rule_scenarios(),
    *_payload_scenarios(),
    *_escalate_scenarios(),
    *_error_scenarios(),
    *_file_scenarios(),
]

BY_NAME: dict[str, Scenario] = {scenario.name: scenario for scenario in SCENARIOS}
assert len(BY_NAME) == len(SCENARIOS), "scenario names must be unique"
