"""Edge cases that need their own agent or service setup."""

from collections.abc import Callable
from typing import Any

import pytest
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from uipath_langchain.agent.react.agent import create_agent

from . import _harness
from ._harness import (
    LOOKUP,
    Scenario,
    answer,
    block,
    call,
    escalate,
    failed,
    finish,
    log,
    passed,
    review,
    run_scenario,
    validator,
)

_ONE = (answer(call(LOOKUP, {"name": "Ada"}, "c1")), finish())


Golden = Callable[[Any], None]


@pytest.mark.parametrize("kind", ["AssetUserEmail", "AssetGroupName"])
async def test_asset_recipient(monkeypatch: Any, kind: str, golden: Golden) -> None:
    calls: list[Any] = []

    async def fake(name: str, folder: str | None) -> str:
        calls.append((name, folder))
        return "asset@parity.test"

    monkeypatch.setattr(
        "uipath_langchain.agent.tools.escalation_recipient._resolve_asset", fake
    )
    golden(
        await run_scenario(
            Scenario(
                name="asset",
                guardrails=(
                    validator(
                        "PII",
                        ["Tool"],
                        escalate(
                            {"type": kind, "assetName": "Rev", "folderPath": "/Shared"}
                        ),
                        tools=[LOOKUP],
                    ),
                ),
                answers=_ONE,
                verdicts={"PII": (failed("Ada"),)},
                reviews=(review(),),
            )
        )
    )
    assert calls == [("Rev", None)]


async def test_asset_recipient_fails(monkeypatch: Any, golden: Golden) -> None:
    async def fake(name: str, folder: str | None) -> str:
        raise ValueError("Failed to resolve asset 'Rev'")

    monkeypatch.setattr(
        "uipath_langchain.agent.tools.escalation_recipient._resolve_asset", fake
    )
    golden(
        await run_scenario(
            Scenario(
                name="asset_fail",
                guardrails=(
                    validator(
                        "PII",
                        ["Tool"],
                        escalate(
                            {
                                "type": "AssetUserEmail",
                                "assetName": "Rev",
                                "folderPath": "/Shared",
                            }
                        ),
                        tools=[LOOKUP],
                    ),
                ),
                answers=_ONE,
                verdicts={"PII": (failed("Ada"),)},
                reviews=(review(),),
            )
        )
    )


@pytest.mark.parametrize(
    "guardrail",
    [
        validator("PII", ["Agent", "Llm", "Tool"], log(), tools=[LOOKUP]),
        validator("PII", ["Agent", "Llm", "Tool"], escalate(), tools=[LOOKUP]),
    ],
    ids=["log", "escalate"],
)
async def test_no_input_schema(
    monkeypatch: Any, guardrail: Any, golden: Golden
) -> None:
    original = create_agent

    def no_schema(*args: Any, **kwargs: Any) -> Any:
        kwargs["input_schema"] = None
        return original(*args, **kwargs)

    monkeypatch.setattr(_harness, "create_agent", no_schema)
    golden(
        await run_scenario(
            Scenario(
                name="no_schema",
                guardrails=(guardrail,),
                answers=_ONE,
                prompt="Find Ada.",
                verdicts={"PII": (failed("a"), failed("b"), failed("c"), failed("d"))},
                reviews=tuple(review() for _ in range(8)),
            )
        )
    )


async def test_mcp_display_name(monkeypatch: Any, golden: Golden) -> None:
    original = _harness._tools

    def tools(outputs: Any, calls: Any) -> Any:
        built = original(outputs, calls)
        for t in built:
            if t.name == LOOKUP:
                t.metadata = {"display_name": "Customer Lookup", "tool_type": "mcp"}
        return built

    monkeypatch.setattr(_harness, "_tools", tools)
    golden(
        await run_scenario(
            Scenario(
                name="mcp_display",
                guardrails=(
                    validator("PII", ["Tool"], escalate(), tools=["Customer Lookup"]),
                ),
                answers=_ONE,
                verdicts={"PII": (failed("Ada"), failed("out"))},
                reviews=(review(), review()),
            )
        )
    )


@pytest.mark.parametrize(
    "action", [log(), block(), escalate()], ids=["log", "block", "esc"]
)
async def test_tool_returns_command_with_tool_message(
    action: Any, golden: Golden
) -> None:
    out: Command[Any] = Command(
        update={
            "messages": [
                ToolMessage(content='{"name": "Ada", "ssn": "1"}', tool_call_id="c1")
            ]
        }
    )
    golden(
        await run_scenario(
            Scenario(
                name="command_output",
                guardrails=(validator("PII", ["Tool"], action, tools=[LOOKUP]),),
                answers=_ONE,
                tool_outputs={LOOKUP: (out,)},
                verdicts={"PII": (passed(), failed("Ada"))},
                reviews=(review(reviewed_outputs='{"name": "Grace"}'),),
            )
        )
    )


from ._harness import CV_ID, FILES  # noqa: E402

_CV = {"ID": CV_ID, "FullName": "cv.pdf", "MimeType": "application/pdf"}
_WITH_CV = {"task": "Screen the CV.", "cv": _CV}
_READ_CV = answer(
    call(FILES, {"attachment": {"ID": CV_ID}, "question": "Skills?"}, "c1")
)


@pytest.mark.parametrize(
    "name,scopes,tools,verdicts,edit",
    [
        (
            "tool_in",
            ["Tool"],
            [FILES],
            (failed("f", flagged=[CV_ID]),),
            {
                "reviewed_inputs": '{"attachment": {"ID": "%s"}, "question": "Edited"}'
                % CV_ID
            },
        ),
        (
            "tool_out",
            ["Tool"],
            [FILES],
            (passed(), failed("f", flagged=[CV_ID])),
            {"reviewed_outputs": '{"text": "edited"}'},
        ),
        (
            "llm_out",
            ["Llm"],
            None,
            (passed(), failed("f", flagged=[CV_ID])),
            {"reviewed_outputs": '{"read_file": {"question": "Edited"}}'},
        ),
        (
            "llm_in",
            ["Llm"],
            None,
            (failed("f", flagged=[CV_ID]),),
            {"reviewed_inputs": '{"User prompt": "Task: x"}'},
        ),
        (
            "agent_out",
            ["Agent"],
            None,
            (passed(), failed("f", flagged=[CV_ID])),
            {"reviewed_outputs": '{"answer": "edited"}'},
        ),
    ],
)
async def test_files_escalate_edits(
    name, scopes, tools, verdicts, edit, golden: Golden
) -> None:
    golden(
        await run_scenario(
            Scenario(
                name=f"probe_files_esc_{name}",
                guardrails=(
                    validator(
                        "Files", scopes, escalate(), tools=tools, detection_scope="Both"
                    ),
                ),
                answers=(_READ_CV, finish(f'{{"ID": "{CV_ID}"}}')),
                agent_input=_WITH_CV,
                tool_outputs={
                    FILES: (f'{{"file": {{"ID": "{CV_ID}"}}, "text": "x"}}',)
                },
                verdicts={"Files": verdicts},
                reviews=(review(**edit), review(), review()),
            )
        )
    )
