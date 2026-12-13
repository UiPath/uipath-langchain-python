"""Which files the legacy path sends with each check, and what it does with them."""

from typing import Any

from ._harness import CV_ID, Observation, run_scenario
from ._scenarios import BY_NAME

NODES = "uipath_langchain.agent.guardrails.guardrail_nodes"


async def legacy(name: str) -> Observation:
    return await run_scenario("legacy", BY_NAME[name])


def files_sent(observation: Observation) -> list[tuple[str, str, list[str] | None]]:
    def names(request: dict[str, Any]) -> list[str] | None:
        attachments = request.get("attachments")
        if attachments is None:
            return None
        return [a["fileName"] for a in attachments]

    return [
        (f"{r['scope']} {r['executionStage']}", r["guardrailName"], names(r))
        for r in observation.requests
    ]


async def test_each_stage_sends_the_files_its_payload_holds() -> None:
    observation = await legacy("files_every_stage_both")

    assert files_sent(observation) == [
        ("Agent preExecution", "Files", ["cv.pdf"]),
        ("Llm preExecution", "Files", ["cv.pdf"]),
        ("Llm postExecution", "Files", ["cv.pdf"]),
        ("Tool preExecution", "Tool files", ["cv.pdf"]),
        ("Tool postExecution", "Tool files", []),
        ("Llm preExecution", "Files", []),
        ("Llm postExecution", "Files", []),
        ("Agent postExecution", "Files", []),
    ]
    attachment = observation.requests[0]["attachments"][0]
    assert attachment["id"] == CV_ID


async def test_an_llm_input_check_does_not_send_a_file_it_sent_before() -> None:
    observation = await legacy("files_llm_input_not_resent")

    assert [names for stage, _, names in files_sent(observation) if "pre" in stage] == [
        ["cv.pdf"],
        [],
    ]


async def test_an_llm_input_check_sends_again_a_file_the_service_did_not_read() -> None:
    observation = await legacy("files_llm_input_unread_resent")

    assert [names for stage, _, names in files_sent(observation) if "pre" in stage] == [
        ["cv.pdf"],
        ["cv.pdf"],
    ]


async def test_a_block_names_the_flagged_files() -> None:
    observation = await legacy("files_block_names_flagged_files")

    assert observation.error is not None
    assert observation.error["detail"] == (
        "Execution was blocked by guardrail [Files], with reason: Not allowed.\n"
        "Flagged files: cv.pdf"
    )


async def test_rejected_file_references_are_retried_as_text() -> None:
    observation = await legacy("files_rejected_retried_as_text")

    assert files_sent(observation) == [
        ("Agent preExecution", "Files", ["cv.pdf"]),
        ("Agent preExecution", "Files", None),
        ("Agent postExecution", "Files", []),
    ]
    assert observation.logs == [
        (
            NODES,
            "WARNING",
            "Guardrail 'Files' rejected the attachment references (HTTP 400); "
            "re-evaluating without attachments.",
        )
    ]
    assert observation.error is None


async def test_rejected_files_with_no_text_end_the_run() -> None:
    observation = await legacy("files_only_check_rejected")

    assert observation.requests[0]["input"] == "[no text content]"
    detail = (
        "Guardrail 'Files': the service rejected the files, and there is no text to "
        "check without them."
    )
    assert observation.error == {
        "code": "AGENT_RUNTIME.TERMINATION_GUARDRAIL_ERROR",
        "title": "The guardrail could not check the files",
        "detail": detail,
        "category": "User",
        "status": 400,
    }
    assert observation.logs == [
        (NODES, "ERROR", f"Failed to evaluate guardrail 'Files': {detail}")
    ]


async def test_the_task_lists_the_files_the_check_sent() -> None:
    observation = await legacy("files_escalate_task_lists_files")

    shown = observation.tasks[0]["data"]["Inputs"]
    assert shown.startswith('{"Files": {"cv.pdf": "https://cloud.uipath.test/')
    assert shown.endswith(
        f'/{CV_ID}?name=cv%2Epdf"}}, "Input": "Task: Screen the CV."}}'
    )
