"""What an LLM-scope guardrail reads: the model's new input and its answer."""

import json
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from uipath_langchain.agent.messages.guardrail_payloads import (
    answer_payload,
    input_payload,
    message_text,
    new_input,
)


def _calls(*args: dict[str, Any], name: str = "lookup") -> list[dict[str, Any]]:
    return [
        {"name": name, "args": a, "id": f"c{index}"} for index, a in enumerate(args)
    ]


def _turn(*results: str) -> list[BaseMessage]:
    calls = _calls(*({"query": r} for r in results))
    return [
        SystemMessage("system prompt"),
        HumanMessage("find the contacts"),
        AIMessage("", tool_calls=calls),
        *(
            ToolMessage(result, tool_call_id=call["id"])
            for result, call in zip(results, calls, strict=True)
        ),
    ]


class TestAnswerPayload:
    def test_a_text_answer_is_its_text(self) -> None:
        assert answer_payload(AIMessage("The review moved to Friday.")) == (
            "The review moved to Friday."
        )

    def test_an_answer_with_only_tool_calls_is_their_arguments(self) -> None:
        answer = AIMessage(
            "", tool_calls=_calls({"name": "Jane Doe"}, {"name": "John Roe"})
        )

        assert answer_payload(answer) == json.dumps(
            [{"name": "Jane Doe"}, {"name": "John Roe"}]
        )

    def test_the_text_comes_first_on_its_own_line(self) -> None:
        answer = AIMessage(
            "I'll look up both contacts.",
            tool_calls=_calls({"name": "Jane Doe"}, {"name": "John Roe"}),
        )

        assert answer_payload(answer) == (
            'I\'ll look up both contacts.\n[{"name": "Jane Doe"}, {"name": "John Roe"}]'
        )

    def test_the_structured_output_and_a_delegation_are_tool_calls(self) -> None:
        output = AIMessage(
            "",
            tool_calls=_calls(
                {"reply": "Moved to Friday.", "contact": "jane.doe@example.com"},
                name="end_execution",
            ),
        )
        delegation = AIMessage(
            "",
            tool_calls=_calls(
                {"description": "Remind Jane", "subagent_type": "general-purpose"},
                name="task",
            ),
        )

        assert answer_payload(output) == (
            '[{"reply": "Moved to Friday.", "contact": "jane.doe@example.com"}]'
        )
        assert answer_payload(delegation) == (
            '[{"description": "Remind Jane", "subagent_type": "general-purpose"}]'
        )

    def test_an_empty_answer_has_nothing_to_check(self) -> None:
        assert answer_payload(AIMessage("")) == ""


class TestNewInput:
    def test_before_the_first_answer_it_is_the_users_input(self) -> None:
        messages = [SystemMessage("system prompt"), HumanMessage("hi")]

        assert new_input(messages) == [messages[1]]
        assert input_payload(messages) == "hi"

    def test_after_a_tool_call_it_is_the_tool_result(self) -> None:
        messages = _turn("jane.doe@example.com")

        assert new_input(messages) == [messages[-1]]
        assert input_payload(messages) == "jane.doe@example.com"

    def test_parallel_results_are_joined(self) -> None:
        messages = _turn("jane.doe@example.com", "john.roe@example.com")

        assert new_input(messages) == messages[-2:]
        assert input_payload(messages) == "jane.doe@example.com\njohn.roe@example.com"

    def test_nothing_is_new_right_after_an_answer(self) -> None:
        messages = [HumanMessage("hi"), AIMessage("hello")]

        assert new_input(messages) == []
        assert input_payload(messages) == ""

    def test_an_earlier_turns_input_is_not_read_again(self) -> None:
        messages = [
            HumanMessage("Hi, I'm jane.doe@example.com."),
            AIMessage("Hello Jane, how can I help?"),
            HumanMessage("What's the weather tomorrow?"),
        ]

        assert input_payload(messages) == "What's the weather tomorrow?"

    def test_empty_results_add_no_line(self) -> None:
        assert input_payload(_turn("", "john.roe@example.com")) == (
            "john.roe@example.com"
        )


class TestMessageText:
    def test_text_parts_of_a_list_are_read_and_other_parts_skipped(self) -> None:
        message = HumanMessage(
            [
                {"type": "text", "text": "compare these"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,"}},
                "and this",
            ]
        )

        assert message_text(message) == "compare these\nand this"
