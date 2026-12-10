"""What an LLM-scope guardrail reads: the model's new input and its answer."""

import json
from typing import Any, cast

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)

from uipath_langchain.agent.messages.guardrail_payloads import (
    answer_payload,
    apply_answer_edit,
    apply_input_edit,
    apply_text_edit,
    input_payload,
    message_text,
    new_input,
    with_tool_calls,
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

    def test_arguments_keep_their_characters(self) -> None:
        answer = AIMessage("", tool_calls=_calls({"name": "José Müller"}))

        assert answer_payload(answer) == '[{"name": "José Müller"}]'

    def test_json_string_arguments_are_read_as_their_object(self) -> None:
        answer = AIMessage("")
        answer.tool_calls = cast(
            list[ToolCall],
            [
                {"name": "lookup", "args": '{"query": "jane@x.com"}', "id": "c0"},
                {"name": "lookup", "args": "not json", "id": "c1"},
                {"name": "lookup", "args": '["jane@x.com"]', "id": "c2"},
            ],
        )

        assert answer_payload(answer) == '[{"query": "jane@x.com"}]'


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

    def test_a_part_that_is_neither_text_nor_media_is_read_as_its_json(self) -> None:
        part = {"type": "citation", "title": "Café menu"}
        message = HumanMessage([{"type": "text", "text": "see"}, part])

        assert (
            message_text(message) == 'see\n{"type": "citation", "title": "Café menu"}'
        )


class TestReasoning:
    def test_reasoning_outside_an_answer_is_read_as_its_json(self) -> None:
        part = {"type": "thinking", "thinking": "jane@x.com"}

        assert message_text(HumanMessage([part])) == json.dumps(part)

    def test_bedrock_reasoning_is_skipped(self) -> None:
        answer = AIMessage(
            [
                {
                    "type": "reasoning_content",
                    "reasoning_content": {"text": "jane@x.com", "signature": "s"},
                },
                {"type": "text", "text": "Done."},
            ]
        )

        assert answer_payload(answer) == "Done."

    def test_reasoning_wrapped_as_non_standard_is_skipped(self) -> None:
        wrapped = {
            "type": "non_standard",
            "value": {"type": "thinking", "thinking": "jane@x.com", "signature": "s"},
        }
        answer = AIMessage([wrapped, {"type": "text", "text": "Done."}])

        assert answer_payload(answer) == "Done."

    def test_another_non_standard_part_is_read_as_its_json(self) -> None:
        part = {"type": "non_standard", "value": {"type": "citation", "title": "x"}}

        assert message_text(HumanMessage([part])) == json.dumps(part)


class TestApplyInputEdit:
    def test_each_new_message_takes_back_its_own_lines(self) -> None:
        messages = _turn("Jane is jane@x.com", "John is john@x.com")

        assert apply_input_edit(messages, "Jane is [email]\nJohn is [email]")

        assert [m.content for m in messages[-2:]] == [
            "Jane is [email]",
            "John is [email]",
        ]

    def test_a_multi_line_result_takes_back_as_many_lines(self) -> None:
        messages = _turn("Jane\njane@x.com", "John")

        assert apply_input_edit(messages, "Jane\n[email]\nJohn")

        assert [m.content for m in messages[-2:]] == ["Jane\n[email]", "John"]

    def test_a_text_block_keeps_its_other_keys(self) -> None:
        block = {"type": "text", "text": "mail jane@x.com", "id": "b1"}
        image = {"type": "image_url", "image_url": {"url": "data:,"}}
        messages: list[BaseMessage] = [HumanMessage([block, image])]

        assert apply_input_edit(messages, "mail [email]")

        assert messages[0].content == [{**block, "text": "mail [email]"}, image]

    def test_an_edit_that_changes_the_line_count_is_not_applied(self) -> None:
        messages = _turn("Jane is jane@x.com", "John")

        assert not apply_input_edit(messages, "[redacted]")

        assert [m.content for m in messages[-2:]] == ["Jane is jane@x.com", "John"]

    def test_an_edit_of_a_part_read_as_json_is_not_applied(self) -> None:
        part = {"type": "citation", "title": "jane@x.com"}
        messages: list[BaseMessage] = [HumanMessage([part])]

        assert not apply_input_edit(
            messages, '{"type": "citation", "title": "[email]"}'
        )

        assert messages[0].content == [part]

    def test_an_edit_of_a_json_part_beside_text_is_not_applied(self) -> None:
        text = {"type": "text", "text": "see"}
        part = {"type": "citation", "title": "jane@x.com"}
        messages: list[BaseMessage] = [HumanMessage([text, part])]

        assert not apply_input_edit(
            messages, 'see\n{"type": "citation", "title": "[email]"}'
        )

        assert messages[0].content == [text, part]

    def test_an_unchanged_edit_changes_nothing(self) -> None:
        messages = _turn("Jane", "John")

        assert apply_input_edit(messages, "Jane\nJohn")

    def test_a_single_message_takes_any_number_of_lines(self) -> None:
        messages: list[BaseMessage] = [HumanMessage("Hello\nmail jane@x.com")]

        assert apply_input_edit(messages, "Hello, mail [email]")

        assert messages[0].content == "Hello, mail [email]"


class TestApplyAnswerEdit:
    def test_an_answer_without_tool_calls_takes_the_edit_as_its_text(self) -> None:
        answer = AIMessage("Write to jane@x.com", id="a1")

        reviewed = apply_answer_edit(answer, "Write to [email]")

        assert reviewed is not None
        assert (reviewed.content, reviewed.id) == ("Write to [email]", "a1")
        assert answer.content == "Write to jane@x.com"

    def test_a_single_text_part_takes_any_number_of_lines(self) -> None:
        answer = AIMessage("Sure.\nMail jane@x.com", tool_calls=_calls({"to": "a"}))

        reviewed = apply_answer_edit(answer, 'I can\'t share that.\n[{"to": "a"}]')

        assert reviewed is not None
        assert reviewed.text == "I can't share that."

    def test_the_last_line_goes_back_to_the_calls_in_order(self) -> None:
        answer = AIMessage(
            "Looking them up.",
            tool_calls=_calls({"query": "jane@x.com"}, {"query": "John"}),
            id="a1",
        )

        reviewed = apply_answer_edit(
            answer, 'Looking them up.\n[{"query": "[email]"}, {"query": "John"}]'
        )

        assert reviewed is not None
        assert [c["args"] for c in reviewed.tool_calls] == [
            {"query": "[email]"},
            {"query": "John"},
        ]
        assert [c["id"] for c in reviewed.tool_calls] == ["c0", "c1"]
        assert (reviewed.text, reviewed.id) == ("Looking them up.", "a1")

    def test_the_text_and_the_arguments_can_both_change(self) -> None:
        answer = AIMessage("Mail jane@x.com", tool_calls=_calls({"to": "jane@x.com"}))

        reviewed = apply_answer_edit(answer, 'Mail [email]\n[{"to": "[email]"}]')

        assert reviewed is not None
        assert reviewed.text == "Mail [email]"
        assert reviewed.tool_calls[0]["args"] == {"to": "[email]"}

    def test_arguments_that_are_not_json_are_not_applied(self) -> None:
        answer = AIMessage("", tool_calls=_calls({"query": "jane@x.com"}))

        assert apply_answer_edit(answer, "[redacted]") is None

    def test_a_different_number_of_calls_is_not_applied(self) -> None:
        answer = AIMessage("", tool_calls=_calls({"query": "a"}, {"query": "b"}))

        assert apply_answer_edit(answer, '[{"query": "a"}]') is None

    def test_arguments_that_are_not_objects_are_not_applied(self) -> None:
        answer = AIMessage("", tool_calls=_calls({"query": "a"}))

        assert apply_answer_edit(answer, '["a"]') is None

    def test_pretty_printed_arguments_are_not_applied(self) -> None:
        answer = AIMessage("", tool_calls=_calls({"query": "a"}))

        assert apply_answer_edit(answer, '[\n  {"query": "b"}\n]') is None

    def test_an_unchanged_edit_returns_the_answer(self) -> None:
        answer = AIMessage("Hi", tool_calls=_calls({"query": "José"}))

        assert apply_answer_edit(answer, answer_payload(answer)) is answer

    def test_a_text_edit_that_cannot_be_mapped_back_is_not_applied(self) -> None:
        answer = AIMessage(
            [{"type": "text", "text": "Mail"}, {"type": "text", "text": "jane@x.com"}],
            tool_calls=_calls({"to": "jane@x.com"}),
        )

        assert apply_answer_edit(answer, 'Mail [email]\n[{"to": "jane@x.com"}]') is None


class TestApplyTextEdit:
    def test_the_edit_goes_to_a_copy(self) -> None:
        message = AIMessage("Mail jane@x.com", id="a1")

        reviewed = apply_text_edit(message, "Mail [email]")

        assert reviewed is not None
        assert reviewed is not message
        assert (reviewed.content, reviewed.id) == ("Mail [email]", "a1")
        assert message.content == "Mail jane@x.com"

    def test_an_edit_of_parts_read_as_json_is_not_applied(self) -> None:
        message = HumanMessage([{"type": "citation", "title": "jane@x.com"}])

        assert apply_text_edit(message, '{"type": "citation"}') is None


class TestWithToolCalls:
    def test_the_providers_copy_of_the_calls_takes_the_new_arguments(self) -> None:
        raw = [{"id": "c0", "function": {"arguments": '{"to": "jane@x.com"}'}}]
        answer = AIMessage(
            "Mailing her.",
            tool_calls=_calls({"to": "jane@x.com"}),
            additional_kwargs={"tool_calls": raw, "refusal": None},
            usage_metadata={"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
            name="agent",
            id="a1",
        )

        rebuilt = with_tool_calls(answer, [{**answer.tool_calls[0], "args": {}}])

        assert rebuilt.additional_kwargs == {
            "tool_calls": [{"id": "c0", "function": {"arguments": "{}"}}],
            "refusal": None,
        }
        assert rebuilt.tool_calls[0]["args"] == {}
        assert rebuilt.content == "Mailing her."
        assert (rebuilt.id, rebuilt.name) == ("a1", "agent")
        assert rebuilt.usage_metadata == answer.usage_metadata

    def test_tool_call_blocks_take_the_new_arguments(self) -> None:
        thinking = {"type": "thinking", "thinking": "hmm", "signature": "s"}
        answer = AIMessage(
            [
                thinking,
                {"type": "tool_use", "id": "c0", "name": "lookup", "input": {"q": "a"}},
                {"type": "tool_call", "id": "c1", "name": "lookup", "args": {"q": "b"}},
            ],
            tool_calls=_calls({"q": "a"}, {"q": "b"}),
        )
        calls: list[ToolCall] = [
            {**call, "args": {"q": "x"}} for call in answer.tool_calls
        ]

        rebuilt = with_tool_calls(answer, calls)

        blocks = cast(list[dict[str, Any]], rebuilt.content)
        assert blocks[0] == thinking
        assert blocks[1]["input"] == {"q": "x"}
        assert blocks[2]["args"] == {"q": "x"}

    def test_a_copy_that_matches_no_call_is_dropped_when_arguments_change(
        self,
    ) -> None:
        answer = AIMessage(
            [
                {"type": "text", "text": "Mailing her."},
                {"type": "tool_use", "id": "other", "name": "mail", "input": {}},
            ],
            tool_calls=_calls({"to": "jane@x.com"}),
            additional_kwargs={
                "tool_calls": [{"id": "other", "function": {"arguments": "{}"}}],
                "function_call": {"arguments": '{"to": "jane@x.com"}'},
            },
        )

        rebuilt = with_tool_calls(answer, [{**answer.tool_calls[0], "args": {}}])

        assert rebuilt.content == [{"type": "text", "text": "Mailing her."}]
        assert rebuilt.additional_kwargs == {"tool_calls": []}

    def test_a_wrapped_call_takes_the_new_arguments_and_text_is_kept(self) -> None:
        call = {"type": "function_call", "call_id": "c0", "arguments": "{}"}
        other = {"type": "function_call", "call_id": "other", "arguments": "{}"}
        answer = AIMessage(
            [
                "Mailing her.",
                {"type": "non_standard", "value": call},
                {"type": "non_standard", "value": other},
            ],
            tool_calls=_calls({"to": "jane@x.com"}),
        )

        rebuilt = with_tool_calls(
            answer, [{**answer.tool_calls[0], "args": {"to": "[email]"}}]
        )

        assert rebuilt.content == [
            "Mailing her.",
            {
                "type": "non_standard",
                "value": {**call, "arguments": '{"to": "[email]"}'},
            },
        ]

    def test_a_providers_call_without_its_function_is_dropped(self) -> None:
        answer = AIMessage(
            "",
            tool_calls=_calls({"to": "jane@x.com"}),
            additional_kwargs={"tool_calls": [{"id": "c0", "function": "mail"}]},
        )

        rebuilt = with_tool_calls(answer, [{**answer.tool_calls[0], "args": {}}])

        assert rebuilt.additional_kwargs == {"tool_calls": []}

    def test_nothing_is_dropped_when_no_argument_changes(self) -> None:
        answer = AIMessage(
            [{"type": "tool_use", "id": "other", "name": "mail", "input": {}}],
            tool_calls=_calls({"to": "a"}),
            additional_kwargs={"function_call": {"arguments": "{}"}},
        )

        rebuilt = with_tool_calls(answer, list(answer.tool_calls))

        assert rebuilt.content == answer.content
        assert rebuilt.additional_kwargs == answer.additional_kwargs
