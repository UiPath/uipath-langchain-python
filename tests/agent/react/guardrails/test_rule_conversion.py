"""Tests for the conversion of agent.json custom guardrails to rules."""

import types
from typing import cast

import pytest
from langchain_core.tools import BaseTool
from uipath.agent.models.agent import (
    AgentBooleanOperator,
    AgentBooleanRule,
    AgentCustomGuardrail,
    AgentNumberOperator,
    AgentNumberRule,
    AgentProcessToolProperties,
    AgentProcessToolResourceConfig,
    AgentToolType,
    AgentWordOperator,
    AgentWordRule,
)
from uipath.core.guardrails import (
    AllFieldsSelector,
    ApplyTo,
    BooleanRule,
    DeterministicGuardrail,
    FieldSource,
    NumberRule,
    UniversalRule,
    WordRule,
)

from uipath_langchain.agent.exceptions import AgentStartupError, AgentStartupErrorCode
from uipath_langchain.agent.react.guardrails._rule_conversion import (
    _build_rule_description,
    _convert_agent_custom_guardrail_to_deterministic,
    _convert_agent_rule_to_deterministic,
    _create_boolean_rule_func,
    _create_number_rule_func,
    _create_word_rule_func,
)
from uipath_langchain.agent.tools.process_tool import create_process_tool


class TestCreateWordRuleFunc:
    """Tests for _create_word_rule_func."""

    def test_contains_operator(self) -> None:
        func = _create_word_rule_func(AgentWordOperator.CONTAINS, "test")
        assert func("this is a test") is True
        assert func("this is a TEST") is True  # case-insensitive
        assert func("this is a TeSt") is True  # case-insensitive
        assert func("no match") is False

    def test_does_not_contain_operator(self) -> None:
        func = _create_word_rule_func(AgentWordOperator.DOES_NOT_CONTAIN, "test")
        assert func("no match") is True
        assert func("this is a test") is False
        assert func("this is a TEST") is False  # case-insensitive
        assert func("this is a TeSt") is False  # case-insensitive

    def test_equals_operator(self) -> None:
        func = _create_word_rule_func(AgentWordOperator.EQUALS, "exact")
        assert func("exact") is True
        assert func("not exact") is False

    def test_does_not_equal_operator(self) -> None:
        func = _create_word_rule_func(AgentWordOperator.DOES_NOT_EQUAL, "exact")
        assert func("different") is True
        assert func("exact") is False

    def test_starts_with_operator(self) -> None:
        func = _create_word_rule_func(AgentWordOperator.STARTS_WITH, "hello")
        assert func("hello world") is True
        assert func("world hello") is False

    def test_does_not_start_with_operator(self) -> None:
        func = _create_word_rule_func(AgentWordOperator.DOES_NOT_START_WITH, "hello")
        assert func("world hello") is True
        assert func("hello world") is False

    def test_ends_with_operator(self) -> None:
        func = _create_word_rule_func(AgentWordOperator.ENDS_WITH, "world")
        assert func("hello world") is True
        assert func("world hello") is False

    def test_does_not_end_with_operator(self) -> None:
        func = _create_word_rule_func(AgentWordOperator.DOES_NOT_END_WITH, "world")
        assert func("world hello") is True
        assert func("hello world") is False

    def test_is_empty_operator(self) -> None:
        func = _create_word_rule_func(AgentWordOperator.IS_EMPTY, None)
        assert func("") is True
        assert func("not empty") is False

    def test_is_not_empty_operator(self) -> None:
        func = _create_word_rule_func(AgentWordOperator.IS_NOT_EMPTY, None)
        assert func("not empty") is True
        assert func("") is False

    def test_matches_regex_operator(self) -> None:
        func = _create_word_rule_func(AgentWordOperator.MATCHES_REGEX, r"^\d{3}$")
        assert func("123") is True
        assert func("abc") is False
        assert func("1234") is False

    def test_matches_regex_with_none_value_raises_assertion_error(self) -> None:
        with pytest.raises(
            AssertionError, match="value cannot be None for MATCHES_REGEX operator"
        ):
            _create_word_rule_func(AgentWordOperator.MATCHES_REGEX, None)

    def test_contains_with_none_value_raises_assertion_error(self) -> None:
        with pytest.raises(
            AssertionError, match="value cannot be None for CONTAINS operator"
        ):
            _create_word_rule_func(AgentWordOperator.CONTAINS, None)

    def test_starts_with_none_value_raises_assertion_error(self) -> None:
        with pytest.raises(
            AssertionError, match="value cannot be None for STARTS_WITH operator"
        ):
            _create_word_rule_func(AgentWordOperator.STARTS_WITH, None)

    def test_unsupported_operator_raises_value_error(self) -> None:
        with pytest.raises(AgentStartupError) as exc_info:
            _create_word_rule_func(cast(AgentWordOperator, "INVALID"), "value")
        assert exc_info.value.error_info.code == AgentStartupError.full_code(
            AgentStartupErrorCode.INVALID_GUARDRAIL_CONFIG
        )


class TestWordRuleFuncNoneCoalesce:
    """Tests that word rule functions handle None input by treating it as empty string."""

    @pytest.mark.parametrize(
        "operator,value,expected",
        [
            (AgentWordOperator.CONTAINS, "test", False),
            (AgentWordOperator.DOES_NOT_CONTAIN, "test", True),
            (AgentWordOperator.EQUALS, "test", False),
            (AgentWordOperator.DOES_NOT_EQUAL, "test", True),
            (AgentWordOperator.STARTS_WITH, "test", False),
            (AgentWordOperator.DOES_NOT_START_WITH, "test", True),
            (AgentWordOperator.ENDS_WITH, "test", False),
            (AgentWordOperator.DOES_NOT_END_WITH, "test", True),
            (AgentWordOperator.IS_EMPTY, None, True),
            (AgentWordOperator.IS_NOT_EMPTY, None, False),
            (AgentWordOperator.MATCHES_REGEX, r"^\d+$", False),
        ],
        ids=[
            "contains",
            "does_not_contain",
            "equals",
            "does_not_equal",
            "starts_with",
            "does_not_start_with",
            "ends_with",
            "does_not_end_with",
            "is_empty",
            "is_not_empty",
            "matches_regex",
        ],
    )
    def test_none_input_does_not_raise(self, operator, value, expected) -> None:
        func = _create_word_rule_func(operator, value)
        assert func(None) is expected


class TestCreateNumberRuleFunc:
    """Tests for _create_number_rule_func."""

    def test_equals_operator(self) -> None:
        func = _create_number_rule_func(AgentNumberOperator.EQUALS, 10.0)
        assert func(10.0) is True
        assert func(5.0) is False

    def test_does_not_equal_operator(self) -> None:
        func = _create_number_rule_func(AgentNumberOperator.DOES_NOT_EQUAL, 10.0)
        assert func(5.0) is True
        assert func(10.0) is False

    def test_greater_than_operator(self) -> None:
        func = _create_number_rule_func(AgentNumberOperator.GREATER_THAN, 10.0)
        assert func(15.0) is True
        assert func(10.0) is False
        assert func(5.0) is False

    def test_greater_than_or_equal_operator(self) -> None:
        func = _create_number_rule_func(AgentNumberOperator.GREATER_THAN_OR_EQUAL, 10.0)
        assert func(15.0) is True
        assert func(10.0) is True
        assert func(5.0) is False

    def test_less_than_operator(self) -> None:
        func = _create_number_rule_func(AgentNumberOperator.LESS_THAN, 10.0)
        assert func(5.0) is True
        assert func(10.0) is False
        assert func(15.0) is False

    def test_less_than_or_equal_operator(self) -> None:
        func = _create_number_rule_func(AgentNumberOperator.LESS_THAN_OR_EQUAL, 10.0)
        assert func(5.0) is True
        assert func(10.0) is True
        assert func(15.0) is False

    def test_unsupported_operator_raises_value_error(self) -> None:
        with pytest.raises(AgentStartupError) as exc_info:
            _create_number_rule_func(cast(AgentNumberOperator, "INVALID"), 10.0)
        assert exc_info.value.error_info.code == AgentStartupError.full_code(
            AgentStartupErrorCode.INVALID_GUARDRAIL_CONFIG
        )


class TestCreateBooleanRuleFunc:
    """Tests for _create_boolean_rule_func."""

    def test_equals_operator_true(self) -> None:
        func = _create_boolean_rule_func(AgentBooleanOperator.EQUALS, True)
        assert func(True) is True
        assert func(False) is False

    def test_equals_operator_false(self) -> None:
        func = _create_boolean_rule_func(AgentBooleanOperator.EQUALS, False)
        assert func(False) is True
        assert func(True) is False

    def test_unsupported_operator_raises_value_error(self) -> None:
        with pytest.raises(AgentStartupError) as exc_info:
            _create_boolean_rule_func(cast(AgentBooleanOperator, "INVALID"), True)
        assert exc_info.value.error_info.code == AgentStartupError.full_code(
            AgentStartupErrorCode.INVALID_GUARDRAIL_CONFIG
        )


class TestBuildRuleDescription:
    """Tests for _build_rule_description."""

    def test_word_rule_with_specific_field_selector(self) -> None:
        """Description for word rule with specific selector includes field path, operator, and value."""
        word_rule = AgentWordRule.model_validate(
            {
                "$ruleType": "word",
                "fieldSelector": {
                    "$selectorType": "specific",
                    "fields": [{"path": "message.content", "source": "input"}],
                },
                "operator": "contains",
                "value": "forbidden",
            }
        )

        description = _build_rule_description(
            word_rule.operator,
            word_rule.value,
            word_rule.field_selector,
        )

        assert description == "message.content contains 'forbidden'"

    def test_word_rule_with_all_field_selector(self) -> None:
        """Description for word rule with all selector uses 'All' as selector description."""
        word_rule = AgentWordRule.model_validate(
            {
                "$ruleType": "word",
                "fieldSelector": {"$selectorType": "all"},
                "operator": "equals",
                "value": "test",
            }
        )

        description = _build_rule_description(
            word_rule.operator,
            word_rule.value,
            word_rule.field_selector,
        )

        assert description == "All fields equals 'test'"

    def test_word_rule_without_value_operator(self) -> None:
        """Description for word rule without value omits the value portion."""
        word_rule = AgentWordRule.model_validate(
            {
                "$ruleType": "word",
                "fieldSelector": {
                    "$selectorType": "specific",
                    "fields": [{"path": "message.content", "source": "input"}],
                },
                "operator": "isEmpty",
                "value": None,
            }
        )

        description = _build_rule_description(
            word_rule.operator,
            word_rule.value,
            word_rule.field_selector,
        )

        assert description == "message.content isEmpty"

    def test_number_rule_description(self) -> None:
        """Description for number rule includes numeric comparison operator and value."""
        number_rule = AgentNumberRule.model_validate(
            {
                "$ruleType": "number",
                "fieldSelector": {
                    "$selectorType": "specific",
                    "fields": [{"path": "data.count", "source": "input"}],
                },
                "operator": "greaterThan",
                "value": 10.0,
            }
        )

        description = _build_rule_description(
            number_rule.operator,
            number_rule.value,
            number_rule.field_selector,
        )

        assert description == "data.count greaterThan 10.0"

    def test_boolean_rule_description(self) -> None:
        """Description for boolean rule includes field path, equals operator, and boolean value."""
        boolean_rule = AgentBooleanRule.model_validate(
            {
                "$ruleType": "boolean",
                "fieldSelector": {
                    "$selectorType": "specific",
                    "fields": [{"path": "data.is_active", "source": "input"}],
                },
                "operator": "equals",
                "value": True,
            }
        )

        description = _build_rule_description(
            boolean_rule.operator,
            boolean_rule.value,
            boolean_rule.field_selector,
        )

        assert description == "data.is_active equals True"


class TestConvertAgentRuleToDeterministic:
    """Tests for _convert_agent_rule_to_deterministic."""

    def test_convert_word_rule(self) -> None:
        # Create AgentWordRule using model_validate to handle the $selectorType field
        agent_rule = AgentWordRule.model_validate(
            {
                "$ruleType": "word",
                "fieldSelector": {
                    "$selectorType": "specific",
                    "fields": [{"path": "message.content", "source": "input"}],
                },
                "operator": "contains",
                "value": "test",
            }
        )
        # Create a minimal guardrail for testing
        guardrail = AgentCustomGuardrail.model_validate(
            {
                "$guardrailType": "custom",
                "id": "test-id",
                "name": "test-guardrail",
                "description": "Test",
                "enabledForEvals": True,
                "selector": {"$selectorType": "all"},
                "rules": [],
                "action": {"$actionType": "block", "reason": "test"},
            }
        )
        result = _convert_agent_rule_to_deterministic(agent_rule, guardrail, [])

        assert isinstance(result, WordRule)
        assert result.rule_type == "word"
        # field_selector is now the actual selector object, not a string
        assert result.detects_violation("this is a test") is True
        assert result.detects_violation("no match") is False

    def test_convert_number_rule(self) -> None:
        agent_rule = AgentNumberRule.model_validate(
            {
                "$ruleType": "number",
                "fieldSelector": {
                    "$selectorType": "specific",
                    "fields": [{"path": "data.count", "source": "input"}],
                },
                "operator": "greaterThan",
                "value": 10.0,
            }
        )
        # Create a minimal guardrail for testing
        guardrail = AgentCustomGuardrail.model_validate(
            {
                "$guardrailType": "custom",
                "id": "test-id",
                "name": "test-guardrail",
                "description": "Test",
                "enabledForEvals": True,
                "selector": {"$selectorType": "all"},
                "rules": [],
                "action": {"$actionType": "block", "reason": "test"},
            }
        )
        result = _convert_agent_rule_to_deterministic(agent_rule, guardrail, [])

        assert isinstance(result, NumberRule)
        assert result.rule_type == "number"
        assert result.detects_violation(15.0) is True
        assert result.detects_violation(5.0) is False

    def test_convert_boolean_rule(self) -> None:
        agent_rule = AgentBooleanRule.model_validate(
            {
                "$ruleType": "boolean",
                "fieldSelector": {
                    "$selectorType": "specific",
                    "fields": [{"path": "data.is_active", "source": "input"}],
                },
                "operator": "equals",
                "value": True,
            }
        )
        # Create a minimal guardrail for testing
        guardrail = AgentCustomGuardrail.model_validate(
            {
                "$guardrailType": "custom",
                "id": "test-id",
                "name": "test-guardrail",
                "description": "Test",
                "enabledForEvals": True,
                "selector": {"$selectorType": "all"},
                "rules": [],
                "action": {"$actionType": "block", "reason": "test"},
            }
        )
        result = _convert_agent_rule_to_deterministic(agent_rule, guardrail, [])

        assert isinstance(result, BooleanRule)
        assert result.rule_type == "boolean"
        assert result.detects_violation(True) is True
        assert result.detects_violation(False) is False

    def test_convert_universal_rule_sets_rule_description(self) -> None:
        """UniversalRule should have rule_description set based on apply_to value."""
        universal_rule = UniversalRule(
            rule_type="always",
            apply_to=ApplyTo.INPUT_AND_OUTPUT,
        )
        # Create a minimal guardrail for testing
        guardrail = AgentCustomGuardrail.model_validate(
            {
                "$guardrailType": "custom",
                "id": "test-id",
                "name": "test-guardrail",
                "description": "Test",
                "enabledForEvals": True,
                "selector": {"$selectorType": "all"},
                "rules": [],
                "action": {"$actionType": "block", "reason": "test"},
            }
        )
        result = _convert_agent_rule_to_deterministic(universal_rule, guardrail, [])

        assert isinstance(result, UniversalRule)
        assert (
            result.rule_description == "Always enforce the guardrail on inputAndOutput"
        )

    def test_unsupported_rule_type_raises_value_error(self) -> None:
        invalid_rule = cast(AgentWordRule, types.SimpleNamespace())
        guardrail = AgentCustomGuardrail.model_validate(
            {
                "$guardrailType": "custom",
                "id": "test-id",
                "name": "test-guardrail",
                "description": "Test",
                "enabledForEvals": True,
                "selector": {"$selectorType": "all"},
                "rules": [],
                "action": {"$actionType": "block", "reason": "test"},
            }
        )
        with pytest.raises(AgentStartupError) as exc_info:
            _convert_agent_rule_to_deterministic(invalid_rule, guardrail, [])
        assert exc_info.value.error_info.code == AgentStartupError.full_code(
            AgentStartupErrorCode.INVALID_GUARDRAIL_CONFIG
        )


class TestConvertAgentCustomGuardrailToDeterministic:
    """Tests for _convert_agent_custom_guardrail_to_deterministic."""

    def test_convert_with_tool_without_output_schema_uses_input_only(self) -> None:
        """When tool has no output schema, AllFieldsSelector should use only INPUT source."""
        from unittest.mock import Mock

        from pydantic import BaseModel

        # Create a Pydantic model with properties for input schema
        class ToolInput(BaseModel):
            sentence: str

        # Create a mock tool without output_type attribute but with input schema
        mock_tool_no_output = Mock(spec=BaseTool)
        mock_tool_no_output.name = "test_tool"
        mock_tool_no_output.args_schema = ToolInput
        # Tool doesn't have output_type attribute

        agent_guardrail = AgentCustomGuardrail.model_validate(
            {
                "$guardrailType": "custom",
                "id": "test-id",
                "name": "test-guardrail",
                "description": "Test guardrail",
                "enabledForEvals": True,
                "selector": {
                    "$selectorType": "scoped",
                    "scopes": ["Tool"],
                    "matchNames": ["test_tool"],
                },
                "rules": [
                    {
                        "$ruleType": "word",
                        "fieldSelector": {"$selectorType": "all"},
                        "operator": "contains",
                        "value": "forbidden",
                    }
                ],
                "action": {"$actionType": "block", "reason": "test"},
            }
        )

        result = _convert_agent_custom_guardrail_to_deterministic(
            agent_guardrail, [mock_tool_no_output]
        )

        assert isinstance(result, DeterministicGuardrail)
        assert len(result.rules) == 1
        word_rule = result.rules[0]
        assert isinstance(word_rule, WordRule)
        assert isinstance(word_rule.field_selector, AllFieldsSelector)
        # Should only have INPUT source since tool has no output schema
        assert word_rule.field_selector.sources == [FieldSource.INPUT]

    def test_convert_with_tool_with_output_schema_uses_input_and_output(self) -> None:
        """When tool has output schema, AllFieldsSelector should use both INPUT and OUTPUT sources."""
        from unittest.mock import Mock

        from pydantic import BaseModel

        # Create a Pydantic model with properties for input schema
        class ToolInput(BaseModel):
            sentence: str

        # Create a Pydantic model with properties for output schema
        class ToolOutput(BaseModel):
            result: str
            status: str

        # Create a mock tool with both input and output schemas
        mock_tool_with_output = Mock(spec=BaseTool)
        mock_tool_with_output.name = "test_tool"
        mock_tool_with_output.args_schema = ToolInput
        mock_tool_with_output.output_type = ToolOutput

        agent_guardrail = AgentCustomGuardrail.model_validate(
            {
                "$guardrailType": "custom",
                "id": "test-id",
                "name": "test-guardrail",
                "description": "Test guardrail",
                "enabledForEvals": True,
                "selector": {
                    "$selectorType": "scoped",
                    "scopes": ["Tool"],
                    "matchNames": ["test_tool"],
                },
                "rules": [
                    {
                        "$ruleType": "word",
                        "fieldSelector": {"$selectorType": "all"},
                        "operator": "contains",
                        "value": "forbidden",
                    }
                ],
                "action": {"$actionType": "block", "reason": "test"},
            }
        )

        result = _convert_agent_custom_guardrail_to_deterministic(
            agent_guardrail, [mock_tool_with_output]
        )

        assert isinstance(result, DeterministicGuardrail)
        assert len(result.rules) == 1
        word_rule = result.rules[0]
        assert isinstance(word_rule, WordRule)
        assert isinstance(word_rule.field_selector, AllFieldsSelector)
        # Should have both INPUT and OUTPUT sources since tool has output schema
        assert word_rule.field_selector.sources == [
            FieldSource.INPUT,
            FieldSource.OUTPUT,
        ]

    def test_convert_with_tool_with_empty_output_schema_uses_input_only(self) -> None:
        """When tool has empty output schema (no properties), AllFieldsSelector should use only INPUT source."""
        from unittest.mock import Mock

        from pydantic import BaseModel

        # Create a Pydantic model with properties for input schema
        class ToolInput(BaseModel):
            sentence: str

        # Create a Pydantic model with NO properties (empty output schema)
        class EmptyToolOutput(BaseModel):
            pass

        # Create a mock tool with input schema and empty output schema
        mock_tool_empty_output = Mock(spec=BaseTool)
        mock_tool_empty_output.name = "test_tool"
        mock_tool_empty_output.args_schema = ToolInput
        mock_tool_empty_output.output_type = EmptyToolOutput

        agent_guardrail = AgentCustomGuardrail.model_validate(
            {
                "$guardrailType": "custom",
                "id": "test-id",
                "name": "test-guardrail",
                "description": "Test guardrail",
                "enabledForEvals": True,
                "selector": {
                    "$selectorType": "scoped",
                    "scopes": ["Tool"],
                    "matchNames": ["test_tool"],
                },
                "rules": [
                    {
                        "$ruleType": "word",
                        "fieldSelector": {"$selectorType": "all"},
                        "operator": "contains",
                        "value": "forbidden",
                    }
                ],
                "action": {"$actionType": "block", "reason": "test"},
            }
        )

        result = _convert_agent_custom_guardrail_to_deterministic(
            agent_guardrail, [mock_tool_empty_output]
        )

        assert isinstance(result, DeterministicGuardrail)
        assert len(result.rules) == 1
        word_rule = result.rules[0]
        assert isinstance(word_rule, WordRule)
        assert isinstance(word_rule.field_selector, AllFieldsSelector)
        # Should only have INPUT source since tool has empty output schema
        assert word_rule.field_selector.sources == [FieldSource.INPUT]

    def test_convert_with_tool_without_input_schema_uses_output_only(self) -> None:
        """When tool has no input schema, AllFieldsSelector should use only OUTPUT source."""
        from unittest.mock import Mock

        from pydantic import BaseModel

        # Create a Pydantic model with properties for output schema
        class ToolOutput(BaseModel):
            result: str
            status: str

        # Create an empty Pydantic model for args (no properties = no input schema)
        class EmptyToolInput(BaseModel):
            pass

        # Create a mock tool with output schema but no input schema
        mock_tool_no_input = Mock(spec=BaseTool)
        mock_tool_no_input.name = "test_tool"
        mock_tool_no_input.output_type = ToolOutput
        mock_tool_no_input.args_schema = EmptyToolInput

        agent_guardrail = AgentCustomGuardrail.model_validate(
            {
                "$guardrailType": "custom",
                "id": "test-id",
                "name": "test-guardrail",
                "description": "Test guardrail",
                "enabledForEvals": True,
                "selector": {
                    "$selectorType": "scoped",
                    "scopes": ["Tool"],
                    "matchNames": ["test_tool"],
                },
                "rules": [
                    {
                        "$ruleType": "word",
                        "fieldSelector": {"$selectorType": "all"},
                        "operator": "contains",
                        "value": "forbidden",
                    }
                ],
                "action": {"$actionType": "block", "reason": "test"},
            }
        )

        result = _convert_agent_custom_guardrail_to_deterministic(
            agent_guardrail, [mock_tool_no_input]
        )

        assert isinstance(result, DeterministicGuardrail)
        assert len(result.rules) == 1
        word_rule = result.rules[0]
        assert isinstance(word_rule, WordRule)
        assert isinstance(word_rule.field_selector, AllFieldsSelector)
        # Should only have OUTPUT source since tool has no input schema
        assert word_rule.field_selector.sources == [FieldSource.OUTPUT]

    def test_convert_with_empty_match_names_raises_error(self) -> None:
        """When match_names is empty, should raise AgentStartupError."""
        agent_guardrail = AgentCustomGuardrail.model_validate(
            {
                "$guardrailType": "custom",
                "id": "test-id",
                "name": "test-guardrail",
                "description": "Test guardrail",
                "enabledForEvals": True,
                "selector": {
                    "$selectorType": "scoped",
                    "scopes": ["Tool"],
                    "matchNames": [],  # Empty match_names
                },
                "rules": [
                    {
                        "$ruleType": "word",
                        "fieldSelector": {"$selectorType": "all"},
                        "operator": "contains",
                        "value": "forbidden",
                    }
                ],
                "action": {"$actionType": "block", "reason": "test"},
            }
        )

        with pytest.raises(AgentStartupError) as exc_info:
            _convert_agent_custom_guardrail_to_deterministic(agent_guardrail, [])
        assert exc_info.value.error_info.code == AgentStartupError.full_code(
            AgentStartupErrorCode.INVALID_GUARDRAIL_CONFIG
        )

    def test_convert_with_nonexistent_tool_raises_error(self) -> None:
        """When match_names specifies a tool that doesn't exist, should raise AgentStartupError."""
        from unittest.mock import Mock

        mock_tool = Mock(spec=BaseTool)
        mock_tool.name = "different_tool"
        mock_tool.metadata = None

        agent_guardrail = AgentCustomGuardrail.model_validate(
            {
                "$guardrailType": "custom",
                "id": "test-id",
                "name": "test-guardrail",
                "description": "Test guardrail",
                "enabledForEvals": True,
                "selector": {
                    "$selectorType": "scoped",
                    "scopes": ["Tool"],
                    "matchNames": [
                        "nonexistent_tool"
                    ],  # Tool doesn't exist in tools list
                },
                "rules": [
                    {
                        "$ruleType": "word",
                        "fieldSelector": {"$selectorType": "all"},
                        "operator": "contains",
                        "value": "forbidden",
                    }
                ],
                "action": {"$actionType": "block", "reason": "test"},
            }
        )

        with pytest.raises(AgentStartupError) as exc_info:
            _convert_agent_custom_guardrail_to_deterministic(
                agent_guardrail, [mock_tool]
            )
        assert exc_info.value.error_info.code == AgentStartupError.full_code(
            AgentStartupErrorCode.INVALID_GUARDRAIL_CONFIG
        )

    def test_convert_custom_guardrail_with_word_rules(self) -> None:
        agent_guardrail = AgentCustomGuardrail.model_validate(
            {
                "$guardrailType": "custom",
                "id": "test-id",
                "name": "test-guardrail",
                "description": "Test guardrail description",
                "enabledForEvals": True,
                "selector": {"$selectorType": "all"},
                "rules": [
                    {
                        "$ruleType": "word",
                        "fieldSelector": {
                            "$selectorType": "specific",
                            "fields": [{"path": "message.content", "source": "input"}],
                        },
                        "operator": "contains",
                        "value": "forbidden",
                    },
                    {
                        "$ruleType": "word",
                        "fieldSelector": {
                            "$selectorType": "specific",
                            "fields": [{"path": "message.content", "source": "input"}],
                        },
                        "operator": "startsWith",
                        "value": "admin",
                    },
                ],
                "action": {"$actionType": "block", "reason": "test"},
            }
        )

        result = _convert_agent_custom_guardrail_to_deterministic(agent_guardrail, [])

        assert isinstance(result, DeterministicGuardrail)
        assert result.id == "test-id"
        assert result.name == "test-guardrail"
        assert result.description == "Test guardrail description"
        assert result.enabled_for_evals is True
        assert result.guardrail_type == "custom"
        assert len(result.rules) == 2
        assert isinstance(result.rules[0], WordRule)
        assert isinstance(result.rules[1], WordRule)

    def test_convert_custom_guardrail_with_mixed_rules(self) -> None:
        agent_guardrail = AgentCustomGuardrail.model_validate(
            {
                "$guardrailType": "custom",
                "id": "mixed-id",
                "name": "mixed-guardrail",
                "description": "Mixed rules guardrail",
                "enabledForEvals": False,
                "selector": {"$selectorType": "all"},
                "rules": [
                    {
                        "$ruleType": "word",
                        "fieldSelector": {
                            "$selectorType": "specific",
                            "fields": [{"path": "message.content", "source": "input"}],
                        },
                        "operator": "contains",
                        "value": "test",
                    },
                    {
                        "$ruleType": "number",
                        "fieldSelector": {
                            "$selectorType": "specific",
                            "fields": [{"path": "data.count", "source": "input"}],
                        },
                        "operator": "greaterThan",
                        "value": 5.0,
                    },
                    {
                        "$ruleType": "boolean",
                        "fieldSelector": {
                            "$selectorType": "specific",
                            "fields": [{"path": "data.is_active", "source": "input"}],
                        },
                        "operator": "equals",
                        "value": True,
                    },
                ],
                "action": {"$actionType": "block", "reason": "test"},
            }
        )

        result = _convert_agent_custom_guardrail_to_deterministic(agent_guardrail, [])

        assert isinstance(result, DeterministicGuardrail)
        assert len(result.rules) == 3
        assert isinstance(result.rules[0], WordRule)
        assert isinstance(result.rules[1], NumberRule)
        assert isinstance(result.rules[2], BooleanRule)

    def test_convert_custom_guardrail_with_empty_rules(self) -> None:
        agent_guardrail = AgentCustomGuardrail.model_validate(
            {
                "$guardrailType": "custom",
                "id": "empty-id",
                "name": "empty-guardrail",
                "description": "Empty rules guardrail",
                "enabledForEvals": True,
                "selector": {"$selectorType": "all"},
                "rules": [],
                "action": {"$actionType": "block", "reason": "test"},
            }
        )

        result = _convert_agent_custom_guardrail_to_deterministic(agent_guardrail, [])

        assert isinstance(result, DeterministicGuardrail)
        assert len(result.rules) == 0


class TestToolScopeMatchNames:
    """A Tool-scope selector names a tool as the author typed it, not sanitized."""

    @pytest.mark.parametrize("tool_name", ["My Function", "Send E-mail (v2)!"])
    def test_all_fields_rule_resolves_a_process_tool_named_with_special_characters(
        self, tool_name: str
    ) -> None:
        tool = create_process_tool(
            AgentProcessToolResourceConfig(
                type=AgentToolType.FUNCTION,
                name=tool_name,
                description="Test function",
                input_schema={
                    "type": "object",
                    "properties": {"amount": {"type": "number"}},
                },
                output_schema={
                    "type": "object",
                    "properties": {"total": {"type": "number"}},
                },
                properties=AgentProcessToolProperties(
                    process_name="Function_1",
                    folder_path="solution_folder",
                ),
            )
        )
        guardrail = AgentCustomGuardrail.model_validate(
            {
                "$guardrailType": "custom",
                "id": "guardrail-1",
                "name": "Guardrail 1",
                "description": "Test guardrail",
                "enabledForEvals": True,
                "selector": {"scopes": ["Tool"], "matchNames": [tool_name]},
                "rules": [
                    {
                        "$ruleType": "number",
                        "fieldSelector": {"$selectorType": "all"},
                        "operator": "equals",
                        "value": 10,
                    }
                ],
                "action": {"$actionType": "block", "reason": "blocked"},
            }
        )

        converted = _convert_agent_custom_guardrail_to_deterministic(guardrail, [tool])

        assert isinstance(converted, DeterministicGuardrail)
        assert converted.selector is not None
        # The tool guardrails subgraph attaches the guardrail by this name.
        assert converted.selector.match_names == [tool.name]
        [rule] = converted.rules
        assert isinstance(rule, NumberRule)
        assert isinstance(rule.field_selector, AllFieldsSelector)
        assert rule.field_selector.sources == [FieldSource.INPUT, FieldSource.OUTPUT]

    def test_all_fields_rule_resolves_an_mcp_tool_by_its_display_name(self) -> None:
        """An MCP tool's name is qualified by its resource; the selector names the
        tool's own name, which the tool keeps as its display name."""
        from unittest.mock import Mock

        from pydantic import BaseModel

        class ToolInput(BaseModel):
            query: str

        tool = Mock(spec=BaseTool)
        tool.name = "mcp-sales_mcp-tool-search_tool"
        tool.args_schema = ToolInput
        tool.metadata = {"tool_type": "mcp", "display_name": "Search Tool!"}
        guardrail = AgentCustomGuardrail.model_validate(
            {
                "$guardrailType": "custom",
                "id": "guardrail-1",
                "name": "Guardrail 1",
                "description": "Test guardrail",
                "enabledForEvals": True,
                "selector": {"scopes": ["Tool"], "matchNames": ["Search Tool!"]},
                "rules": [
                    {
                        "$ruleType": "word",
                        "fieldSelector": {"$selectorType": "all"},
                        "operator": "contains",
                        "value": "forbidden",
                    }
                ],
                "action": {"$actionType": "block", "reason": "blocked"},
            }
        )

        converted = _convert_agent_custom_guardrail_to_deterministic(guardrail, [tool])

        assert isinstance(converted, DeterministicGuardrail)
        [rule] = converted.rules
        assert isinstance(rule, WordRule)
        assert isinstance(rule.field_selector, AllFieldsSelector)
        assert rule.field_selector.sources == [FieldSource.INPUT]
