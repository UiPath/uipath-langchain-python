"""Tests for the legacy converter module.

Covers the _create_dynamic_module function, PydanticUndefinedAnnotation
error wrapping in create_model, and the precompiling of patterns pydantic's
default regex engine rejects.
"""

import re
import sys
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import AgentStartupError, AgentStartupErrorCode
from uipath_langchain.agent.react._legacy_converter import (
    _compile_unsupported_patterns,
    _create_dynamic_module,
    create_model,
)

MODULE_NAME = "jsonschema_pydantic_converter._dynamic_test_legacy"


class TestCreateDynamicModule:
    def test_registered_in_sys_modules_under_the_given_name(self) -> None:
        m = _create_dynamic_module(MODULE_NAME)
        assert m.__name__ == MODULE_NAME
        assert sys.modules[MODULE_NAME] is m


class TestLegacyCreateModel:
    def test_simple_schema(self) -> None:
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
        }
        model = create_model(schema, MODULE_NAME)
        assert issubclass(model, BaseModel)
        assert "name" in model.model_fields

    def test_dangling_ref_raises_agent_startup_error(self) -> None:
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {"x": {"$ref": "#/$defs/Missing"}},
        }
        with pytest.raises(AgentStartupError, match="Missing.*could not be resolved"):
            create_model(schema, MODULE_NAME)

    def test_model_module_is_dynamic(self) -> None:
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {"val": {"type": "integer"}},
        }
        model = create_model(schema, MODULE_NAME)
        assert model.__module__ == MODULE_NAME

    def test_marker_name_on_referenced_type(self) -> None:
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {"contact": {"$ref": "#/$defs/Contact"}},
            "$defs": {
                "Contact": {
                    "type": "object",
                    "properties": {"email": {"type": "string"}},
                }
            },
        }
        model = create_model(schema, MODULE_NAME)
        # The referenced type should carry __uipath_marker_name__
        module = sys.modules[model.__module__]
        classes = [
            v
            for v in vars(module).values()
            if isinstance(v, type) and issubclass(v, BaseModel) and v is not model
        ]
        assert any(hasattr(c, "__uipath_marker_name__") for c in classes)


LOOKAROUND_PATTERN = r"^(?!.*\bmaterialId\b)(?=.*\b(?:poNumber|prNumber)\b).+$"


class TestCompileUnsupportedPatterns:
    """Patterns rust-regex rejects reach the converter precompiled (PC-5814)."""

    def test_only_rejected_patterns_are_compiled(self) -> None:
        converted = _compile_unsupported_patterns(
            {
                "type": "object",
                "properties": {
                    "look": {"type": "string", "pattern": LOOKAROUND_PATTERN},
                    "plain": {"type": "string", "pattern": "^ab+$"},
                },
            }
        )
        look = converted["properties"]["look"]["pattern"]
        assert isinstance(look, re.Pattern)
        assert look.pattern == LOOKAROUND_PATTERN
        assert converted["properties"]["plain"]["pattern"] == "^ab+$"

    def test_instance_values_are_left_alone(self) -> None:
        schema: dict[str, Any] = {
            "type": "object",
            "default": {"pattern": "(?=a)"},
            "properties": {
                "x": {
                    "type": "object",
                    "const": {"pattern": "(?=a)"},
                    "enum": [{"pattern": "(?=a)"}],
                    "examples": [{"pattern": "(?=a)"}],
                }
            },
        }
        assert _compile_unsupported_patterns(schema) == schema

    def test_properties_named_like_keywords_are_walked(self) -> None:
        converted = _compile_unsupported_patterns(
            {
                "type": "object",
                "properties": {
                    "default": {"type": "string", "pattern": "(?=a)a"},
                    "pattern": {"type": "string", "pattern": "(?=b)b"},
                },
            }
        )
        props = converted["properties"]
        assert isinstance(props["default"]["pattern"], re.Pattern)
        assert isinstance(props["pattern"]["pattern"], re.Pattern)

    def test_does_not_mutate_input(self) -> None:
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {"q": {"type": "string", "pattern": LOOKAROUND_PATTERN}},
        }
        _compile_unsupported_patterns(schema)
        assert schema["properties"]["q"]["pattern"] == LOOKAROUND_PATTERN

    def test_lookaround_schema_builds_with_python_re(self) -> None:
        model = create_model(
            {
                "type": "object",
                "properties": {
                    "queryExpression": {
                        "type": "string",
                        "pattern": LOOKAROUND_PATTERN,
                    }
                },
            },
            MODULE_NAME,
        )
        model.model_validate({"queryExpression": "poNumber 1"})
        with pytest.raises(ValidationError, match="string_pattern_mismatch"):
            model.model_validate({"queryExpression": "materialId poNumber"})

    def test_invalid_pattern_is_a_configuration_error(self) -> None:
        with pytest.raises(AgentStartupError) as excinfo:
            create_model(
                {
                    "type": "object",
                    "properties": {"q": {"type": "string", "pattern": "(?<=a"}},
                },
                MODULE_NAME,
            )
        error = excinfo.value.error_info
        assert error.code == AgentStartupError.full_code(
            AgentStartupErrorCode.INVALID_TOOL_CONFIG
        )
        assert error.category == UiPathErrorCategory.USER
        assert "#/properties/q/pattern" in error.detail
        assert "(?<=a" in error.detail
        assert "try again later" not in error.detail
