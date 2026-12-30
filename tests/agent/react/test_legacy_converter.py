"""Tests for the legacy converter module.

Covers the _create_dynamic_module function and PydanticUndefinedAnnotation
error wrapping in create_model.
"""

import sys
from typing import Any

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from uipath_langchain.agent.attachments.job_attachments import (
    get_job_attachment_paths,
)
from uipath_langchain.agent.exceptions import AgentStartupError
from uipath_langchain.agent.react._legacy_converter import (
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

    @pytest.mark.parametrize("keyword", ["$defs", "definitions"])
    @pytest.mark.parametrize("shape", ["ref", "array", "nullable"])
    def test_same_definition_name_at_the_top_level_keeps_each_schema(
        self, shape: str, keyword: str
    ) -> None:
        """Connector tools all call their output "root" (AE-3890)."""
        ref = {"$ref": f"#/{keyword}/root"}
        shapes: dict[str, dict[str, Any]] = {
            "ref": ref,
            "array": {"type": "array", "items": ref},
            "nullable": {"anyOf": [ref, {"type": "null"}]},
        }
        fields = ["materialGroup", "price", "vendor"]

        models = [
            create_model(
                {
                    **shapes[shape],
                    keyword: {
                        "root": {
                            "type": "object",
                            "properties": {field: {"type": "string"}},
                            "required": [field],
                        }
                    },
                },
                f"{MODULE_NAME}_{shape}_{keyword.strip('$')}_{field}",
            )
            for field in fields
        ]

        for field, model in zip(fields, models, strict=True):
            definitions = TypeAdapter(model).json_schema()["$defs"].values()
            assert [list(d["properties"]) for d in definitions] == [[field]]
            row = {field: "x"}
            value: Any = [row] if shape == "array" else row
            assert model.model_validate(value).model_dump() == value

    def test_top_level_array_keeps_its_limits(self) -> None:
        model = create_model(
            {
                "type": "array",
                "maxItems": 1,
                "items": {"$ref": "#/$defs/root"},
                "$defs": {
                    "root": {"type": "object", "properties": {"a": {"type": "string"}}}
                },
            },
            f"{MODULE_NAME}_limits",
        )
        with pytest.raises(ValidationError):
            model.model_validate([{"a": "1"}, {"a": "2"}])

    def test_top_level_const_and_not_stay_in_the_json_schema(self) -> None:
        schemas: list[dict[str, Any]] = [{"const": 5}, {"not": {"type": "string"}}]
        for i, schema in enumerate(schemas):
            model = create_model(schema, f"{MODULE_NAME}_keyword_{i}")
            assert schema.items() <= TypeAdapter(model).json_schema().items()

    def test_files_are_found_when_an_earlier_tool_uses_the_same_name(self) -> None:
        def output_schema(properties: dict[str, Any]) -> dict[str, Any]:
            return {
                "type": "array",
                "items": {"$ref": "#/definitions/item"},
                "definitions": {
                    "item": {"type": "object", "properties": properties},
                    "job-attachment": {
                        "type": "object",
                        "properties": {"ID": {"type": "string"}},
                    },
                },
            }

        create_model(
            output_schema({"name": {"type": "string"}}), f"{MODULE_NAME}_no_file"
        )
        with_file = create_model(
            output_schema({"file": {"$ref": "#/definitions/job-attachment"}}),
            f"{MODULE_NAME}_file",
        )

        assert get_job_attachment_paths(with_file) == ["$[*].file"]
