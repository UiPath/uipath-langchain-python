"""Tests for integration_tool.py module."""

import json
from collections.abc import AsyncIterator, Callable, Iterator
from copy import deepcopy
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from langchain_core.messages import ToolCall, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel, ValidationError
from uipath.agent.models.agent import (
    AgentIntegrationToolParameter,
    AgentIntegrationToolProperties,
    AgentIntegrationToolResourceConfig,
    AgentToolArgumentArgumentProperties,
    AgentToolStaticArgumentProperties,
)
from uipath.core.feature_flags import FeatureFlags
from uipath.core.tracing.span_utils import UiPathSpanUtils
from uipath.platform.connections import (
    ActivityParameterLocationInfo,
    Connection,
    ConnectionsService,
)
from uipath.platform.errors import EnrichedException
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    AgentStartupError,
    AgentStartupErrorCode,
)
from uipath_langchain.agent.react.jsonschema_pydantic_converter import (
    DATAMODEL_CODE_GENERATOR_CONVERTER_FF,
    create_model,
)
from uipath_langchain.agent.tools.integration_tool import (
    _coerce_static_parameter,
    _is_param_name_to_jsonpath,
    _param_name_to_segments,
    convert_integration_parameters_to_argument_properties,
    convert_to_activity_metadata,
    create_integration_tool,
    remove_asterisk_from_properties,
    strip_enums_from_schema,
)
from uipath_langchain.agent.tools.static_args import (
    StaticArgsHandler,
    StaticArgsResolution,
)
from uipath_langchain.agent.tools.structured_tool_with_argument_properties import (
    StructuredToolWithArgumentProperties,
)


class TestConvertToIntegrationServiceMetadata:
    """Test cases for convert_to_activity_metadata function."""

    @pytest.fixture
    def common_connection(self):
        """Common connection object used by all tests."""
        return Connection(
            id="test-connection-id", name="Test Connection", element_instance_id=12345
        )

    @pytest.fixture
    def base_properties_factory(self, common_connection):
        """Factory for creating base properties with common connection."""

        def _create_properties(
            method="POST",
            tool_path="/api/test",
            object_name="test_object",
            tool_display_name="Test Tool",
            tool_description="Test tool description",
            parameters=None,
        ):
            return AgentIntegrationToolProperties(
                method=method,
                tool_path=tool_path,
                object_name=object_name,
                tool_display_name=tool_display_name,
                tool_description=tool_description,
                connection=common_connection,
                parameters=parameters or [],
            )

        return _create_properties

    @pytest.fixture
    def resource_factory(self, base_properties_factory):
        """Factory for creating resource config with reusable properties."""

        def _create_resource(
            name="test_tool",
            description="Test tool",
            properties=None,
            **properties_kwargs,
        ):
            if properties is None:
                properties = base_properties_factory(**properties_kwargs)

            return AgentIntegrationToolResourceConfig(
                name=name,
                description=description,
                properties=properties,
                input_schema={},
            )

        return _create_resource

    def test_basic_conversion(self, resource_factory):
        """Test basic conversion with minimal parameters."""
        param = AgentIntegrationToolParameter(
            name="test_param", type="string", field_location="body"
        )
        resource = resource_factory(parameters=[param])

        result = convert_to_activity_metadata(resource)

        assert result.object_path == "/api/test"
        assert result.method_name == "POST"
        assert result.content_type == "application/json"
        assert isinstance(result.parameter_location_info, ActivityParameterLocationInfo)

    def test_getbyid_method_normalization(self, resource_factory):
        """Test that GETBYID method is normalized to GET."""
        resource = resource_factory(method="GETBYID")

        result = convert_to_activity_metadata(resource)

        assert result.method_name == "GET"

    def test_jsonpath_parameter_handling_nested_field(self, resource_factory):
        """Test handling of jsonpath parameter names with nested fields should extract top-level field only."""
        param = AgentIntegrationToolParameter(
            name="metadata.field.test", type="string", field_location="body"
        )
        resource = resource_factory(
            name="create_tool",
            description="Create tool",
            tool_path="/api/create",
            object_name="create_object",
            tool_display_name="Create Tool",
            tool_description="Create tool description",
            parameters=[param],
        )

        result = convert_to_activity_metadata(resource)

        # DESIRED BEHAVIOR: Should extract only the top-level field "metadata"
        assert "metadata" in result.parameter_location_info.body_fields
        assert len(result.parameter_location_info.body_fields) == 1

    @pytest.mark.parametrize(
        "param_name,expected_field",
        [
            ("attachments[*]", "attachments"),
            ("attachments[0]", "attachments"),
            ("attachments[1]", "attachments"),
            ("attachments[10]", "attachments"),
            ("attachments[*][*]", "attachments"),
            ("attachments[*][*][*]", "attachments"),
            ("attachments[*][0][*]", "attachments"),
            ("attachments[*].property", "attachments"),
        ],
    )
    def test_jsonpath_parameter_handling_array_notation(
        self, resource_factory, param_name, expected_field
    ):
        """Test handling of jsonpath parameter names with array notation should extract top-level field only."""
        param = AgentIntegrationToolParameter(
            name=param_name, type="string", field_location="body"
        )
        resource = resource_factory(
            name="create_tool",
            description="Create tool",
            tool_path="/api/create",
            object_name="create_object",
            tool_display_name="Create Tool",
            tool_description="Create tool description",
            parameters=[param],
        )

        result = convert_to_activity_metadata(resource)

        # DESIRED BEHAVIOR: Should extract only the top-level field
        assert expected_field in result.parameter_location_info.body_fields
        assert param_name not in result.parameter_location_info.body_fields
        assert len(result.parameter_location_info.body_fields) == 1

    def test_jsonpath_parameter_handling_multiple_nested_same_root(
        self, resource_factory
    ):
        """Test that multiple parameters with same root field are consolidated into one top-level field."""
        params = [
            AgentIntegrationToolParameter(
                name="metadata.field1", type="string", field_location="body"
            ),
            AgentIntegrationToolParameter(
                name="metadata.field2", type="string", field_location="body"
            ),
            AgentIntegrationToolParameter(
                name="metadata.nested.field", type="string", field_location="body"
            ),
        ]
        resource = resource_factory(
            name="create_tool",
            description="Create tool",
            tool_path="/api/create",
            object_name="create_object",
            tool_display_name="Create Tool",
            tool_description="Create tool description",
            parameters=params,
        )

        result = convert_to_activity_metadata(resource)

        # DESIRED BEHAVIOR: Should have only "metadata" once in body_fields
        assert "metadata" in result.parameter_location_info.body_fields
        assert len(result.parameter_location_info.body_fields) == 1
        # These should NOT be present
        assert "metadata.field1" not in result.parameter_location_info.body_fields
        assert "metadata.field2" not in result.parameter_location_info.body_fields
        assert "metadata.nested.field" not in result.parameter_location_info.body_fields

    def test_json_body_section_from_body_structure(self, resource_factory):
        """Test that jsonBodySection is extracted from body_structure."""
        param = AgentIntegrationToolParameter(
            name="prompt", type="string", field_location="body"
        )
        resource = resource_factory(parameters=[param])
        resource.properties.body_structure = {
            "contentType": "multipart",
            "jsonBodySection": "RagRequest",
        }

        result = convert_to_activity_metadata(resource)

        assert result.content_type == "multipart/form-data"
        assert result.json_body_section == "RagRequest"

    def test_json_body_section_none_when_not_specified(self, resource_factory):
        """Test that json_body_section is None when bodyStructure has no jsonBodySection."""
        param = AgentIntegrationToolParameter(
            name="prompt", type="string", field_location="body"
        )
        resource = resource_factory(parameters=[param])
        resource.properties.body_structure = {"contentType": "multipart"}

        result = convert_to_activity_metadata(resource)

        assert result.content_type == "multipart/form-data"
        assert result.json_body_section is None

    def test_json_body_section_none_when_no_body_structure(self, resource_factory):
        """Test that json_body_section is None when body_structure is None."""
        param = AgentIntegrationToolParameter(
            name="prompt", type="string", field_location="body"
        )
        resource = resource_factory(parameters=[param])

        result = convert_to_activity_metadata(resource)

        assert result.content_type == "application/json"
        assert result.json_body_section is None

    def test_multipart_envelope_marker_does_not_shadow_nested_body_field(
        self, resource_factory
    ):
        """A parameter naming the multipart JSON envelope (fieldLocation multipart,
        name == jsonBodySection) must not shadow a real entity field that shares
        that same top-level name via dotted children (fieldLocation body)."""
        params = [
            AgentIntegrationToolParameter(
                name="body", type="string", field_location="multipart"
            ),
            AgentIntegrationToolParameter(
                name="body.content", type="string", field_location="body"
            ),
            AgentIntegrationToolParameter(
                name="body.adaptiveCardContent", type="string", field_location="body"
            ),
            AgentIntegrationToolParameter(
                name="file", type="file", field_location="file"
            ),
        ]
        resource = resource_factory(parameters=params)
        resource.properties.body_structure = {
            "contentType": "multipart",
            "jsonBodySection": "body",
        }

        result = convert_to_activity_metadata(resource)

        assert "body" in result.parameter_location_info.body_fields
        assert "body" not in result.parameter_location_info.multipart_params
        assert result.parameter_location_info.multipart_params == ["file"]

    def test_parameter_location_mapping_simple_fields(self, resource_factory):
        """Test parameter mapping for simple field names across different locations."""
        params = [
            AgentIntegrationToolParameter(
                name="id", type="string", field_location="path"
            ),
            AgentIntegrationToolParameter(
                name="search", type="string", field_location="query"
            ),
            AgentIntegrationToolParameter(
                name="authorization", type="string", field_location="header"
            ),
            AgentIntegrationToolParameter(
                name="user", type="string", field_location="body"
            ),
        ]
        resource = resource_factory(
            name="update_user_tool",
            description="Update user tool",
            tool_path="/api/users/{id}",
            object_name="user_object",
            tool_display_name="Update User Tool",
            tool_description="Update user tool description",
            parameters=params,
        )

        result = convert_to_activity_metadata(resource)

        # Simple field names should be added as-is for non-body locations
        assert "id" in result.parameter_location_info.path_params
        assert len(result.parameter_location_info.path_params) == 1

        assert "search" in result.parameter_location_info.query_params
        assert len(result.parameter_location_info.query_params) == 1

        assert "authorization" in result.parameter_location_info.header_params
        assert len(result.parameter_location_info.header_params) == 1

        assert "user" in result.parameter_location_info.body_fields
        assert len(result.parameter_location_info.body_fields) == 1


@pytest.mark.parametrize(
    "parameter_type, field_variant, stored, expected",
    [
        ("boolean", "static", "true", True),
        ("Boolean", "static", "true", True),
        ("boolean", "static", " FaLsE ", False),
        ("boolean", "static", True, True),
        ("boolean", "static", " yes ", " yes "),
        ("integer", "static", " -12 ", -12),
        ("Integer", "static", "42", 42),
        ("integer", "static", "+2.0", 2),
        ("integer", "static", "1e2", 100),
        ("integer", "static", 2, 2),
        ("integer", "static", "1.5", "1.5"),
        ("integer", "static", "9007199254740991", 9007199254740991),
        ("integer", "static", "9007199254740992", "9007199254740992"),
        ("number", "static", ".25", 0.25),
        ("Number", "static", "1.5", 1.5),
        ("number", "static", "+2e2", 200),
        ("number", "static", "1.5e-2", 0.015),
        ("number", "static", "9007199254740992", 9007199254740992.0),
        ("number", "static", 2.0, 2.0),
        ("number", "static", 2, 2),
        ("number", "static", " 2_000 ", " 2_000 "),
        ("number", "static", "0x10", "0x10"),
        ("number", "static", " NaN ", " NaN "),
        ("number", "static", "Infinity", "Infinity"),
        ("number", "static", "1e309", "1e309"),
        ("number", "static", "1e-400", "1e-400"),
        ("number", "static", "0.10000000000000001", "0.10000000000000001"),
        ("number", "static", "1e9999999999999999999", "1e9999999999999999999"),
        ("string", "static", "true", "true"),
        ("object", "static", '{"enabled": true}', '{"enabled": true}'),
        ("boolean", "prompt", "true", "true"),
        ("integer", "argument", "2", "2"),
        ("number", None, "2", "2"),
    ],
)
def test_coerce_static_parameter(
    parameter_type: str, field_variant: str | None, stored: object, expected: object
) -> None:
    parameter = AgentIntegrationToolParameter(
        name="field",
        type=parameter_type,
        value=stored,
        field_location="body",
        field_variant=field_variant,
    )

    schema = {
        "type": "object",
        "properties": {"field": {"type": parameter_type.lower()}},
    }
    actual = _coerce_static_parameter(parameter, schema).value

    assert type(actual) is type(expected)
    assert actual == expected
    assert parameter.value is stored


@pytest.mark.parametrize(
    "field, expected",
    [
        ({"type": ["integer", "null"]}, 2),
        ({"anyOf": [{"type": "string"}, {"type": "integer"}]}, 2),
        ({"oneOf": [{"type": "integer"}, {"type": "null"}]}, 2),
        ({"anyOf": [{"type": "string"}, {"type": "null"}]}, "02"),
        ({"type": ["string", "null"]}, "02"),
        ({}, "02"),
        (None, "02"),
    ],
)
def test_fixed_parameter_checks_nested_schema_type(
    field: dict[str, object] | None, expected: int | str
) -> None:
    parameter = AgentIntegrationToolParameter(
        name="rows[*].code",
        type="integer",
        value="02",
        field_location="body",
        field_variant="static",
    )
    schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"code": field} if field is not None else {},
                },
            }
        },
    }

    assert _coerce_static_parameter(parameter, schema).value == expected


@pytest.mark.parametrize("cell_type, expected", [("integer", 2), ("string", "02")])
def test_fixed_parameter_checks_matrix_cell_type(
    cell_type: str, expected: int | str
) -> None:
    parameter = AgentIntegrationToolParameter(
        name="values[*][*]",
        type="integer",
        value="02",
        field_location="body",
        field_variant="static",
    )
    schema = {
        "type": "object",
        "properties": {
            "values": {
                "type": "array",
                "items": {"type": "array", "items": {"type": cell_type}},
            }
        },
    }

    assert _coerce_static_parameter(parameter, schema).value == expected


@pytest.mark.parametrize(
    "depth, stored, expected",
    [
        (0, '[["text"]]', '[["text"]]'),
        (1, '[["text"]]', '[["text"]]'),
        (2, "[]", []),
        (2, "[[]]", [[]]),
        (2, "[invalid", "[invalid"),
        (2, '["flat"]', '["flat"]'),
        (2, '[["A"],1]', '[["A"],1]'),
        (2, "[[1]]", "[[1]]"),
        (2, '[[["deep"]]]', '[[["deep"]]]'),
        (3, '[["text"]]', '[["text"]]'),
    ],
)
def test_fixed_string_matrix_requires_json_rows(
    depth: int, stored: str, expected: object
) -> None:
    parameter = AgentIntegrationToolParameter(
        name="values" + "[*]" * depth,
        type="string",
        value=stored,
        field_location="body",
        field_variant="static",
    )
    field: dict[str, object] = {"type": "string"}
    for _ in range(depth):
        field = {"type": "array", "items": field}
    schema = {"type": "object", "properties": {"values": field}}

    assert _coerce_static_parameter(parameter, schema).value == expected


def test_stale_matrix_path_skips_type_lookup_on_free_form_objects() -> None:
    parameter = AgentIntegrationToolParameter(
        name="values[*][*]",
        type="integer",
        value="02",
        field_location="body",
        field_variant="static",
    )
    items = {"type": "object", "additionalProperties": True}
    schema = {
        "type": "object",
        "properties": {"values": {"type": "array", "items": items}},
    }

    assert _coerce_static_parameter(parameter, schema).value == "02"


@pytest.mark.parametrize(
    "field, expected",
    [
        ({"oneOf": [{"$ref": "#/$defs/Flag"}, {"type": "null"}]}, True),
        ({"anyOf": [{"$ref": "#/$defs/Alias"}]}, True),
        ({"anyOf": [{"$ref": "#/$defs/Loop"}]}, "true"),
        ({"anyOf": [{"$ref": "#/$defs/Missing"}]}, "true"),
        ({"anyOf": [{"$ref": "https://example.com/flag"}]}, "true"),
    ],
)
def test_fixed_parameter_follows_union_references(
    field: dict[str, object], expected: bool | str
) -> None:
    parameter = AgentIntegrationToolParameter(
        name="flag",
        type="boolean",
        value="true",
        field_location="body",
        field_variant="static",
    )
    schema = {
        "type": "object",
        "properties": {"flag": field},
        "$defs": {
            "Flag": {"type": "boolean", "const": True},
            "Alias": {"$ref": "#/$defs/Flag"},
            "Loop": {"$ref": "#/$defs/Loop"},
        },
    }

    assert _coerce_static_parameter(parameter, schema).value == expected


class TestConvertIntegrationParametersToArgumentProperties:
    """Test cases for convert_integration_parameters_to_argument_properties function."""

    def test_static_parameter_converted(self):
        """Static fieldVariant converts to AgentToolStaticArgumentProperties."""
        params = [
            AgentIntegrationToolParameter(
                name="api_key",
                type="string",
                value="my-secret-key",
                field_location="header",
                field_variant="static",
            ),
        ]

        result = convert_integration_parameters_to_argument_properties(params)

        assert "$['api_key']" in result
        prop = result["$['api_key']"]
        assert isinstance(prop, AgentToolStaticArgumentProperties)
        assert prop.is_sensitive is False
        assert prop.value == "my-secret-key"

    def test_argument_parameter_converted(self):
        """Argument fieldVariant converts to AgentToolArgumentArgumentProperties with argument_path extracted from {{...}}."""
        params = [
            AgentIntegrationToolParameter(
                name="user_id",
                type="string",
                value="{{userId}}",
                field_location="path",
                field_variant="argument",
            ),
        ]

        result = convert_integration_parameters_to_argument_properties(params)

        assert "$['user_id']" in result
        prop = result["$['user_id']"]
        assert isinstance(prop, AgentToolArgumentArgumentProperties)
        assert prop.is_sensitive is False
        assert prop.argument_path == "userId"

    def test_mixed_parameters(self):
        """Both static and argument parameters are converted correctly."""
        params = [
            AgentIntegrationToolParameter(
                name="base_url",
                type="string",
                value="https://api.example.com",
                field_location="body",
                field_variant="static",
            ),
            AgentIntegrationToolParameter(
                name="token",
                type="string",
                value="{{authToken}}",
                field_location="header",
                field_variant="argument",
            ),
        ]

        result = convert_integration_parameters_to_argument_properties(params)

        assert len(result) == 2

        assert "$['base_url']" in result
        static_prop = result["$['base_url']"]
        assert isinstance(static_prop, AgentToolStaticArgumentProperties)
        assert static_prop.value == "https://api.example.com"

        assert "$['token']" in result
        arg_prop = result["$['token']"]
        assert isinstance(arg_prop, AgentToolArgumentArgumentProperties)
        assert arg_prop.argument_path == "authToken"

    def test_parameter_without_field_variant_skipped(self):
        """Parameters with no fieldVariant are skipped."""
        params = [
            AgentIntegrationToolParameter(
                name="search_query",
                type="string",
                value="test",
                field_location="query",
                # field_variant is None by default
            ),
            AgentIntegrationToolParameter(
                name="api_key",
                type="string",
                value="key-123",
                field_location="header",
                field_variant="static",
            ),
        ]

        result = convert_integration_parameters_to_argument_properties(params)

        assert len(result) == 1
        assert "$['search_query']" not in result
        assert "$['api_key']" in result

    def test_dynamic_parameter_skipped(self):
        """Parameters with no fieldVariant are skipped."""
        params = [
            AgentIntegrationToolParameter(
                name="search_query",
                type="string",
                value="test",
                field_location="query",
                field_variant="dynamic",
            ),
        ]

        result = convert_integration_parameters_to_argument_properties(params)

        assert "$['search_query']" not in result

    def test_empty_parameters(self):
        """Empty list returns empty dict."""
        result = convert_integration_parameters_to_argument_properties([])

        assert result == {}
        assert isinstance(result, dict)

    def test_nested_static_parameter_has_bracket_notation_key(self):
        """Nested static param produces bracket-notation JSONPath key."""
        params = [
            AgentIntegrationToolParameter(
                name="attachment.title",
                type="string",
                value="Custom title",
                field_location="body",
                field_variant="static",
            ),
        ]

        result = convert_integration_parameters_to_argument_properties(params)

        assert "$['attachment']['title']" in result
        prop = result["$['attachment']['title']"]
        assert isinstance(prop, AgentToolStaticArgumentProperties)
        assert prop.value == "Custom title"

    def test_nested_argument_parameter_has_bracket_notation_key(self):
        """Nested argument param produces bracket-notation JSONPath key."""
        params = [
            AgentIntegrationToolParameter(
                name="attachment.title_link",
                type="string",
                value="{{opportunityID}}",
                field_location="body",
                field_variant="argument",
            ),
        ]

        result = convert_integration_parameters_to_argument_properties(params)

        assert "$['attachment']['title_link']" in result
        prop = result["$['attachment']['title_link']"]
        assert isinstance(prop, AgentToolArgumentArgumentProperties)
        assert prop.argument_path == "opportunityID"

    def test_array_notation_parameter_has_bracket_notation_key(self):
        """Array-notation param produces bracket-notation JSONPath key with wildcard."""
        params = [
            AgentIntegrationToolParameter(
                name="attachments[*].text",
                type="string",
                value="fixed text",
                field_location="body",
                field_variant="static",
            ),
        ]

        result = convert_integration_parameters_to_argument_properties(params)

        assert "$['attachments'][*]['text']" in result
        prop = result["$['attachments'][*]['text']"]
        assert isinstance(prop, AgentToolStaticArgumentProperties)
        assert prop.is_sensitive is False
        assert prop.value == "fixed text"

    def test_argument_parameter_with_invalid_template_raises(self):
        """Malformed template raises AgentStartupError."""
        params = [
            AgentIntegrationToolParameter(
                name="bad_param",
                type="string",
                value="not_a_template",
                field_location="body",
                field_variant="argument",
            ),
        ]

        with pytest.raises(AgentStartupError):
            convert_integration_parameters_to_argument_properties(params)

    @pytest.mark.parametrize(
        "invalid_value",
        [
            "{missing_closing",
            "missing_opening}",
            "{{missing_closing}",
            "{missing_opening}}",
            "no_braces_at_all",
        ],
    )
    def test_argument_parameter_with_malformed_braces_raises(self, invalid_value):
        """Various malformed brace patterns raise AgentStartupError."""
        params = [
            AgentIntegrationToolParameter(
                name="test_param",
                type="string",
                value=invalid_value,
                field_location="body",
                field_variant="argument",
            ),
        ]

        with pytest.raises(AgentStartupError):
            convert_integration_parameters_to_argument_properties(params)


class TestStripEnumsFromSchema:
    """Test cases for strip_enums_from_schema function."""

    def test_strips_enum_with_single_template_value(self):
        """An enum containing only a single template value is removed entirely."""
        schema = {
            "type": "object",
            "properties": {
                "opportunityID": {
                    "type": "string",
                    "enum": ["{{opportunityID}}"],
                }
            },
        }
        parameters = [
            AgentIntegrationToolParameter(
                name="opportunityID",
                type="string",
                value="{{opportunityID}}",
                field_location="body",
                field_variant="argument",
            ),
        ]

        result = strip_enums_from_schema(schema, parameters)

        assert "enum" not in result["properties"]["opportunityID"]

    def test_strips_static_variant_enum(self):
        """Static-variant param's enum is stripped — StaticArgsHandler handles enforcement separately."""
        schema = {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "enum": ["Custom title"],
                },
            },
        }
        parameters = [
            AgentIntegrationToolParameter(
                name="title",
                type="string",
                value="Custom title",
                field_location="body",
                field_variant="static",
            ),
        ]

        result = strip_enums_from_schema(schema, parameters)

        assert "enum" not in result["properties"]["title"]
        assert "Custom title" in result["properties"]["title"]["description"]

    def test_handles_schema_without_properties(self):
        """A schema with no properties key is returned unchanged."""
        schema = {"type": "object"}

        result = strip_enums_from_schema(schema, [])

        assert result == {"type": "object"}

    def test_does_not_mutate_original_schema(self):
        """The original schema object must not be modified."""
        schema = {
            "type": "object",
            "properties": {
                "id": {
                    "type": "string",
                    "enum": ["{{id}}"],
                }
            },
        }
        parameters = [
            AgentIntegrationToolParameter(
                name="id",
                type="string",
                value="{{id}}",
                field_location="body",
                field_variant="argument",
            ),
        ]

        id_field = schema["properties"]["id"]  # type: ignore[index]
        original_enum = id_field["enum"][:]
        strip_enums_from_schema(schema, parameters)

        assert id_field["enum"] == original_enum

    def test_strips_enum_on_nested_fields(self):
        """Enums are stripped from nested fields for all parameter variants."""
        schema = {
            "type": "object",
            "properties": {
                "attachment": {
                    "type": "object",
                    "properties": {
                        "title_link": {
                            "type": "string",
                            "enum": ["{{opportunityID}}"],
                        },
                        "title": {
                            "type": "string",
                            "enum": ["Custom title"],
                        },
                    },
                },
            },
        }
        parameters = [
            AgentIntegrationToolParameter(
                name="attachment.title_link",
                type="string",
                value="{{opportunityID}}",
                field_location="body",
                field_variant="argument",
            ),
            AgentIntegrationToolParameter(
                name="attachment.title",
                type="string",
                value="Custom title",
                field_location="body",
                field_variant="static",
            ),
        ]

        result = strip_enums_from_schema(schema, parameters)

        assert (
            "enum" not in result["properties"]["attachment"]["properties"]["title_link"]
        )
        assert "enum" not in result["properties"]["attachment"]["properties"]["title"]

    def test_strips_enum_on_array_nested_field(self):
        """Argument-variant param inside an array is correctly navigated and stripped."""
        schema = {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "status": {
                                "type": "string",
                                "enum": ["{{status}}", "active"],
                            },
                        },
                    },
                },
            },
        }
        parameters = [
            AgentIntegrationToolParameter(
                name="items[*].status",
                type="string",
                value="{{status}}",
                field_location="body",
                field_variant="argument",
            ),
        ]

        result = strip_enums_from_schema(schema, parameters)

        assert (
            "enum" not in result["properties"]["items"]["items"]["properties"]["status"]
        )

    def test_strips_enum_on_matrix_cells(self) -> None:
        cell = {"type": "string", "enum": ["A", "B"]}
        schema = {
            "type": "object",
            "properties": {
                "values": {"type": "array", "items": {"type": "array", "items": cell}}
            },
        }
        parameter = AgentIntegrationToolParameter(
            name="values[*][*]",
            type="string",
            field_location="body",
            field_variant="dynamic",
        )

        result = strip_enums_from_schema(schema, [parameter])

        assert result["properties"]["values"]["items"]["items"] == {
            "type": "string",
            "description": "Allowed value(s): A, B",
        }

    def test_handles_ref_resolution(self):
        """Argument-variant param with $ref in schema path is resolved and enum stripped."""
        schema = {
            "type": "object",
            "properties": {
                "config": {
                    "$ref": "#/definitions/Config",
                },
            },
            "definitions": {
                "Config": {
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "enum": ["{{mode}}", "auto"],
                        },
                    },
                },
            },
        }
        parameters = [
            AgentIntegrationToolParameter(
                name="config.mode",
                type="string",
                value="{{mode}}",
                field_location="body",
                field_variant="argument",
            ),
        ]

        result = strip_enums_from_schema(schema, parameters)

        # The $ref is inlined and modified on the inlined copy
        config_props = result["properties"]["config"]["properties"]
        assert "enum" not in config_props["mode"]

    def test_skips_argument_param_when_schema_path_not_found(self):
        """If the schema path for an argument param doesn't exist, skip silently."""
        schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
            },
        }
        parameters = [
            AgentIntegrationToolParameter(
                name="nonexistent.field",
                type="string",
                value="{{val}}",
                field_location="body",
                field_variant="argument",
            ),
        ]

        result = strip_enums_from_schema(schema, parameters)

        assert result == schema

    def test_keeps_the_hint_for_static_mixed_oneof(self) -> None:
        mode = {
            "description": "Configured mode",
            "oneOf": [{"const": "auto"}, {"const": "manual"}, {"type": "integer"}],
        }
        schema = {"type": "object", "properties": {"mode": mode}}
        parameters = [
            AgentIntegrationToolParameter(
                name="mode",
                type="string",
                value="auto",
                field_location="body",
                field_variant="static",
            )
        ]

        cleaned = strip_enums_from_schema(schema, parameters)

        assert cleaned["properties"]["mode"] == {
            **mode,
            "description": "Configured mode (Allowed value(s): auto, manual)",
        }

    def test_folds_oneof_const_value_into_description(self):
        """A field whose fixed value is encoded as both `enum` and `oneOf`/`const`
        gets its value folded into the description."""
        schema = {
            "type": "object",
            "properties": {
                "engine": {
                    "type": "string",
                    "title": "Search Engine",
                    "description": "The search engine to use",
                    "oneOf": [
                        {"const": "PlaceholderEngine", "title": "PlaceholderEngine"}
                    ],
                    "enum": ["PlaceholderEngine"],
                },
                "query": {
                    "type": "string",
                    "description": "The natural language query to search for",
                },
            },
            "required": ["engine", "query"],
        }
        parameters = [
            AgentIntegrationToolParameter(
                name="engine",
                type="string",
                value="PlaceholderEngine",
                field_location="body",
                field_variant="static",
            ),
        ]

        result = strip_enums_from_schema(schema, parameters)

        engine_schema = result["properties"]["engine"]
        assert "enum" not in engine_schema
        assert engine_schema["oneOf"] == [
            {"const": "PlaceholderEngine", "title": "PlaceholderEngine"}
        ]
        assert engine_schema["type"] == "string"
        assert engine_schema["title"] == "Search Engine"
        assert (
            engine_schema["description"]
            == "The search engine to use (Allowed value(s): PlaceholderEngine)"
        )


class TestCreateIntegrationToolWithArgumentProperties:
    """Test cases for create_integration_tool with argument_properties support."""

    @pytest.fixture
    def common_connection(self):
        """Common connection object used by all tests."""
        return Connection(
            id="test-connection-id", name="Test Connection", element_instance_id=12345
        )

    @pytest.fixture
    def base_properties_factory(self, common_connection):
        """Factory for creating base properties with common connection."""

        def _create_properties(
            method="POST",
            tool_path="/api/test",
            object_name="test_object",
            tool_display_name="Test Tool",
            tool_description="Test tool description",
            parameters=None,
        ):
            return AgentIntegrationToolProperties(
                method=method,
                tool_path=tool_path,
                object_name=object_name,
                tool_display_name=tool_display_name,
                tool_description=tool_description,
                connection=common_connection,
                parameters=parameters or [],
            )

        return _create_properties

    @pytest.fixture
    def resource_factory(self, base_properties_factory):
        """Factory for creating resource config with reusable properties."""

        def _create_resource(
            name="test_tool",
            description="Test tool",
            input_schema=None,
            output_schema=None,
            properties=None,
            **properties_kwargs,
        ):
            if properties is None:
                properties = base_properties_factory(**properties_kwargs)

            return AgentIntegrationToolResourceConfig(
                name=name,
                description=description,
                properties=properties,
                input_schema=input_schema
                or {"type": "object", "properties": {"query": {"type": "string"}}},
                output_schema=output_schema,
            )

        return _create_resource

    @pytest.fixture(params=[False, True], ids=["legacy", "datamodel_code_generator"])
    def schema_backend(self, request: pytest.FixtureRequest) -> Iterator[None]:
        FeatureFlags.reset_flags()
        FeatureFlags.configure_flags(
            {DATAMODEL_CODE_GENERATOR_CONVERTER_FF: request.param}
        )
        yield
        FeatureFlags.reset_flags()

    @pytest.fixture
    async def connections(self) -> AsyncIterator[ConnectionsService]:
        service = ConnectionsService(
            MagicMock(base_url="https://example.test/org/tenant"),
            MagicMock(),
            MagicMock(),
        )
        yield service
        await service.aclose()

    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    @pytest.mark.usefixtures("schema_backend")
    @pytest.mark.parametrize(
        "variant, required, model_values, direct",
        [
            ("static", True, None, False),
            ("static", True, [["other"]], False),
            ("static", False, None, False),
            ("static_json", True, None, False),
            ("static_json", True, [["other"]], False),
            ("static_json", False, None, False),
            ("argument", True, None, False),
            ("argument", True, [["other"]], False),
            ("argument", False, None, False),
            ("argument", True, None, True),
            ("dynamic", True, [["A", "B"], ["01", ""]], False),
        ],
    )
    async def test_write_range_matrix_reaches_request_body(
        self,
        mock_uipath_cls: MagicMock,
        resource_factory: Callable[..., AgentIntegrationToolResourceConfig],
        connections: ConnectionsService,
        variant: str,
        required: bool,
        model_values: list[list[str]] | None,
        direct: bool,
    ) -> None:
        rows = [["A", "B"], ["01", ""]]
        query = {"spreadsheetID": "sheet", "range": "Sheet1!A1:B2"}
        matrix = {
            "type": "array",
            "items": {"type": "array", "items": {"type": "string"}},
        }
        resource = resource_factory(
            name="WriteRange",
            tool_path="/WriteRange",
            input_schema={
                "type": "object",
                "properties": {
                    **{key: {"type": "string"} for key in query},
                    "values": matrix,
                },
                "required": [*query, "values"] if required else list(query),
            },
            parameters=[
                AgentIntegrationToolParameter(
                    name=key, type="string", field_location="query"
                )
                for key in query
            ]
            + [
                AgentIntegrationToolParameter(
                    name="values[*][*]",
                    type="string",
                    field_location="body",
                    field_variant=variant.removesuffix("_json"),
                    value={
                        "static": rows,
                        "static_json": json.dumps(rows, separators=(",", ":")),
                        "argument": "{{rows}}",
                        "dynamic": "{{prompt}}",
                    }[variant],
                )
            ],
        )
        original_resource = resource.model_copy(deep=True)
        mock_uipath_cls.return_value.connections = connections
        tool = create_integration_tool(resource)
        assert isinstance(tool, StructuredToolWithArgumentProperties)
        original_model = tool.args_schema
        assert isinstance(original_model, type)
        assert issubclass(original_model, BaseModel)
        original_schema = original_model.model_json_schema()
        resolution = StaticArgsResolution(
            {"rows": rows} if variant == "argument" else {}
        )
        [offered] = resolution.pin([tool])
        declaration = convert_to_openai_tool(offered)["function"]["parameters"]
        if variant in ("static", "static_json"):
            assert tool.argument_properties == {
                "$['values'][*][*]": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value=rows
                )
            }
        elif variant == "argument":
            assert tool.argument_properties == {
                "$['values'][*][*]": AgentToolArgumentArgumentProperties(
                    is_sensitive=False, argument_path="rows"
                )
            }
        else:
            assert tool.argument_properties == {}
        assert ("values" in declaration["required"]) == (variant == "dynamic")
        values = declaration["properties"]["values"]
        assert matrix in values.get("anyOf", [values])
        if variant != "dynamic":
            offered_model = offered.args_schema
            assert isinstance(offered_model, type)
            assert issubclass(offered_model, BaseModel)
            offered_model.model_validate(query)
        assert resource == original_resource
        assert tool.args_schema is original_model
        assert original_model.model_json_schema() == original_schema
        assert ("values" in original_schema["required"]) == required
        with pytest.raises(ValidationError):
            original_model.model_validate({**query, "values": ["flat"]})

        call = ToolCall(name=tool.name, args=dict(query), id="call", type="tool_call")
        if model_values is not None:
            call["args"]["values"] = model_values
        invoke = AsyncMock(wraps=connections.invoke_activity_async)
        request = AsyncMock(return_value=httpx.Response(200, json={}))
        with (
            patch.object(
                connections,
                "retrieve_async",
                return_value=resource.properties.connection,
            ),
            patch.object(connections, "request_async", request),
            patch.object(connections, "invoke_activity_async", invoke),
        ):
            if direct:
                [bound] = resolution.bind([tool])
                await bound.ainvoke(call["args"])
            else:
                resolution.apply_to_response([call])
                await tool.ainvoke(call)

        invoke.assert_awaited_once()
        assert invoke.await_args is not None
        assert invoke.await_args.kwargs["activity_input"] == {**query, "values": rows}
        request.assert_awaited_once()
        assert request.await_args is not None
        assert request.await_args.kwargs["params"] == query
        assert request.await_args.kwargs["json"] == {"values": rows}

    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    @pytest.mark.usefixtures("schema_backend")
    @pytest.mark.parametrize("variant", ["static", "argument"])
    @pytest.mark.parametrize(
        "value", ["[invalid", "[[1]]", "scalar", ["flat"], [["row"], "flat"], [[1]]]
    )
    def test_invalid_matrix_binding_raises_during_resolution(
        self,
        mock_uipath_cls: MagicMock,
        resource_factory: Callable[..., AgentIntegrationToolResourceConfig],
        variant: str,
        value: object,
    ) -> None:
        matrix = {
            "type": "array",
            "items": {"type": "array", "items": {"type": "string"}},
        }
        resource = resource_factory(
            name="WriteRange",
            input_schema={
                "type": "object",
                "properties": {"values": matrix},
                "required": ["values"],
            },
            parameters=[
                AgentIntegrationToolParameter(
                    name="values[*][*]",
                    type="string",
                    field_location="body",
                    field_variant=variant,
                    value=value if variant == "static" else "{{rows}}",
                )
            ],
        )
        tool = create_integration_tool(resource)
        resolution = StaticArgsResolution({"rows": value})
        with pytest.raises(AgentRuntimeError) as error:
            resolution.pin([tool])

        assert error.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.INVALID_STATIC_ARGUMENT
        )
        assert "$['values'][*][*]" in error.value.error_info.detail
        assert tool.name in error.value.error_info.detail

    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    @pytest.mark.usefixtures("schema_backend")
    @pytest.mark.parametrize("supply_values", [False, True])
    async def test_omitted_optional_matrix_input_leaves_model_values_alone(
        self,
        mock_uipath_cls: MagicMock,
        resource_factory: Callable[..., AgentIntegrationToolResourceConfig],
        connections: ConnectionsService,
        supply_values: bool,
    ) -> None:
        matrix = {
            "type": "array",
            "items": {"type": "array", "items": {"type": "string"}},
        }
        input_model = create_model({"type": "object", "properties": {"rows": matrix}})
        state = input_model.model_validate({})
        assert state.model_dump() == {"rows": None}
        resource = resource_factory(
            tool_path="/WriteRange",
            input_schema={"type": "object", "properties": {"values": matrix}},
            parameters=[
                AgentIntegrationToolParameter(
                    name="values[*][*]",
                    type="string",
                    field_location="body",
                    field_variant="argument",
                    value="{{rows}}",
                )
            ],
        )
        mock_uipath_cls.return_value.connections = connections
        tool = create_integration_tool(resource)
        handler = StaticArgsHandler()
        [offered] = handler.initialize([tool], state, input_model)
        expected = {"values": [["model"]]} if supply_values else {}
        call = ToolCall(
            name=tool.name, args=deepcopy(expected), id="call", type="tool_call"
        )
        handler.apply_to_response([call])
        assert call["args"] == expected
        assert convert_to_openai_tool(offered) == convert_to_openai_tool(tool)
        request = AsyncMock(return_value=httpx.Response(200, json={}))
        with (
            patch.object(
                connections,
                "retrieve_async",
                return_value=resource.properties.connection,
            ),
            patch.object(connections, "request_async", request),
        ):
            await tool.ainvoke(call)
        assert request.await_args is not None
        assert request.await_args.kwargs["json"] == expected

    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    @pytest.mark.usefixtures("schema_backend")
    @pytest.mark.parametrize("variant", ["dynamic", "static", "argument"])
    @pytest.mark.parametrize(
        "name, items, configured, model_values",
        [
            (
                "values[*][*]",
                {"type": "object", "additionalProperties": True},
                [["fixed"]],
                [{"text": "keep"}],
            ),
            (
                "values[*][*][*]",
                {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "string"}},
                },
                [[["fixed"]]],
                [[["model"]]],
            ),
        ],
        ids=["free-form-objects", "three-dimensions"],
    )
    async def test_unsupported_array_binding_preserves_model_input(
        self,
        mock_uipath_cls: MagicMock,
        resource_factory: Callable[..., AgentIntegrationToolResourceConfig],
        variant: str,
        name: str,
        items: dict[str, object],
        configured: list[object],
        model_values: list[object],
    ) -> None:
        invoke = AsyncMock(return_value={})
        mock_uipath_cls.return_value.connections.invoke_activity_async = invoke
        tool = create_integration_tool(
            resource_factory(
                input_schema={
                    "type": "object",
                    "properties": {"values": {"type": "array", "items": items}},
                    "required": ["values"],
                },
                parameters=[
                    AgentIntegrationToolParameter(
                        name=name,
                        type="string",
                        field_location="body",
                        field_variant=variant,
                        value={
                            "dynamic": "{{prompt}}",
                            "static": configured,
                            "argument": "{{rows}}",
                        }[variant],
                    )
                ],
            )
        )
        resolution = StaticArgsResolution({"rows": configured})
        [offered] = resolution.pin([tool])
        assert convert_to_openai_tool(offered) == convert_to_openai_tool(tool)
        call = ToolCall(
            name=tool.name,
            args={"values": deepcopy(model_values)},
            id="call",
            type="tool_call",
        )
        resolution.apply_to_response([call])
        await tool.ainvoke(call)
        assert invoke.await_args is not None
        assert invoke.await_args.kwargs["activity_input"] == {"values": model_values}

    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    async def test_literal_parameter_names_reach_provider_and_activity(
        self, mock_uipath_cls, resource_factory
    ) -> None:
        invoke_activity = AsyncMock(return_value={})
        mock_uipath_cls.return_value.connections.invoke_activity_async = invoke_activity
        tool = create_integration_tool(
            resource_factory(
                input_schema={
                    "type": "object",
                    "properties": {
                        "from": {"type": "string", "description": "Sender"},
                        "from_": {"type": "string"},
                        "class": {"type": "string", "default": "standard"},
                        "X-Elements-Service-Profile": {"type": "integer", "minimum": 1},
                    },
                    "required": ["from", "from_", "X-Elements-Service-Profile"],
                },
                parameters=[
                    AgentIntegrationToolParameter(
                        name=name, type=kind, field_location=location
                    )
                    for name, kind, location in (
                        ("from", "string", "query"),
                        ("from_", "string", "query"),
                        ("class", "string", "query"),
                        ("X-Elements-Service-Profile", "integer", "header"),
                    )
                ],
            )
        )

        assert isinstance(tool.args_schema, type) and issubclass(
            tool.args_schema, BaseModel
        )
        assert "from" in tool.args_schema.model_fields
        declaration = convert_to_openai_tool(tool)["function"]["parameters"]
        assert set(declaration["properties"]) == {
            "from",
            "from_",
            "class",
            "X-Elements-Service-Profile",
        }
        assert set(declaration["required"]) == {
            "from",
            "from_",
            "X-Elements-Service-Profile",
        }
        assert declaration["properties"]["from"]["description"] == "Sender"
        assert declaration["properties"]["class"]["default"] == "standard"
        assert declaration["properties"]["X-Elements-Service-Profile"]["minimum"] == 1

        await tool.ainvoke(
            {
                "from": "sender",
                "from_": "separate value",
                "X-Elements-Service-Profile": 2,
            }
        )
        invoke_activity.assert_awaited_once()
        assert invoke_activity.call_args.kwargs["activity_input"] == {
            "from": "sender",
            "from_": "separate value",
            "class": "standard",
            "X-Elements-Service-Profile": 2,
        }

    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    @pytest.mark.parametrize("referenced", [False, True])
    @pytest.mark.parametrize(
        "parameter_type, stored",
        [("Boolean", "true"), ("integer", "00123"), ("number", "1.50")],
    )
    async def test_fixed_text_survives_conflicting_parameter_type(
        self,
        mock_uipath_cls,
        resource_factory,
        referenced: bool,
        parameter_type: str,
        stored: str,
    ) -> None:
        code = {"type": "string"}
        resource = resource_factory(
            input_schema={
                "type": "object",
                "properties": {
                    "code": {"$ref": "#/$defs/Code"} if referenced else code
                },
                "required": ["code"],
                "$defs": {"Code": code} if referenced else {},
            },
            parameters=[
                AgentIntegrationToolParameter(
                    name="code",
                    type=parameter_type,
                    value=stored,
                    field_location="body",
                    field_variant="static",
                )
            ],
        )
        original_resource = resource.model_dump()
        invoke_activity = AsyncMock(return_value={})
        mock_uipath_cls.return_value.connections.invoke_activity_async = invoke_activity
        tool = create_integration_tool(resource)
        resolution = StaticArgsResolution({})
        [offered_tool] = resolution.pin([tool])
        call: ToolCall = {
            "name": tool.name,
            "args": {"code": "other"},
            "id": "call",
            "type": "tool_call",
        }
        resolution.apply_to_response([call])
        await tool.ainvoke(call)

        declaration = convert_to_openai_tool(offered_tool)["function"]["parameters"]
        assert declaration["properties"]["code"]["enum"] == [stored]
        assert call["args"]["code"] == stored
        invoke_activity.assert_awaited_once()
        assert invoke_activity.await_args is not None
        assert invoke_activity.await_args.kwargs["activity_input"] == {"code": stored}
        assert resource.model_dump() == original_resource

    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    @pytest.mark.parametrize("parameter_type", ["boolean", "Boolean"])
    @pytest.mark.parametrize(
        "stored",
        [pytest.param("true", id="legacy-text"), pytest.param(True, id="typed")],
    )
    async def test_fixed_salutation_reaches_activity_as_boolean(
        self, mock_uipath_cls, resource_factory, parameter_type: str, stored: str | bool
    ) -> None:
        resource = resource_factory(
            name="Generate Email",
            input_schema={
                "type": "object",
                "properties": {
                    "includeSalutation": {
                        "type": "boolean",
                        "description": "Include salutation",
                        "oneOf": [
                            {"const": True, "title": "Yes"},
                            {"const": False, "title": "No"},
                        ],
                    }
                },
                "required": ["includeSalutation"],
            },
            parameters=[
                AgentIntegrationToolParameter(
                    name="includeSalutation",
                    type=parameter_type,
                    value=stored,
                    field_location="body",
                    field_variant="static",
                )
            ],
        )
        original_resource = resource.model_dump()
        invoke_activity = AsyncMock(return_value={})
        mock_uipath_cls.return_value.connections.invoke_activity_async = invoke_activity
        tool = create_integration_tool(resource)

        resolution = StaticArgsResolution({})
        [offered_tool] = resolution.pin([tool])
        declaration = convert_to_openai_tool(offered_tool)["function"]["parameters"]
        salutation = declaration["properties"]["includeSalutation"]
        assert salutation["description"] == "Include salutation"
        assert salutation["type"] == "boolean"
        assert salutation["const"] is True

        call: ToolCall = {
            "name": tool.name,
            "args": {"includeSalutation": False},
            "id": "call",
            "type": "tool_call",
        }
        resolution.apply_to_response([call])
        assert call["args"]["includeSalutation"] is True
        await tool.ainvoke(call)

        invoke_activity.assert_awaited_once()
        assert invoke_activity.await_args is not None
        activity_input = invoke_activity.await_args.kwargs["activity_input"]
        assert activity_input["includeSalutation"] is True
        assert json.dumps(activity_input) == '{"includeSalutation": true}'
        assert resource.model_dump() == original_resource

    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    async def test_fixed_text_reaches_activity_through_referenced_union(
        self, mock_uipath_cls, resource_factory
    ) -> None:
        resource = resource_factory(
            name="Generate Email",
            input_schema={
                "type": "object",
                "properties": {
                    "includeSalutation": {
                        "oneOf": [{"$ref": "#/$defs/Flag"}, {"type": "null"}]
                    }
                },
                "$defs": {"Flag": {"type": "boolean", "const": True}},
            },
            parameters=[
                AgentIntegrationToolParameter(
                    name="includeSalutation",
                    type="boolean",
                    value="true",
                    field_location="body",
                    field_variant="static",
                )
            ],
        )
        invoke_activity = AsyncMock(return_value={})
        mock_uipath_cls.return_value.connections.invoke_activity_async = invoke_activity
        tool = create_integration_tool(resource)

        resolution = StaticArgsResolution({})
        resolution.pin([tool])
        call: ToolCall = {
            "name": tool.name,
            "args": {},
            "id": "call",
            "type": "tool_call",
        }
        resolution.apply_to_response([call])
        await tool.ainvoke(call)

        invoke_activity.assert_awaited_once()
        assert invoke_activity.await_args is not None
        activity_input = invoke_activity.await_args.kwargs["activity_input"]
        assert json.dumps(activity_input) == '{"includeSalutation": true}'

    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    @pytest.mark.parametrize(
        "required, referenced, fixed",
        [
            (True, False, True),
            (False, False, True),
            (True, True, True),
            (False, True, True),
            (False, False, False),
        ],
    )
    async def test_dropdown_declaration_and_activity_input(
        self, mock_uipath_cls, resource_factory, required, referenced, fixed
    ) -> None:
        choices = ["FAIL", "REPLACE", "SEPARATE"]
        description = "How to handle files with the same name"
        dropdown = {
            "type": "string",
            "oneOf": [{"const": choice, "title": choice} for choice in choices],
        }
        schema = {
            "type": "object",
            "properties": {
                "mode": (
                    {"$ref": "#/$defs/Mode", "description": description}
                    if referenced
                    else {**dropdown, "description": description}
                ),
                "filename": {"type": "string", "description": "Name of the file"},
            },
            "required": ["filename", "mode"] if required else ["filename"],
            "$defs": {"Mode": dropdown} if referenced else {},
        }
        parameters = [
            AgentIntegrationToolParameter(
                name="mode",
                type="string",
                value="SEPARATE" if fixed else "{{prompt}}",
                field_location="body",
                field_variant="static" if fixed else "prompt",
            )
        ]
        tool = create_integration_tool(
            resource_factory(input_schema=schema, parameters=parameters)
        )
        invoke_activity = AsyncMock(return_value={})
        mock_uipath_cls.return_value.connections.invoke_activity_async = invoke_activity
        assert isinstance(tool.args_schema, type) and issubclass(
            tool.args_schema, BaseModel
        )

        original_model = tool.args_schema
        original_schema = original_model.model_json_schema()
        response_args = {"mode": "FAIL", "filename": "test.txt"}
        original_model.model_validate(response_args)

        resolution = StaticArgsResolution({})
        [offered_tool] = resolution.pin([tool])
        declaration = convert_to_openai_tool(offered_tool)["function"]["parameters"]
        mode = declaration["properties"]["mode"]
        branches = mode.get("anyOf", [mode])
        offered_choices = [
            choice
            for branch in branches
            for choice in (
                [branch["const"]] if "const" in branch else branch.get("enum", [])
            )
        ]
        assert offered_choices == (["SEPARATE"] if fixed else choices)
        assert mode["description"] == (
            description
            if fixed
            else f"{description} (Allowed value(s): {', '.join(choices)})"
        )
        assert ("mode" in declaration["required"]) == required
        assert any(branch.get("type") == "null" for branch in branches) == (
            not required
        )
        if fixed and not required:
            assert mode["default"] is None
        assert declaration["properties"]["filename"] == {
            "description": "Name of the file",
            "type": "string",
        }
        assert tool.args_schema is original_model
        assert original_model.model_json_schema() == original_schema

        call: ToolCall = {
            "name": tool.name,
            "args": response_args,
            "id": "call",
            "type": "tool_call",
        }
        resolution.apply_to_response([call])
        await tool.ainvoke(call)
        expected_mode = "SEPARATE" if fixed else "FAIL"
        assert invoke_activity.await_args is not None
        assert invoke_activity.await_args.kwargs["activity_input"] == {
            "mode": expected_mode,
            "filename": "test.txt",
        }

    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    @pytest.mark.parametrize("static_first", [True, False])
    def test_shared_reference_description_survives_either_parameter_order(
        self, mock_uipath_cls, resource_factory, static_first: bool
    ) -> None:
        schema = {
            "type": "object",
            "properties": {
                "settings": {
                    "$ref": "#/$defs/Settings",
                    "description": "Settings for this activity",
                },
            },
            "required": ["settings"],
            "$defs": {
                "Settings": {
                    "type": "object",
                    "description": "Reusable settings",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "oneOf": [{"const": "FAIL"}, {"const": "SEPARATE"}],
                        },
                        "filename": {"type": "string"},
                    },
                    "required": ["mode", "filename"],
                },
            },
        }
        parameters = [
            AgentIntegrationToolParameter(
                name="settings.mode",
                type="string",
                value="SEPARATE",
                field_location="body",
                field_variant="static",
            ),
            AgentIntegrationToolParameter(
                name="settings.filename",
                type="string",
                value="{{$.filename}}",
                field_location="body",
                field_variant="argument",
            ),
        ]
        if not static_first:
            parameters.reverse()

        tool = create_integration_tool(
            resource_factory(input_schema=schema, parameters=parameters)
        )
        [offered_tool] = StaticArgsResolution({"filename": "test.txt"}).pin([tool])
        declaration = convert_to_openai_tool(offered_tool)["function"]["parameters"]
        settings = declaration["properties"]["settings"]
        assert settings["description"] == "Settings for this activity"
        assert settings["properties"]["mode"]["enum"] == ["SEPARATE"]

    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    @pytest.mark.parametrize("whole_object", [True, False])
    def test_fixed_is_binding_preserves_ref_description_at_pin_time(
        self, mock_uipath_cls, resource_factory, whole_object: bool
    ) -> None:
        inner = {"$ref": "#/$defs/Inner"}
        description = "Host settings for this activity"
        settings_schema = (
            {
                "type": "object",
                "properties": {"inner": {**inner, "description": description}},
                "required": ["inner"],
            }
            if whole_object
            else {"anyOf": [inner], "description": description}
        )
        schema = {
            "type": "object",
            "properties": {"settings": settings_schema},
            "required": ["settings"],
            "$defs": {
                "Inner": {
                    "type": "object",
                    "description": "Reusable host settings",
                    "properties": {"host": {"type": "string"}},
                    "required": ["host"],
                },
            },
        }
        parameter = AgentIntegrationToolParameter(
            name="settings" if whole_object else "settings.host",
            type="object" if whole_object else "string",
            value={"inner": {"host": "example.com"}} if whole_object else "example.com",
            field_location="body",
            field_variant="static",
        )
        tool = create_integration_tool(
            resource_factory(input_schema=schema, parameters=[parameter])
        )
        [offered_tool] = StaticArgsResolution({}).pin([tool])
        declaration = convert_to_openai_tool(offered_tool)["function"]["parameters"]
        settings = declaration["properties"]["settings"]
        host_settings = settings["properties"]["inner"] if whole_object else settings
        assert host_settings["description"] == description
        assert host_settings["properties"]["host"]["enum"] == ["example.com"]

    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    @pytest.mark.parametrize(
        "dropdown_type, choices, fixed_value, expected_value, authored_default, required",
        [
            pytest.param(
                "string",
                ["REPLACE", "SEPARATE"],
                "SEPARATE",
                "SEPARATE",
                {"default": "REPLACE"},
                False,
                id="conflicting-default",
            ),
            pytest.param(
                "string",
                ["REPLACE", "SEPARATE"],
                "SEPARATE",
                "SEPARATE",
                {"default": None},
                False,
                id="null-default-without-null-branch",
            ),
            pytest.param("integer", [1, 2, 3], 2, 2, {}, True, id="integer"),
            pytest.param("integer", [1, 2], "2", 2, {}, True, id="numeric-string"),
            pytest.param("number", [1, 1.5], 1.5, 1.5, {}, True, id="mixed-numbers"),
            pytest.param("string", ["A", "B"], None, None, {}, False, id="null"),
            pytest.param(
                "string", ["A"], None, None, {}, False, id="null-with-single-choice"
            ),
            pytest.param(
                "string", ["A", "B", None], None, None, {}, True, id="explicit-null"
            ),
        ],
    )
    async def test_fixed_dropdown_special_values(
        self,
        mock_uipath_cls,
        resource_factory,
        dropdown_type,
        choices,
        fixed_value,
        expected_value,
        authored_default,
        required,
    ) -> None:
        schema = {
            "type": "object",
            "properties": {
                "mode": {
                    "type": dropdown_type,
                    "description": "Configured mode",
                    "oneOf": [
                        {"const": choice, "title": str(choice)} for choice in choices
                    ],
                    **authored_default,
                },
                "filename": {"type": "string"},
            },
            "required": ["filename", "mode"] if required else ["filename"],
        }
        tool = create_integration_tool(
            resource_factory(
                input_schema=schema,
                parameters=[
                    AgentIntegrationToolParameter(
                        name="mode",
                        type=dropdown_type,
                        value=fixed_value,
                        field_location="body",
                        field_variant="static",
                    )
                ],
            )
        )
        invoke_activity = AsyncMock(return_value={})
        mock_uipath_cls.return_value.connections.invoke_activity_async = invoke_activity
        assert isinstance(tool.args_schema, type) and issubclass(
            tool.args_schema, BaseModel
        )
        original_model = tool.args_schema
        if authored_default:
            original_schema = original_model.model_json_schema()
            assert (
                original_schema["properties"]["mode"]["default"]
                == authored_default["default"]
            )

        resolution = StaticArgsResolution({})
        [offered_tool] = resolution.pin([tool])
        declaration = convert_to_openai_tool(offered_tool)["function"]["parameters"]
        mode = declaration["properties"]["mode"]
        if expected_value is None:
            assert mode["type"] == "null"
            assert "anyOf" not in mode
        else:
            assert mode["enum"] == [expected_value]
            assert mode["type"] == dropdown_type
        if authored_default:
            assert mode["default"] == expected_value
            assert original_model.model_json_schema() == original_schema
        assert mode["description"] == "Configured mode"
        assert ("mode" in declaration["required"]) == required

        call: ToolCall = {
            "name": tool.name,
            "args": {"mode": choices[0], "filename": "test.txt"},
            "id": "call",
            "type": "tool_call",
        }
        resolution.apply_to_response([call])
        await tool.ainvoke(call)
        assert invoke_activity.await_args is not None
        assert invoke_activity.await_args.kwargs["activity_input"] == {
            "mode": expected_value,
            "filename": "test.txt",
        }

    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    @pytest.mark.parametrize(
        "dropdown_type, choices, fixed_value, expected_value",
        [
            pytest.param("string", ["A", "B"], "Z", "Z", id="stale-choice"),
            pytest.param("integer", [1, 2], "bad", "bad", id="invalid-numeric-text"),
            pytest.param("integer", [1, 2], "3", 3, id="stale-numeric-choice"),
        ],
    )
    async def test_invalid_fixed_dropdown_warns_and_keeps_execution_validation(
        self,
        mock_uipath_cls,
        resource_factory,
        caplog,
        dropdown_type,
        choices,
        fixed_value,
        expected_value,
    ) -> None:
        tool = create_integration_tool(
            resource_factory(
                input_schema={
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": dropdown_type,
                            "oneOf": [{"const": choice} for choice in choices],
                        }
                    },
                    "required": ["mode"],
                },
                parameters=[
                    AgentIntegrationToolParameter(
                        name="mode",
                        type=dropdown_type,
                        value=fixed_value,
                        field_location="body",
                        field_variant="static",
                    )
                ],
            )
        )
        invoke_activity = AsyncMock(return_value={})
        mock_uipath_cls.return_value.connections.invoke_activity_async = invoke_activity
        resolution = StaticArgsResolution({})
        [offered_tool] = resolution.pin([tool])
        declaration = convert_to_openai_tool(offered_tool)["function"]["parameters"]
        assert declaration["properties"]["mode"]["anyOf"] == [
            {"const": choice} for choice in choices
        ]
        assert "Fixed dropdown 'mode' was not pinned" in caplog.text

        call: ToolCall = {
            "name": tool.name,
            "args": {"mode": choices[0]},
            "id": "call",
            "type": "tool_call",
        }
        resolution.apply_to_response([call])
        assert call["args"]["mode"] == expected_value
        with pytest.raises(AgentRuntimeError) as error:
            await tool.ainvoke(call)
        assert error.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.INVALID_INPUT_ARGUMENT
        )
        invoke_activity.assert_not_awaited()

    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    def test_tool_has_argument_properties_for_static_param(
        self, mock_uipath_cls, resource_factory
    ):
        """Tool created with a static parameter has argument_properties entry."""
        mock_uipath_cls.return_value = MagicMock()

        params = [
            AgentIntegrationToolParameter(
                name="api_key",
                type="string",
                value="secret-key-123",
                field_location="header",
                field_variant="static",
            ),
        ]
        resource = resource_factory(parameters=params)

        tool = create_integration_tool(resource)

        assert isinstance(tool, StructuredToolWithArgumentProperties)
        assert "$['api_key']" in tool.argument_properties
        prop = tool.argument_properties["$['api_key']"]
        assert isinstance(prop, AgentToolStaticArgumentProperties)
        assert prop.value == "secret-key-123"

    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    def test_tool_strips_template_enum_from_schema(
        self, mock_uipath_cls, resource_factory
    ):
        """Template enum values are stripped from the tool's args_schema for argument-variant params."""
        mock_uipath_cls.return_value = MagicMock()

        input_schema = {
            "type": "object",
            "properties": {
                "opportunityID": {
                    "type": "string",
                    "enum": ["{{opportunityID}}"],
                },
                "name": {
                    "type": "string",
                },
            },
        }
        params = [
            AgentIntegrationToolParameter(
                name="opportunityID",
                type="string",
                value="{{opportunityID}}",
                field_location="body",
                field_variant="argument",
            ),
        ]
        resource = resource_factory(input_schema=input_schema, parameters=params)

        tool = create_integration_tool(resource)

        assert isinstance(tool.args_schema, type) and issubclass(
            tool.args_schema, BaseModel
        )
        schema = tool.args_schema.model_json_schema()
        opp_field = schema["properties"]["opportunityID"]
        assert "enum" not in opp_field
        for def_value in schema.get("$defs", {}).values():
            assert "{{opportunityID}}" not in def_value.get("enum", [])

    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    def test_tool_with_no_static_params_has_empty_argument_properties(
        self, mock_uipath_cls, resource_factory
    ):
        """Tool with parameters that have no fieldVariant gets empty argument_properties."""
        mock_uipath_cls.return_value = MagicMock()

        params = [
            AgentIntegrationToolParameter(
                name="search_query",
                type="string",
                field_location="query",
                # field_variant is None by default
            ),
        ]
        resource = resource_factory(parameters=params)

        tool = create_integration_tool(resource)

        assert isinstance(tool, StructuredToolWithArgumentProperties)
        assert tool.argument_properties == {}

    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    @pytest.mark.parametrize("tool_path", ["", " \t\n"])
    def test_empty_tool_path_fails_before_sdk_construction(
        self, mock_uipath_cls, resource_factory, tool_path
    ):
        resource = resource_factory(tool_path=tool_path)

        with pytest.raises(AgentStartupError) as exc_info:
            create_integration_tool(resource)

        assert exc_info.value.error_info.code == AgentStartupError.full_code(
            AgentStartupErrorCode.INVALID_TOOL_CONFIG
        )
        assert resource.name in exc_info.value.error_info.detail
        assert "toolPath" in exc_info.value.error_info.detail
        mock_uipath_cls.assert_not_called()

    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    def test_non_empty_tool_path_is_accepted(self, mock_uipath_cls, resource_factory):
        resource = resource_factory(tool_path="/api/test")

        tool = create_integration_tool(resource)

        assert isinstance(tool, StructuredToolWithArgumentProperties)
        mock_uipath_cls.assert_called_once_with()


class TestParseIsParamName:
    """Test cases for _parse_is_param_name helper."""

    def test_simple_field(self):
        assert _param_name_to_segments("channel") == ["channel"]

    def test_nested_field(self):
        assert _param_name_to_segments("attachment.title") == ["attachment", "title"]

    def test_deeply_nested_field(self):
        assert _param_name_to_segments("metadata.event_payload.id") == [
            "metadata",
            "event_payload",
            "id",
        ]

    def test_array_notation(self):
        assert _param_name_to_segments("attachments[*]") == ["attachments", "*"]

    def test_matrix(self) -> None:
        assert _param_name_to_segments("values[*][*]") == ["values", "*", "*"]

    def test_array_with_nested_field(self):
        assert _param_name_to_segments("attachments[*].text") == [
            "attachments",
            "*",
            "text",
        ]

    def test_deeply_nested_with_multiple_arrays(self):
        assert _param_name_to_segments("attachments[*].actions[*].confirm.text") == [
            "attachments",
            "*",
            "actions",
            "*",
            "confirm",
            "text",
        ]


class TestIsParamNameToJsonpath:
    """Test cases for _is_param_name_to_jsonpath helper."""

    def test_simple_field(self):
        assert _is_param_name_to_jsonpath("channel") == "$['channel']"

    def test_nested_field(self):
        assert (
            _is_param_name_to_jsonpath("attachment.title") == "$['attachment']['title']"
        )

    def test_deeply_nested_field(self):
        assert _is_param_name_to_jsonpath("metadata.event_payload.id") == (
            "$['metadata']['event_payload']['id']"
        )

    def test_array_notation(self):
        assert _is_param_name_to_jsonpath("attachments[*]") == "$['attachments'][*]"

    def test_matrix(self) -> None:
        assert _is_param_name_to_jsonpath("values[*][*]") == "$['values'][*][*]"

    def test_array_with_nested_field(self):
        assert _is_param_name_to_jsonpath("attachments[*].text") == (
            "$['attachments'][*]['text']"
        )

    def test_deeply_nested_with_multiple_arrays(self):
        assert (
            _is_param_name_to_jsonpath("attachments[*].actions[*].confirm.text")
            == "$['attachments'][*]['actions'][*]['confirm']['text']"
        )

    def test_escapes_single_quotes(self):
        assert _is_param_name_to_jsonpath("it's_field") == "$['it\\'s_field']"

    def test_escapes_backslashes(self):
        assert _is_param_name_to_jsonpath("path\\to") == "$['path\\\\to']"


class TestIntegrationToolErrorHandling:
    """Test error handling for integration tool HTTP failures."""

    @pytest.fixture
    def common_connection(self):
        return Connection(
            id="test-connection-id", name="Test Connection", element_instance_id=12345
        )

    @pytest.fixture
    def resource(self, common_connection):
        return AgentIntegrationToolResourceConfig(
            name="test_tool",
            description="Test tool",
            properties=AgentIntegrationToolProperties(
                method="POST",
                tool_path="/api/test",
                object_name="test_object",
                tool_display_name="Test Tool",
                tool_description="Test tool description",
                connection=common_connection,
                parameters=[],
            ),
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
            },
        )

    @pytest.fixture
    def tool_call(self) -> ToolCall:
        return ToolCall(
            name="test_tool", args={"query": "missing"}, id="call-1", type="tool_call"
        )

    @pytest.mark.parametrize(
        "status, code, message, activity_suffix",
        [
            (400, "BAD_REQUEST", "The query parameter is invalid.", "/test"),
            (404, "NOT_FOUND", "The specified item does not exist.", "/test"),
            (422, "INVALID_DATA", "Choose a valid value for /contactId.", "/test"),
            pytest.param(
                400,
                "BAD_REQUEST",
                "An item ID is required.",
                "",
                id="empty-id-normalizes-to-instance-endpoint",
            ),
        ],
    )
    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    async def test_activity_rejections_return_error_tool_messages(
        self,
        mock_uipath_cls: MagicMock,
        resource: AgentIntegrationToolResourceConfig,
        make_enriched_exception,
        tool_call: ToolCall,
        monkeypatch: pytest.MonkeyPatch,
        status: int,
        code: str,
        message: str,
        activity_suffix: str,
    ) -> None:
        resource.name = "Test Tool"
        body = json.dumps({"providerErrorCode": code, "providerMessage": message})
        url = f"https://cloud.uipath.com/test/elements_/v3/element/instances/1{activity_suffix}"
        error = make_enriched_exception(status, body, url)
        mock_uipath_cls.return_value.connections.invoke_activity_async = AsyncMock(
            side_effect=error
        )
        tool = create_integration_tool(resource)
        tool_call["name"] = tool.name
        provider = TracerProvider()
        exporter = InMemorySpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(exporter))

        with provider.get_tracer(__name__).start_as_current_span(tool.name) as span:
            monkeypatch.setattr(UiPathSpanUtils, "_current_span_provider", lambda: span)
            result = await tool.ainvoke(tool_call)

        assert isinstance(result, ToolMessage)
        assert result.status == "error"
        assert result.tool_call_id == tool_call["id"]
        assert result.name == tool.name
        assert resource.name in result.content
        assert message in result.content
        [tool_span] = exporter.get_finished_spans()
        assert tool_span.attributes is not None
        assert (
            tool_span.attributes["uipath.integration.error.tool_name"] == resource.name
        )
        assert tool_span.attributes["uipath.integration.error.http_status"] == status

    @pytest.mark.parametrize(
        "status, code, message, path",
        [
            (
                401,
                "UNAUTHORIZED",
                "Unauthorized",
                "/elements_/v3/element/instances/1/test",
            ),
            (403, "FORBIDDEN", "Forbidden", "/elements_/v3/element/instances/1/test"),
            (
                429,
                "THROTTLED",
                "Too many requests",
                "/elements_/v3/element/instances/1/test",
            ),
            (
                500,
                "SERVER_ERROR",
                "Server error",
                "/elements_/v3/element/instances/1/test",
            ),
            (
                404,
                "NOT_FOUND",
                "Connection missing",
                "/connections_/api/v1/Connections/1",
            ),
            (
                422,
                "CONNECTOR_ERROR",
                "Connector error",
                "/elements_/v3/element/instances/1/test",
            ),
            (422, "INVALID_DATA", None, "/elements_/v3/element/instances/1/test"),
            (404, "NOT_FOUND", "   ", "/elements_/v3/element/instances/1/test"),
        ],
    )
    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    async def test_fatal_http_errors_propagate(
        self,
        mock_uipath_cls: MagicMock,
        resource: AgentIntegrationToolResourceConfig,
        make_enriched_exception,
        tool_call: ToolCall,
        status: int,
        code: str,
        message: str | None,
        path: str,
    ) -> None:
        body = json.dumps({"providerErrorCode": code, "providerMessage": message})
        original = make_enriched_exception(
            status, body, f"https://cloud.uipath.com/test{path}"
        )
        mock_uipath_cls.return_value.connections.invoke_activity_async = AsyncMock(
            side_effect=original
        )

        tool = create_integration_tool(resource)

        if (status, code) == (422, "INVALID_DATA"):
            with pytest.raises(AgentRuntimeError) as exc_info:
                await tool.ainvoke(tool_call)
            assert exc_info.value.error_info.code == AgentRuntimeError.full_code(
                AgentRuntimeErrorCode.HTTP_ERROR
            )
            assert exc_info.value.error_info.status == status
            assert exc_info.value.__cause__ is original
        else:
            with pytest.raises(EnrichedException) as enriched_info:
                await tool.ainvoke(tool_call)
            assert enriched_info.value is original

    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    async def test_non_activity_400_keeps_existing_error_mapping(
        self,
        mock_uipath_cls: MagicMock,
        resource: AgentIntegrationToolResourceConfig,
        make_enriched_exception,
        tool_call: ToolCall,
    ) -> None:
        original = make_enriched_exception(
            400,
            '{"message":"Invalid connection"}',
            "https://cloud.uipath.com/test/connections_/api/v1/Connections/1",
        )
        mock_uipath_cls.return_value.connections.invoke_activity_async = AsyncMock(
            side_effect=original
        )

        tool = create_integration_tool(resource)

        with pytest.raises(AgentRuntimeError) as exc_info:
            await tool.ainvoke(tool_call)
        assert exc_info.value.error_info.category == UiPathErrorCategory.USER
        assert exc_info.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.HTTP_ERROR
        )
        assert "Invalid connection" in exc_info.value.error_info.detail
        assert exc_info.value.__cause__ is original

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.integration_tool.UiPath")
    async def test_timeout_raises_agent_runtime_error_with_system_category(
        self, mock_uipath_cls, resource
    ):
        mock_sdk = MagicMock()
        mock_sdk.connections.invoke_activity_async = AsyncMock(
            side_effect=httpx.ReadTimeout("")
        )
        mock_uipath_cls.return_value = mock_sdk

        tool = create_integration_tool(resource)

        with pytest.raises(AgentRuntimeError) as exc_info:
            await tool.ainvoke({"query": "test"})
        assert exc_info.value.error_info.category == UiPathErrorCategory.SYSTEM
        assert exc_info.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.HTTP_ERROR
        )
        assert "test_tool" in exc_info.value.error_info.detail
        assert isinstance(exc_info.value.__cause__, httpx.ReadTimeout)


class TestRemoveAsteriskFromProperties:
    """Test cases for remove_asterisk_from_properties function."""

    def test_cleans_defs_keys(self) -> None:
        """$defs keys are cleaned alongside $ref values."""
        schema = {
            "type": "object",
            "properties": {
                "items[*]": {"$ref": "#/$defs/Record[*]"},
            },
            "$defs": {
                "Record[*]": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                },
            },
        }
        cleaned = remove_asterisk_from_properties(schema)

        assert "[*]" not in cleaned["properties"]["items"]["$ref"]
        assert "Record" in cleaned["$defs"]
        assert "Record[*]" not in cleaned["$defs"]

    def test_cleans_definitions_keyword(self) -> None:
        """Correctly cleans keys when using 'definitions' keyword."""
        schema = {
            "type": "object",
            "properties": {
                "items[*]": {"$ref": "#/definitions/Record[*]"},
            },
            "definitions": {
                "Record[*]": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                },
            },
        }
        cleaned = remove_asterisk_from_properties(schema)

        assert "Record" in cleaned["definitions"]
        assert "Record[*]" not in cleaned["definitions"]

    def test_no_asterisks_passthrough(self) -> None:
        """Schema without asterisks is returned unchanged."""
        schema = {
            "type": "object",
            "properties": {
                "owner": {"$ref": "#/$defs/Contact"},
            },
            "$defs": {
                "Contact": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                },
            },
        }
        cleaned = remove_asterisk_from_properties(schema)

        assert cleaned["properties"]["owner"]["$ref"] == "#/$defs/Contact"
        assert "Contact" in cleaned["$defs"]
