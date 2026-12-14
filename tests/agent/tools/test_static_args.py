"""Tests for static_args.py module."""

from datetime import datetime
from typing import Any

import pytest
from langchain_core.messages import ToolCall
from pydantic import BaseModel, Field
from uipath.agent.models.agent import (
    AgentToolArgumentArgumentProperties,
    AgentToolArgumentProperties,
    AgentToolArrayBuilderArgumentProperties,
    AgentToolObjectBuilderArgumentProperties,
    AgentToolStaticArgumentProperties,
    AgentToolTextBuilderArgumentProperties,
    TextToken,
    TextTokenType,
)
from uipath.core.feature_flags import FeatureFlags
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)
from uipath_langchain.agent.react.jsonschema_pydantic_converter import (
    DATAMODEL_CODE_GENERATOR_CONVERTER_FF,
    create_model,
)
from uipath_langchain.agent.tools.argument_properties_mixin import (
    ArgumentPropertiesMixin,
)
from uipath_langchain.agent.tools.static_args import (
    StaticArgsHandler,
    StaticArgsResolution,
    apply_static_args,
    resolve_static_args,
)
from uipath_langchain.agent.tools.structured_tool_with_argument_properties import (
    StructuredToolWithArgumentProperties,
)


class SimpleInput(BaseModel):
    """Simple input model for testing."""

    host: str
    port: int = Field(default=8080)
    api_key: str


def _create_tool(
    name: str,
    argument_properties: dict[str, AgentToolArgumentProperties],
    args_schema: type[BaseModel] = SimpleInput,
) -> StructuredToolWithArgumentProperties:
    async def tool_fn(**kwargs: Any) -> str:
        return "ok"

    return StructuredToolWithArgumentProperties(
        name=name,
        description="A test tool",
        args_schema=args_schema,
        coroutine=tool_fn,
        output_type=None,
        argument_properties=argument_properties,
    )


class EmptyInput(BaseModel):
    """Empty input schema for tests that don't need agent input."""

    pass


def _make_tool_call(name: str, args: dict[str, Any] | None = None) -> ToolCall:
    return ToolCall(name=name, args=args or {}, id="1", type="tool_call")


class TestStaticArgsHandler:
    """Test cases for StaticArgsHandler."""

    def test_initialize_resolves_static_argument_properties(self):
        """Test that initialize resolves static argument properties."""
        tool = _create_tool(
            "test_tool",
            {
                "$['host']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="api.example.com"
                ),
            },
        )
        handler = StaticArgsHandler()
        handler.initialize([tool], EmptyInput(), EmptyInput)

        call = _make_tool_call("test_tool")
        handler.apply_to_response([call])
        assert call["args"]["host"] == "api.example.com"

    def test_initialize_extracts_from_agent_input(self):
        """Test that initialize resolves AgentToolArgumentArgumentProperties from agent input."""

        class InputSchema(BaseModel):
            userId: str
            searchQuery: str

        class ToolArgs(BaseModel):
            user_id: str
            query: str

        tool = _create_tool(
            "test_tool",
            {
                "$['user_id']": AgentToolArgumentArgumentProperties(
                    is_sensitive=False, argument_path="userId"
                ),
                "$['query']": AgentToolArgumentArgumentProperties(
                    is_sensitive=False, argument_path="searchQuery"
                ),
            },
            args_schema=ToolArgs,
        )
        handler = StaticArgsHandler()
        state = InputSchema(userId="user123", searchQuery="test search")
        handler.initialize([tool], state, InputSchema)

        call = _make_tool_call("test_tool")
        handler.apply_to_response([call])
        assert call["args"]["user_id"] == "user123"
        assert call["args"]["query"] == "test search"

    def test_initialize_with_mixed_static_and_argument_properties(self):
        """Test initialize with both static and argument properties."""

        class InputSchema(BaseModel):
            userId: str

        class ToolArgs(BaseModel):
            api_key: str
            user_id: str

        tool = _create_tool(
            "test_tool",
            {
                "$['api_key']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="secret_key"
                ),
                "$['user_id']": AgentToolArgumentArgumentProperties(
                    is_sensitive=False, argument_path="userId"
                ),
            },
            args_schema=ToolArgs,
        )
        handler = StaticArgsHandler()
        handler.initialize([tool], InputSchema(userId="user456"), InputSchema)

        call = _make_tool_call("test_tool")
        handler.apply_to_response([call])
        assert call["args"]["api_key"] == "secret_key"
        assert call["args"]["user_id"] == "user456"

    def test_initialize_skips_missing_argument_values(self):
        """Test that argument properties referencing missing agent input keys are skipped."""

        class InputSchema(BaseModel):
            existingArg: str
            missingArg: str = ""

        class ToolArgs(BaseModel):
            existing_param: str
            missing_param: str = ""

        tool = _create_tool(
            "test_tool",
            {
                "$['existing_param']": AgentToolArgumentArgumentProperties(
                    is_sensitive=False, argument_path="existingArg"
                ),
                "$['missing_param']": AgentToolArgumentArgumentProperties(
                    is_sensitive=False, argument_path="nonExistentField"
                ),
            },
            args_schema=ToolArgs,
        )
        handler = StaticArgsHandler()
        handler.initialize([tool], InputSchema(existingArg="exists"), InputSchema)

        call = _make_tool_call("test_tool")
        handler.apply_to_response([call])
        assert call["args"]["existing_param"] == "exists"
        assert "missing_param" not in call["args"]

    def test_initialize_with_all_argument_properties_unresolved(self):
        """A tool whose argument properties all resolve to nothing is returned
        unchanged and threads no static args into the call."""

        class InputSchema(BaseModel):
            present: str = ""

        tool = _create_tool(
            "test_tool",
            {
                "$['query']": AgentToolArgumentArgumentProperties(
                    is_sensitive=False, argument_path="absentField"
                ),
            },
        )
        handler = StaticArgsHandler()
        processed_tools = handler.initialize([tool], InputSchema(), InputSchema)

        # No static args resolved, so the original tool passes through unmodified.
        assert processed_tools[0] is tool

        call = _make_tool_call("test_tool", {"host": "h"})
        handler.apply_to_response([call])
        assert call["args"] == {"host": "h"}

    @pytest.mark.parametrize(
        "bad_path",
        ["output.", "$.foo.", "foo[", "$.foo[*", "", "$['a'"],
        ids=[
            "trailing-dot",
            "trailing-dot-dollar",
            "open-bracket",
            "open-filter",
            "empty",
            "open-quote",
        ],
    )
    def test_initialize_raises_typed_error_on_malformed_argument_path(
        self, bad_path: str
    ):
        """A malformed (truncated) JSONPath argument_path surfaces as a typed
        SYSTEM AgentRuntimeError naming the tool, argument, and offending path -
        not an opaque jsonpath_ng JsonPathParserError that lands as Unknown
        (SRE-610701 cat-5)."""

        class InputSchema(BaseModel):
            present: str = ""

        tool = _create_tool(
            "verification_tool",
            {
                "$['query']": AgentToolArgumentArgumentProperties(
                    is_sensitive=False, argument_path=bad_path
                ),
            },
        )
        handler = StaticArgsHandler()

        with pytest.raises(AgentRuntimeError) as exc_info:
            handler.initialize([tool], InputSchema(), InputSchema)

        error = exc_info.value
        assert error.error_info.category == UiPathErrorCategory.SYSTEM
        assert error.error_info.code.endswith(
            AgentRuntimeErrorCode.INVALID_STATIC_ARGUMENT.value
        )
        # The offending path, argument key, and tool name must all be named so
        # the failure is debuggable (the raw error names none of them).
        assert repr(bad_path) in error.error_info.detail
        assert "$['query']" in error.error_info.detail
        assert "verification_tool" in error.error_info.detail

    def test_apply_to_response_merges_with_existing_args(self):
        """Test that apply_to_response merges static args with existing tool call args."""
        tool = _create_tool(
            "test_tool",
            {
                "$['host']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="api.example.com"
                ),
            },
        )
        handler = StaticArgsHandler()
        handler.initialize([tool], EmptyInput(), EmptyInput)

        call = _make_tool_call("test_tool", {"port": 8080, "path": "/api"})
        handler.apply_to_response([call])
        assert call["args"] == {
            "host": "api.example.com",
            "port": 8080,
            "path": "/api",
        }

    def test_apply_to_response_ignores_unknown_tools(self):
        """Test that apply_to_response ignores tool calls for tools without static args."""
        tool = _create_tool(
            "test_tool",
            {
                "$['host']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="api.example.com"
                ),
            },
        )
        handler = StaticArgsHandler()
        handler.initialize([tool], EmptyInput(), EmptyInput)

        call = _make_tool_call("other_tool", {"query": "hello"})
        handler.apply_to_response([call])
        assert call["args"] == {"query": "hello"}

    def test_initialize_keeps_the_resolution_for_the_same_input(self):
        """Repeated calls with unchanged input reuse the schema-modified tool."""
        tool = _create_tool(
            "test_tool",
            {
                "$['host']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="api.example.com"
                ),
            },
        )
        handler = StaticArgsHandler()
        [tool_first] = handler.initialize([tool], EmptyInput(), EmptyInput)
        [tool_second] = handler.initialize([tool], EmptyInput(), EmptyInput)
        assert tool_first is tool_second
        assert tool_first is not tool

    def test_initialize_returns_schema_modified_tools(self):
        """Test that initialize returns tools with schema modifications applied."""
        tool = _create_tool(
            "test_tool",
            {
                "$['host']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="api.example.com"
                ),
                "$['api_key']": AgentToolStaticArgumentProperties(
                    is_sensitive=True, value="secret-key-123"
                ),
            },
        )
        handler = StaticArgsHandler()
        processed_tools = handler.initialize([tool], EmptyInput(), EmptyInput)

        assert len(processed_tools) == 1
        modified_tool = processed_tools[0]
        assert modified_tool is not tool
        assert isinstance(modified_tool.args_schema, type) and issubclass(
            modified_tool.args_schema, BaseModel
        )
        assert isinstance(modified_tool, StructuredToolWithArgumentProperties)
        schema = modified_tool.args_schema.model_json_schema()
        assert "pre-configured" in schema["properties"]["api_key"]["description"]
        assert "api_key" not in schema["required"]
        host_def = schema["$defs"]["Host"]
        assert host_def["enum"] == ["api.example.com"]

    @pytest.mark.parametrize(
        "tool_type, binding",
        [
            pytest.param(
                "process",
                AgentToolStaticArgumentProperties(is_sensitive=False, value="auto"),
                id="static-process",
            ),
            pytest.param(
                "integration",
                AgentToolArgumentArgumentProperties(
                    is_sensitive=False, argument_path="$['selected_mode']"
                ),
                id="agent-input-integration",
            ),
        ],
    )
    def test_literal_union_pinning_is_limited_to_fixed_is_bindings(
        self, tool_type: str, binding: AgentToolArgumentProperties
    ) -> None:
        choices = [{"const": "auto"}, {"const": "manual"}]
        tool = _create_tool(
            "test_tool",
            {"$['mode']": binding},
            args_schema=create_model(
                {
                    "type": "object",
                    "properties": {"mode": {"oneOf": choices}},
                    "required": ["mode"],
                }
            ),
        )
        tool.metadata = {"tool_type": tool_type}

        resolution = StaticArgsResolution({"selected_mode": "auto"})
        [offered_tool] = resolution.pin([tool])
        schema = offered_tool.tool_call_schema
        assert isinstance(schema, type) and issubclass(schema, BaseModel)
        assert schema.model_json_schema()["properties"]["mode"].get("anyOf") == choices
        call = _make_tool_call(tool.name, {"mode": "manual"})
        resolution.apply_to_response([call])
        assert call["args"] == {"mode": "auto"}

    def test_process_binding_keeps_the_reference_definition_description(self) -> None:
        class Config(BaseModel):
            """Description from the definition."""

            host: str

        class Input(BaseModel):
            config: Config = Field(description="Description from the property.")

        tool = _create_tool(
            "test_tool",
            {
                "$['config']['host']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="example.com"
                )
            },
            args_schema=Input,
        )
        tool.metadata = {"tool_type": "process"}

        [offered_tool] = StaticArgsResolution({}).pin([tool])
        schema = offered_tool.tool_call_schema
        assert isinstance(schema, type) and issubclass(schema, BaseModel)
        declaration = schema.model_json_schema()
        config_ref = declaration["properties"]["config"]["$ref"]
        config = declaration["$defs"][config_ref.rsplit("/", 1)[-1]]
        assert config["description"] == "Description from the definition."

    def test_initialize_returns_original_tool_when_no_static_args(self):
        """Test that tools without static argument properties are returned as-is."""
        tool = _create_tool("test_tool", {})
        handler = StaticArgsHandler()
        processed_tools = handler.initialize([tool], EmptyInput(), EmptyInput)

        assert len(processed_tools) == 1
        assert processed_tools[0] is tool

    def test_initialize_keeps_static_args_when_schema_is_not_a_model(self):
        """A tool without a dict/BaseModel schema can't be schema-filtered, so its
        static args pass through unchanged and the tool is returned as-is."""

        async def tool_fn(**kwargs: Any) -> str:
            return "ok"

        tool = StructuredToolWithArgumentProperties(
            name="test_tool",
            description="A test tool",
            args_schema=None,
            coroutine=tool_fn,
            output_type=None,
            argument_properties={
                "$['x']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="v"
                ),
            },
        )
        handler = StaticArgsHandler()
        processed_tools = handler.initialize([tool], EmptyInput(), EmptyInput)
        assert processed_tools[0] is tool

        call = _make_tool_call("test_tool")
        handler.apply_to_response([call])
        assert call["args"] == {"x": "v"}

    def test_initialize_skips_nonexistent_schema_fields(self):
        """Test that static properties referencing nonexistent schema fields are skipped."""
        tool = _create_tool(
            "test_tool",
            {
                "$['nonexistent_field']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="test"
                ),
                "$['host']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="api.example.com"
                ),
            },
        )
        handler = StaticArgsHandler()
        processed_tools = handler.initialize([tool], EmptyInput(), EmptyInput)

        modified_tool = processed_tools[0]
        assert isinstance(modified_tool.args_schema, type) and issubclass(
            modified_tool.args_schema, BaseModel
        )
        schema = modified_tool.args_schema.model_json_schema()
        host_def = schema["$defs"]["Host"]
        assert host_def["enum"] == ["api.example.com"]
        assert "nonexistent_field" not in schema["properties"]

    def test_static_arg_skipped_from_schema_is_not_applied_to_tool_call(self):
        """
        A static argument whose path cannot be applied to the schema (e.g. the
        Integration-Service ``generateSchema`` button element, which is not a real
        schema property) is correctly skipped during schema modification but must
        also be stripped from the values threaded into the tool call. Otherwise the
        leaked key is rejected by the synthesized strict (``extra='forbid'``) model.
        """
        dict_schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        }

        async def tool_fn(**kwargs: Any) -> str:
            return "ok"

        tool = StructuredToolWithArgumentProperties(
            name="Search_using_String",
            description="An Integration-Service tool",
            args_schema=dict_schema,
            coroutine=tool_fn,
            output_type=None,
            argument_properties={
                "$['generateSchema']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value=None
                ),
            },
        )
        handler = StaticArgsHandler()
        processed_tools = handler.initialize([tool], EmptyInput(), EmptyInput)
        modified_tool = processed_tools[0]

        call = _make_tool_call("Search_using_String", {"query": "hello"})
        handler.apply_to_response([call])

        # The un-inlineable path must not leak into the tool call args.
        assert "generateSchema" not in call["args"]
        assert call["args"] == {"query": "hello"}

        # The applied args must validate against the synthesized strict model.
        assert isinstance(modified_tool.args_schema, type) and issubclass(
            modified_tool.args_schema, BaseModel
        )
        modified_tool.args_schema.model_validate(call["args"])

    def test_initialize_raises_for_non_dict_object_static_value(self):
        """A non-dict static value for an object-typed field is fatal, not skipped."""

        class NestedConfig(BaseModel):
            a: str

        class ToolArgs(BaseModel):
            cfg: NestedConfig

        tool = _create_tool(
            "test_tool",
            {
                "$['cfg']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="not-a-dict"
                ),
            },
            args_schema=ToolArgs,
        )
        handler = StaticArgsHandler()

        with pytest.raises(AgentRuntimeError) as exc_info:
            handler.initialize([tool], EmptyInput(), EmptyInput)

        assert exc_info.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.INVALID_STATIC_ARGUMENT
        )
        assert exc_info.value.error_info.category == UiPathErrorCategory.USER


class TestApplyStaticArgs:
    """Test cases for apply_static_args function."""

    def test_apply_static_args_top_level_simple_fields(self):
        """Test applying static args to top level simple fields."""
        static_args = {"field1": "value1", "field2": 42, "field3": True}
        kwargs = {"existing_field": "existing"}

        result = apply_static_args(static_args, kwargs)

        expected = {
            "existing_field": "existing",
            "field1": "value1",
            "field2": 42,
            "field3": True,
        }
        assert result == expected

    def test_apply_static_args_top_level_objects_replace_whole(self):
        """Test applying static args to top level objects - should replace whole object."""
        static_args = {"config": {"new_setting": "new_value", "enabled": True}}
        kwargs = {"config": {"old_setting": "old_value"}}

        result = apply_static_args(static_args, kwargs)

        expected = {"config": {"new_setting": "new_value", "enabled": True}}
        assert result == expected

    def test_apply_static_args_top_level_arrays_replace_entire(self):
        """Test applying static args to top level arrays - should replace entire array."""
        static_args = {"items": ["new_item1", "new_item2"]}
        kwargs = {"items": ["old_item1", "old_item2", "old_item3"]}

        result = apply_static_args(static_args, kwargs)

        expected = {"items": ["new_item1", "new_item2"]}
        assert result == expected

    def test_apply_static_args_nested_property_in_object_two_levels(self):
        """Test applying static args to nested property in object (2 levels deep) - should replace only property."""
        static_args = {"config.database.host": "new_host"}
        kwargs = {
            "config": {
                "database": {"host": "old_host", "port": 5432},
                "cache": {"enabled": True},
            }
        }

        result = apply_static_args(static_args, kwargs)

        expected = {
            "config": {
                "database": {"host": "new_host", "port": 5432},
                "cache": {"enabled": True},
            }
        }
        assert result == expected

    def test_apply_static_args_array_element_replace_every_element(self):
        """Test applying static args to array elements - should replace every element."""
        static_args = {"users[*]": {"status": "active"}}
        kwargs = {
            "users": [
                {"id": 1, "name": "John", "status": "inactive"},
                {"id": 2, "name": "Jane", "status": "pending"},
            ]
        }

        result = apply_static_args(static_args, kwargs)

        expected = {"users": [{"status": "active"}, {"status": "active"}]}
        assert result == expected

    def test_apply_static_args_to_empty_array_replaces_with_static_value(self):
        """Test applying static args to empty array - should replace with single static value."""
        static_args = {"$['files'][*]": {"id": "uuid-123"}}
        kwargs: dict[str, Any] = {
            "files": [],
        }

        result = apply_static_args(static_args, kwargs)
        assert result == {"files": [{"id": "uuid-123"}]}

    def test_apply_static_args_nested_property_in_array_element(self):
        """Test applying static args to nested property in array element - should replace property on every object."""
        static_args = {"users[*].profile.verified": True}
        kwargs = {
            "users": [
                {
                    "id": 1,
                    "profile": {"verified": False, "email": "john@example.com"},
                },
                {
                    "id": 2,
                    "profile": {"verified": False, "email": "jane@example.com"},
                },
            ]
        }

        result = apply_static_args(static_args, kwargs)

        expected = {
            "users": [
                {"id": 1, "profile": {"verified": True, "email": "john@example.com"}},
                {"id": 2, "profile": {"verified": True, "email": "jane@example.com"}},
            ]
        }
        assert result == expected

    def test_apply_static_args_with_pydantic_models(self):
        """Test applying static args with Pydantic models in arguments."""
        from pydantic import BaseModel

        class TestModel(BaseModel):
            class InnerModel(BaseModel):
                detail: str
                count: int

            name: str
            value: InnerModel

        static_args = {"model_arg.value.detail": "static_value"}

        model_instance = TestModel(
            name="test", value=TestModel.InnerModel(detail="detail", count=123)
        )
        kwargs = {"model_arg": model_instance}

        result = apply_static_args(static_args, kwargs)

        expected = {
            "model_arg": {
                "name": "test",
                "value": {"detail": "static_value", "count": 123},
            },
        }
        assert result == expected

    def test_apply_static_args_with_list_of_pydantic_models(self):
        """Test applying static args with list of Pydantic models."""
        from pydantic import BaseModel

        class TestModel(BaseModel):
            name: str
            value: int

        static_args = {"models[*].processed": True}

        models = [TestModel(name="test1", value=1), TestModel(name="test2", value=2)]
        kwargs = {"models": models}

        result = apply_static_args(static_args, kwargs)

        expected = {
            "models": [
                {"name": "test1", "value": 1, "processed": True},
                {"name": "test2", "value": 2, "processed": True},
            ]
        }
        assert result == expected

    def test_apply_static_args_creates_missing_nested_structure(self):
        """Test that apply_static_args creates missing nested structure."""
        static_args = {"config.new_section.setting": "value"}

        result = apply_static_args(static_args, {})

        expected = {"config": {"new_section": {"setting": "value"}}}
        assert result == expected

    def test_apply_static_args_replace_entire_array(self):
        """Test applying static args to nested array - should replace entire array."""
        static_args = {"$['config']['allowed_ips']": ["192.168.1.1", "10.0.0.1"]}
        kwargs = {
            "config": {
                "allowed_ips": ["172.16.0.1", "172.16.0.2", "172.16.0.3"],
                "timeout": 30,
            },
            "enabled": True,
        }

        result = apply_static_args(static_args, kwargs)

        expected = {
            "config": {
                "allowed_ips": ["192.168.1.1", "10.0.0.1"],
                "timeout": 30,
            },
            "enabled": True,
        }
        assert result == expected

    def test_apply_static_args_decodes_json_encoded_object_parent(self):
        """A parent object the model sent as a JSON string is decoded, then patched."""
        static_args = {"$['message']['from']": "agent@example.com"}
        kwargs = {
            "message": '{"subject": "Hi", "from": "someone@example.com"}',
            "saveToSentItems": True,
        }

        result = apply_static_args(static_args, kwargs)

        assert result == {
            "message": {"subject": "Hi", "from": "agent@example.com"},
            "saveToSentItems": True,
        }

    def test_apply_static_args_decodes_nested_json_encoded_parents(self):
        """JSON strings at several levels of the path are all decoded."""
        static_args = {"$['message']['body']['contentType']": "html"}
        kwargs = {"message": '{"body": "{\\"content\\": \\"Hello\\"}"}'}

        result = apply_static_args(static_args, kwargs)

        assert result == {
            "message": {"body": {"content": "Hello", "contentType": "html"}}
        }

    def test_apply_static_args_decodes_json_encoded_array_parent(self):
        """An array the model sent as a JSON string is decoded before [*] paths."""
        static_args = {"users[*].profile.verified": True}
        kwargs = {"users": '[{"id": 1, "profile": {"verified": false}}]'}

        result = apply_static_args(static_args, kwargs)

        assert result == {"users": [{"id": 1, "profile": {"verified": True}}]}

    def test_apply_static_args_leaves_json_string_leaf_unchanged(self):
        """Only ancestors of a static path are decoded, never other arguments."""
        static_args = {"$['config']['mode']": "fast"}
        kwargs = {"config": {"mode": "slow"}, "payload": '{"a": 1}'}

        result = apply_static_args(static_args, kwargs)

        assert result == {"config": {"mode": "fast"}, "payload": '{"a": 1}'}

    @pytest.mark.parametrize(
        ("message", "type_name"),
        [
            ("Hello, please send this", "str"),
            ('"a JSON string, not an object"', "str"),
            (42, "int"),
        ],
    )
    def test_apply_static_args_non_object_parent_raises_typed_error(
        self, message: Any, type_name: str
    ):
        """A parent that is not an object raises INVALID_INPUT_ARGUMENT, not TypeError."""
        static_args = {"$['message']['from']": "agent@example.com"}

        with pytest.raises(AgentRuntimeError) as exc_info:
            apply_static_args(static_args, {"message": message}, tool_name="Send_Email")

        error = exc_info.value.error_info
        assert error.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.INVALID_INPUT_ARGUMENT
        )
        assert error.category == UiPathErrorCategory.USER
        assert "Send_Email" in error.title
        assert "$['message']['from']" in error.detail
        assert f"'message' as {type_name}" in error.detail
        assert isinstance(exc_info.value.__cause__, TypeError)

    def test_apply_static_args_array_parent_of_field_raises_typed_error(self):
        """A field path into an array raises INVALID_INPUT_ARGUMENT, not TypeError."""
        static_args = {"$['message']['from']": "agent@example.com"}

        with pytest.raises(AgentRuntimeError) as exc_info:
            apply_static_args(static_args, {"message": '["a", "b"]'})

        error = exc_info.value.error_info
        assert error.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.INVALID_INPUT_ARGUMENT
        )
        assert error.category == UiPathErrorCategory.USER

    def test_apply_static_args_to_missing_array_sets_static_value(self):
        """A [*] path whose array the model left out gets a single static value."""
        static_args = {"$['files'][*]": {"id": "uuid-123"}}

        result = apply_static_args(static_args, {"name": "report"})

        assert result == {"name": "report", "files": [{"id": "uuid-123"}]}

    def test_apply_static_args_to_null_array_sets_static_value(self):
        """A [*] path whose array the model sent as null gets a single static value."""
        static_args = {"$['files'][*]": {"id": "uuid-123"}}

        result = apply_static_args(static_args, {"files": None})

        assert result == {"files": [{"id": "uuid-123"}]}

    def test_apply_static_args_to_json_encoded_array_replaces_elements(self):
        """A [*] path whose array the model sent as a JSON string is decoded first."""
        static_args = {"$['files'][*]": {"id": "uuid-123"}}

        result = apply_static_args(static_args, {"files": '[{"id": "a"}]'})

        assert result == {"files": [{"id": "uuid-123"}]}

    def test_apply_static_args_to_text_array_raises_typed_error(self):
        """A [*] path whose array the model sent as plain text raises a typed error."""
        static_args = {"$['files'][*]": {"id": "uuid-123"}}

        with pytest.raises(AgentRuntimeError) as exc_info:
            apply_static_args(static_args, {"files": "report.pdf"})

        assert exc_info.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.INVALID_INPUT_ARGUMENT
        )


class SendEmailMessage(BaseModel):
    subject: str
    sender: str = Field(alias="from")


class SendEmailInput(BaseModel):
    message: SendEmailMessage


class TestStaticArgsInStringToolArguments:
    """A model's tool call that sends an object argument as a string (PC-5455)."""

    def _resolution(self) -> tuple[StaticArgsResolution, Any]:
        tool = _create_tool(
            "Send_Email",
            {
                "$['message']['from']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="agent@example.com"
                ),
            },
            args_schema=SendEmailInput,
        )
        resolution = StaticArgsResolution({})
        resolution.pin([tool])
        return resolution, tool

    def test_apply_to_response_decodes_json_encoded_object(self):
        resolution, _ = self._resolution()
        call = _make_tool_call(
            "Send_Email", {"message": '{"subject": "Hi", "from": "x@example.com"}'}
        )

        resolution.apply_to_response([call])

        assert call["args"] == {
            "message": {"subject": "Hi", "from": "agent@example.com"}
        }

    def test_apply_to_response_plain_text_raises_typed_error_naming_tool(self):
        resolution, _ = self._resolution()
        call = _make_tool_call("Send_Email", {"message": "Hi there"})

        with pytest.raises(AgentRuntimeError) as exc_info:
            resolution.apply_to_response([call])

        error = exc_info.value.error_info
        assert error.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.INVALID_INPUT_ARGUMENT
        )
        assert error.category == UiPathErrorCategory.USER
        assert error.title == "Invalid input for tool 'Send_Email'"

    async def test_bound_tool_runs_with_decoded_object(self):
        resolution, tool = self._resolution()
        [bound] = resolution.bind([tool])

        result = await bound.arun({"message": '{"subject": "Hi", "from": "x"}'})

        assert result == "ok"


class TestResolveStaticArgs:
    """Test cases for resolve_static_args function."""

    def test_resolve_static_args_with_argument_properties(self):
        """Test resolve_static_args with an object that has argument_properties."""

        class ResourceWithProps(ArgumentPropertiesMixin):
            argument_properties = {
                "$['host']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="api.example.com"
                ),
            }

        result = resolve_static_args(ResourceWithProps(), {"unused": "input"})

        assert result == {"$['host']": "api.example.com"}

    def test_resolve_static_args_with_static_values_of_different_types(self):
        """Test resolve_static_args resolves string, integer, and object static values."""

        class ResourceWithProps(ArgumentPropertiesMixin):
            argument_properties = {
                "$['connection_id']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="12345"
                ),
                "$['timeout']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value=30
                ),
                "$['config']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value={"enabled": True, "retries": 3}
                ),
            }

        result = resolve_static_args(ResourceWithProps(), {"unused": "input"})

        assert result == {
            "$['connection_id']": "12345",
            "$['timeout']": 30,
            "$['config']": {"enabled": True, "retries": 3},
        }

    def test_resolve_static_args_with_argument_properties_extracts_from_agent_input(
        self,
    ):
        """Test resolve_static_args resolves AgentToolArgumentArgumentProperties from agent_input."""

        class ResourceWithProps(ArgumentPropertiesMixin):
            argument_properties = {
                "$['user_id']": AgentToolArgumentArgumentProperties(
                    is_sensitive=False, argument_path="userId"
                ),
                "$['query']": AgentToolArgumentArgumentProperties(
                    is_sensitive=False, argument_path="searchQuery"
                ),
            }

        agent_input = {
            "userId": "user123",
            "searchQuery": "test search",
            "unused_arg": "not_used",
        }

        result = resolve_static_args(ResourceWithProps(), agent_input)

        assert result == {
            "$['user_id']": "user123",
            "$['query']": "test search",
        }

    def test_resolve_static_args_with_mixed_static_and_argument_properties(self):
        """Test resolve_static_args with both static and argument properties."""

        class ResourceWithProps(ArgumentPropertiesMixin):
            argument_properties = {
                "$['api_key']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="secret_key"
                ),
                "$['user_id']": AgentToolArgumentArgumentProperties(
                    is_sensitive=False, argument_path="userId"
                ),
                "$['version']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="v1"
                ),
            }

        agent_input = {"userId": "user456"}

        result = resolve_static_args(ResourceWithProps(), agent_input)

        assert result == {
            "$['api_key']": "secret_key",
            "$['user_id']": "user456",
            "$['version']": "v1",
        }

    def test_resolve_static_args_skips_missing_argument_values(self):
        """Test that argument properties referencing missing agent_input keys are skipped."""

        class ResourceWithProps(ArgumentPropertiesMixin):
            argument_properties = {
                "$['existing_param']": AgentToolArgumentArgumentProperties(
                    is_sensitive=False, argument_path="existingArg"
                ),
                "$['missing_param']": AgentToolArgumentArgumentProperties(
                    is_sensitive=False, argument_path="missingArg"
                ),
            }

        agent_input = {"existingArg": "exists"}

        result = resolve_static_args(ResourceWithProps(), agent_input)

        assert result == {"$['existing_param']": "exists"}
        assert "$['missing_param']" not in result


class ListInput(BaseModel):
    """Input model with an array field for arrayBuilder tests."""

    items: list[str]
    api_key: str = ""


class TestArrayBuilder:
    """Tests for AgentToolArrayBuilderArgumentProperties resolution."""

    def test_array_builder_resolves_indexed_static_children_to_list(self):
        """ArrayBuilder with indexed static children produces an ordered list."""

        class ResourceWithProps(ArgumentPropertiesMixin):
            argument_properties = {
                "$['items']": AgentToolArrayBuilderArgumentProperties(),
                "$['items'][0]": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="alpha"
                ),
                "$['items'][1]": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="beta"
                ),
            }

        result = resolve_static_args(ResourceWithProps(), {})

        assert result == {"$['items']": ["alpha", "beta"]}

    def test_array_builder_with_sparse_indices_fills_missing_with_none(self):
        """ArrayBuilder leaves gaps as None for indices without props."""

        class ResourceWithProps(ArgumentPropertiesMixin):
            argument_properties = {
                "$['items']": AgentToolArrayBuilderArgumentProperties(),
                "$['items'][0]": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="first"
                ),
                "$['items'][2]": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="third"
                ),
            }

        result = resolve_static_args(ResourceWithProps(), {})

        assert result == {"$['items']": ["first", None, "third"]}

    def test_array_builder_with_no_indexed_children_produces_empty_list(self):
        """ArrayBuilder with no children produces an empty list."""

        class ResourceWithProps(ArgumentPropertiesMixin):
            argument_properties = {
                "$['items']": AgentToolArrayBuilderArgumentProperties(),
            }

        result = resolve_static_args(ResourceWithProps(), {})

        assert result == {"$['items']": []}

    def test_array_builder_ignores_nested_property_children(self):
        """Children with nested paths like [0]['name'] are out of scope and skipped."""

        class ResourceWithProps(ArgumentPropertiesMixin):
            argument_properties = {
                "$['items']": AgentToolArrayBuilderArgumentProperties(),
                "$['items'][0]['name']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="ignored"
                ),
                "$['items'][1]": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="kept"
                ),
            }

        result = resolve_static_args(ResourceWithProps(), {})

        # Only index 1 is recognized as a direct child; index 0 is skipped.
        assert result == {"$['items']": [None, "kept"]}

    def test_array_builder_resolves_argument_variant_child_from_input(self):
        """ArrayBuilder children of variant 'argument' resolve from agent input."""

        class ResourceWithProps(ArgumentPropertiesMixin):
            argument_properties = {
                "$['items']": AgentToolArrayBuilderArgumentProperties(),
                "$['items'][0]": AgentToolArgumentArgumentProperties(
                    is_sensitive=False, argument_path="userId"
                ),
                "$['items'][1]": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="literal"
                ),
            }

        result = resolve_static_args(ResourceWithProps(), {"userId": "u-42"})

        assert result == {"$['items']": ["u-42", "literal"]}

    def test_array_builder_resolves_text_builder_child_from_tokens(self):
        """ArrayBuilder children of variant 'textBuilder' resolve via tokens."""
        tokens = [
            TextToken(type=TextTokenType.SIMPLE_TEXT, raw_string="Hello, "),
            TextToken(type=TextTokenType.VARIABLE, raw_string="input.name"),
        ]

        class ResourceWithProps(ArgumentPropertiesMixin):
            argument_properties = {
                "$['items']": AgentToolArrayBuilderArgumentProperties(),
                "$['items'][0]": AgentToolTextBuilderArgumentProperties(
                    is_sensitive=False, tokens=tokens
                ),
            }

        result = resolve_static_args(ResourceWithProps(), {"name": "world"})

        assert result == {"$['items']": ["Hello, world"]}

    def test_array_builder_argument_child_resolving_to_missing_becomes_none(self):
        """A child argument that doesn't resolve in agent input becomes None in the list."""

        class ResourceWithProps(ArgumentPropertiesMixin):
            argument_properties = {
                "$['items']": AgentToolArrayBuilderArgumentProperties(),
                "$['items'][0]": AgentToolArgumentArgumentProperties(
                    is_sensitive=False, argument_path="present"
                ),
                "$['items'][1]": AgentToolArgumentArgumentProperties(
                    is_sensitive=False, argument_path="missing"
                ),
            }

        result = resolve_static_args(ResourceWithProps(), {"present": "yes"})

        assert result == {"$['items']": ["yes", None]}

    def test_array_builder_sensitive_child_runtime_value_preserved(self):
        """Runtime value for the arrayBuilder keeps real values even when child is sensitive."""
        tool = _create_tool(
            "test_tool",
            {
                "$['items']": AgentToolArrayBuilderArgumentProperties(),
                "$['items'][0]": AgentToolStaticArgumentProperties(
                    is_sensitive=True, value="super-secret"
                ),
                "$['items'][1]": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="public"
                ),
            },
            args_schema=ListInput,
        )
        handler = StaticArgsHandler()
        handler.initialize([tool], EmptyInput(), EmptyInput)

        call = _make_tool_call("test_tool")
        handler.apply_to_response([call])

        assert call["args"]["items"] == ["super-secret", "public"]

    def test_array_builder_sensitive_child_schema_uses_hidden_placeholder(self):
        """Schema modification uses display_value, so sensitive items appear as '<hidden>'."""
        tool = _create_tool(
            "test_tool",
            {
                "$['items']": AgentToolArrayBuilderArgumentProperties(),
                "$['items'][0]": AgentToolStaticArgumentProperties(
                    is_sensitive=True, value="super-secret"
                ),
                "$['items'][1]": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="public"
                ),
            },
            args_schema=ListInput,
        )
        handler = StaticArgsHandler()
        processed_tools = handler.initialize([tool], EmptyInput(), EmptyInput)

        modified_tool = processed_tools[0]
        assert isinstance(modified_tool.args_schema, type) and issubclass(
            modified_tool.args_schema, BaseModel
        )
        schema = modified_tool.args_schema.model_json_schema()

        ref = schema["properties"]["items"]["$ref"]
        def_name = ref.rsplit("/", 1)[-1]
        items_def = schema["$defs"][def_name]
        assert items_def["type"] == "string"

        assert items_def["enum"] == ['["<hidden>", "public"]']
        assert "super-secret" not in items_def["enum"][0]


class TestDeduplicationOfArgumentProperties:
    """Tests for transitive parent tracking in deduplication."""

    def test_dedup_skips_all_descendants_of_yielded_parent(self):
        """All paths under a previously yielded parent are skipped, even across
        non-contiguous siblings — i.e. last_yielded tracks the parent, not just
        the immediately previous sorted path."""

        class ResourceWithProps(ArgumentPropertiesMixin):
            argument_properties = {
                "$['users']": AgentToolStaticArgumentProperties(
                    is_sensitive=False,
                    value={"age": 30, "name": "alice"},
                ),
                "$['users']['age']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value=99
                ),
                "$['users']['name']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="overwritten"
                ),
                "$['v']": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="1.0"
                ),
            }

        result = resolve_static_args(ResourceWithProps(), {})

        assert result == {
            "$['users']": {"age": 30, "name": "alice"},
            "$['v']": "1.0",
        }

    def test_dedup_array_builder_swallows_indexed_children_paths(self):
        """Only the arrayBuilder variant is kept, with the built list."""

        class ResourceWithProps(ArgumentPropertiesMixin):
            argument_properties = {
                "$['items']": AgentToolArrayBuilderArgumentProperties(),
                "$['items'][0]": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="a"
                ),
                "$['items'][1]": AgentToolStaticArgumentProperties(
                    is_sensitive=False, value="b"
                ),
            }

        result = resolve_static_args(ResourceWithProps(), {})

        assert result == {"$['items']": ["a", "b"]}
        assert "$['items'][0]" not in result
        assert "$['items'][1]" not in result


class TicketState(BaseModel):
    """Object argument built property by property in objectBuilder tests."""

    message: str
    customer: str
    greeting: str
    tags: list[str]
    note: str


class ObjectInput(BaseModel):
    """Input model with an object field for objectBuilder tests."""

    state: TicketState


def _object_builder_properties() -> dict[str, AgentToolArgumentProperties]:
    return {
        "$['state']": AgentToolObjectBuilderArgumentProperties(),
        "$['state']['message']": AgentToolStaticArgumentProperties(
            is_sensitive=False, value="Refund please"
        ),
        "$['state']['customer']": AgentToolArgumentArgumentProperties(
            is_sensitive=False, argument_path="customerName"
        ),
        "$['state']['greeting']": AgentToolTextBuilderArgumentProperties(
            is_sensitive=False,
            tokens=[
                TextToken(type=TextTokenType.SIMPLE_TEXT, raw_string="Hi "),
                TextToken(type=TextTokenType.VARIABLE, raw_string="input.customerName"),
            ],
        ),
        "$['state']['tags']": AgentToolArrayBuilderArgumentProperties(),
        "$['state']['tags'][0]": AgentToolStaticArgumentProperties(
            is_sensitive=False, value="billing"
        ),
        "$['state']['tags'][1]": AgentToolArgumentArgumentProperties(
            is_sensitive=False, argument_path="tier"
        ),
        # "$['state']['note']" is left dynamic: the LLM fills it.
    }


class TestObjectBuilder:
    """Tests for AgentToolObjectBuilderArgumentProperties resolution."""

    def test_object_builder_resolves_configured_children_individually(self):
        """The objectBuilder marker yields nothing; its children resolve on their own."""

        class ResourceWithProps(ArgumentPropertiesMixin):
            argument_properties = _object_builder_properties()

        result = resolve_static_args(
            ResourceWithProps(), {"customerName": "Ana", "tier": "gold"}
        )

        assert result == {
            "$['state']['message']": "Refund please",
            "$['state']['customer']": "Ana",
            "$['state']['greeting']": "Hi Ana",
            "$['state']['tags']": ["billing", "gold"],
        }

    def test_object_builder_without_children_resolves_nothing(self):
        class ResourceWithProps(ArgumentPropertiesMixin):
            argument_properties = {
                "$['state']": AgentToolObjectBuilderArgumentProperties(),
            }

        assert resolve_static_args(ResourceWithProps(), {}) == {}

    def test_object_builder_keeps_dynamic_child_in_schema_and_merges_llm_args(
        self,
    ):
        """Static children are pinned in the schema and merged into the LLM call,
        while the dynamic child stays for the LLM to fill."""

        class InputSchema(BaseModel):
            customerName: str
            tier: str

        tool = _create_tool(
            "test_tool", _object_builder_properties(), args_schema=ObjectInput
        )
        handler = StaticArgsHandler()
        processed_tools = handler.initialize(
            [tool], InputSchema(customerName="Ana", tier="gold"), InputSchema
        )

        modified_tool = processed_tools[0]
        assert isinstance(modified_tool.args_schema, type) and issubclass(
            modified_tool.args_schema, BaseModel
        )
        schema = modified_tool.args_schema.model_json_schema()
        state_ref = schema["properties"]["state"]["$ref"]
        state_def = schema["$defs"][state_ref.rsplit("/", 1)[-1]]
        assert "note" in state_def["properties"]
        assert "enum" not in str(state_def["properties"]["note"])

        call = _make_tool_call("test_tool", {"state": {"note": "from the LLM"}})
        handler.apply_to_response([call])

        assert call["args"] == {
            "state": {
                "note": "from the LLM",
                "message": "Refund please",
                "customer": "Ana",
                "greeting": "Hi Ana",
                "tags": ["billing", "gold"],
            }
        }


class TestStaticArgsHandlerFollowsTheInput:
    """The resolution tracks the agent input instead of freezing on the first one."""

    class InputSchema(BaseModel):
        hostName: str

    def _tool(self) -> StructuredToolWithArgumentProperties:
        return _create_tool(
            "t",
            {
                "$['host']": AgentToolArgumentArgumentProperties(
                    is_sensitive=False, argument_path="hostName"
                )
            },
        )

    def _applied_host(self, handler: StaticArgsHandler) -> Any:
        call = _make_tool_call("t", {"host": "from-model", "api_key": "k"})
        handler.apply_to_response([call])
        return call["args"]["host"]

    def test_re_resolves_when_the_input_changes(self) -> None:
        tool = self._tool()
        handler = StaticArgsHandler()

        handler.initialize(
            [tool], self.InputSchema(hostName="a.example.com"), self.InputSchema
        )
        assert self._applied_host(handler) == "a.example.com"

        handler.initialize(
            [tool], self.InputSchema(hostName="b.example.com"), self.InputSchema
        )
        assert self._applied_host(handler) == "b.example.com"

    def test_a_held_resolution_keeps_its_values(self) -> None:
        """Another input resolving in the meantime does not change a held resolution."""
        tool = self._tool()
        handler = StaticArgsHandler()
        first = handler.resolution_from_state(
            self.InputSchema(hostName="a.example.com"), self.InputSchema
        )
        first.pin([tool])
        handler.resolution_from_state(
            self.InputSchema(hostName="b.example.com"), self.InputSchema
        ).pin([tool])

        call = _make_tool_call("t", {"host": "from-model", "api_key": "k"})
        first.apply_to_response([call])

        assert call["args"]["host"] == "a.example.com"

    def test_keeps_the_resolution_while_the_input_is_unchanged(self) -> None:
        tool = self._tool()
        handler = StaticArgsHandler()
        state = self.InputSchema(hostName="a.example.com")

        [first] = handler.initialize([tool], state, self.InputSchema)
        [again] = handler.initialize([tool], state, self.InputSchema)

        assert again is first

    def test_input_schema_may_declare_graph_channels(self) -> None:
        """A conversational schema lists ``messages``; that is the graph's channel, not input."""

        class ChatInput(BaseModel):
            messages: list[Any]
            hostName: str

        class State(BaseModel):
            messages: list[Any] = Field(default_factory=list)
            hostName: str = "a.example.com"

        handler = StaticArgsHandler()

        handler.initialize([self._tool()], State(), ChatInput)

        assert self._applied_host(handler) == "a.example.com"

    @pytest.mark.parametrize(
        "datamodel_code_generator", [False, True], ids=["legacy", "codegen"]
    )
    @pytest.mark.parametrize("input_name", ["customer-id", "schema", "First Name"])
    def test_binds_input_names_that_are_not_python_names(
        self, datamodel_code_generator: bool, input_name: str
    ) -> None:
        """A binding names the schema property, not the field the converter renames it to."""
        FeatureFlags.reset_flags()
        FeatureFlags.configure_flags(
            {DATAMODEL_CODE_GENERATOR_CONVERTER_FF: datamodel_code_generator}
        )
        try:
            input_schema = create_model(
                {
                    "type": "object",
                    "properties": {input_name: {"type": "string"}},
                    "required": [input_name],
                }
            )
            state = input_schema.model_validate({input_name: "tenant.example.com"})
        finally:
            FeatureFlags.reset_flags()
        tool = _create_tool(
            "t",
            {
                "$['host']": AgentToolArgumentArgumentProperties(
                    is_sensitive=False, argument_path=f"$['{input_name}']"
                )
            },
        )
        handler = StaticArgsHandler()

        handler.initialize([tool], state, input_schema)

        assert self._applied_host(handler) == "tenant.example.com"

    def test_binds_a_nested_default_the_caller_left_out(self) -> None:
        class Server(BaseModel):
            name: str
            host: str = "default.example.com"

        class ServerInput(BaseModel):
            server: Server

        tool = _create_tool(
            "t",
            {
                "$['host']": AgentToolArgumentArgumentProperties(
                    is_sensitive=False, argument_path="$['server']['host']"
                )
            },
        )
        handler = StaticArgsHandler()

        handler.initialize(
            [tool], ServerInput.model_validate({"server": {"name": "a"}}), ServerInput
        )

        assert self._applied_host(handler) == "default.example.com"

    def test_inputs_that_only_look_alike_are_told_apart(self) -> None:
        handler = StaticArgsHandler()

        as_datetime = handler.resolution_for({"when": datetime(2024, 1, 1)})
        as_text = handler.resolution_for({"when": "2024-01-01 00:00:00"})

        assert as_text is not as_datetime

    def test_an_input_with_non_string_keys_resolves(self) -> None:
        handler = StaticArgsHandler()

        first = handler.resolution_for({"by_id": {1: "a", "2": "b"}})

        assert handler.resolution_for({"by_id": {1: "a", "2": "b"}}) is first

    def test_a_mutated_input_is_resolved_again(self) -> None:
        handler = StaticArgsHandler()
        agent_input: dict[str, Any] = {"hostName": "a.example.com"}
        first = handler.resolution_for(agent_input)

        agent_input["hostName"] = "b.example.com"

        assert handler.resolution_for(agent_input) is not first

    def test_nested_input_models_are_walked_as_data(self) -> None:
        class Server(BaseModel):
            name: str

        class NestedInput(BaseModel):
            server: Server

        tool = _create_tool(
            "t",
            {
                "$['host']": AgentToolArgumentArgumentProperties(
                    is_sensitive=False, argument_path="server.name"
                )
            },
        )
        handler = StaticArgsHandler()

        handler.initialize(
            [tool], NestedInput(server=Server(name="n.example.com")), NestedInput
        )

        assert self._applied_host(handler) == "n.example.com"
