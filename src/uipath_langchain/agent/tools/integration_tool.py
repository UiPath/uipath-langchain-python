"""Process tool creation for UiPath process execution."""

import copy
import re
from decimal import Decimal, InvalidOperation
from math import isfinite
from typing import Any
from urllib.parse import urlsplit

import httpx
from langchain_core.tools import StructuredTool, ToolException
from pydantic import TypeAdapter, ValidationError
from uipath.agent.models.agent import (
    AgentIntegrationToolParameter,
    AgentIntegrationToolResourceConfig,
    AgentToolArgumentArgumentProperties,
    AgentToolArgumentProperties,
    AgentToolStaticArgumentProperties,
)
from uipath.core.tracing.span_utils import UiPathSpanUtils
from uipath.eval.mocks import mockable
from uipath.platform import UiPath
from uipath.platform.connections import ActivityMetadata, ActivityParameterLocationInfo
from uipath.platform.errors import EnrichedException
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    AgentStartupError,
    AgentStartupErrorCode,
    raise_for_enriched,
)
from uipath_langchain.agent.react.jsonschema_pydantic_converter import (
    create_model,
    create_output_model,
)

from .schema_editing import (
    SchemaNavigationError,
    _navigate_schema_inlining_refs,
    _resolve_definition,
    handle_enum,
)
from .structured_tool_with_argument_properties import (
    StructuredToolWithArgumentProperties,
)
from .utils import (
    ANY_OUTPUT_SCHEMA,
    sanitize_dict_for_serialization,
    sanitize_tool_name,
)

_ACTIVITY_PATH = re.compile(r"/elements_/v3/element/instances/[^/]+(?:/|$)")
_DECIMAL_TEXT = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)
_MAX_SAFE_INTEGER = 2**53 - 1
_STRING_MATRIX = TypeAdapter(list[list[str]])

_INTEGRATION_ERRORS: dict[tuple[int, str | None], tuple[str, UiPathErrorCategory]] = {
    (400, None): (
        "Integration service returned an error for tool '{tool}': {message}",
        UiPathErrorCategory.USER,
    ),
    (422, "INVALID_DATA"): (
        "Integration service returned an error for tool '{tool}': {message}",
        UiPathErrorCategory.USER,
    ),
}


def _field_declares_type(schema: dict[str, Any], name: str, expected: str) -> bool:
    """Check the input field before trusting the connector's parameter type."""
    try:
        field = _navigate_schema_inlining_refs(
            schema, _param_name_to_segments(name), preserve_ref_description=True
        )
    except SchemaNavigationError:
        return False

    def matches(node: dict[str, Any], seen: frozenset[str] = frozenset()) -> bool:
        declared = node.get("type")
        if isinstance(declared, list):
            return expected in declared
        if declared is not None:
            return declared == expected
        ref = node.get("$ref")
        if isinstance(ref, str):
            # Union branches may point at a definition; follow it once.
            if ref in seen:
                return False
            try:
                target = _resolve_definition(schema, ref)
            except ValueError:
                return False
            return matches(target, seen | {ref})
        return any(
            matches(branch, seen)
            for keyword in ("anyOf", "oneOf")
            for branch in node.get(keyword, [])
            if isinstance(branch, dict)
        )

    return matches(field)


def _coerce_static_matrix(
    parameter: AgentIntegrationToolParameter, text: str
) -> AgentIntegrationToolParameter:
    # Flow stores the entire matrix as JSON text under the string cell's name.
    if not parameter.name.endswith("[*][*]") or "[*][*][*]" in parameter.name:
        return parameter
    try:
        rows = _STRING_MATRIX.validate_json(text, strict=True)
    except ValidationError:
        return parameter
    return parameter.model_copy(update={"value": rows})


def _coerce_static_parameter(
    parameter: AgentIntegrationToolParameter, schema: dict[str, Any]
) -> AgentIntegrationToolParameter:
    """Restore fixed scalar and matrix values stored as text by Flow."""
    if parameter.field_variant != "static" or not isinstance(parameter.value, str):
        return parameter

    parameter_type = parameter.type.lower()
    if not _field_declares_type(schema, parameter.name, parameter_type):
        return parameter

    text = parameter.value.strip()
    if parameter_type == "string":
        return _coerce_static_matrix(parameter, text)

    if parameter_type == "boolean":
        text = text.casefold()
        if text in ("true", "false"):
            return parameter.model_copy(update={"value": text == "true"})
        return parameter

    if parameter_type not in ("integer", "number") or not _DECIMAL_TEXT.fullmatch(text):
        return parameter

    try:
        decimal = Decimal(text)
    except InvalidOperation:
        return parameter

    if (
        -_MAX_SAFE_INTEGER <= decimal <= _MAX_SAFE_INTEGER
        and decimal == decimal.to_integral_value()
    ):
        return parameter.model_copy(update={"value": int(decimal)})

    if parameter_type != "number":
        return parameter

    number = float(decimal)
    # Preserve text that would round or underflow when serialized as a number.
    if isfinite(number) and Decimal(str(number)) == decimal:
        return parameter.model_copy(update={"value": number})

    return parameter


def convert_integration_parameters_to_argument_properties(
    parameters: list[AgentIntegrationToolParameter],
) -> dict[str, AgentToolArgumentProperties]:
    """Convert integration tool parameters to argument_properties format.

    Converts parameters with fieldVariant 'static' or 'argument' to the
    corresponding AgentToolArgumentProperties type. Parameters without
    a recognized fieldVariant are skipped.

    Args:
        parameters: List of integration tool parameters to convert.

    Returns:
        Dictionary mapping JSONPath keys to argument properties.

    Raises:
        AgentStartupError: If an argument variant parameter has a malformed template.
    """
    result: dict[str, AgentToolArgumentProperties] = {}

    for param in parameters:
        if param.field_variant == "static":
            key = _is_param_name_to_jsonpath(param.name)
            result[key] = AgentToolStaticArgumentProperties(
                is_sensitive=False,
                value=param.value,
            )
        elif param.field_variant == "argument":
            value_str = str(param.value) if param.value is not None else ""
            match = _TEMPLATE_PATTERN.match(value_str)
            if not match:
                raise AgentStartupError(
                    code=AgentStartupErrorCode.INVALID_TOOL_CONFIG,
                    title="Malformed integration tool argument",
                    detail=f"Argument parameter '{param.name}' has malformed template: "
                    f"'{param.value}'. Expected format: '{{{{argName}}}}'",
                    category=UiPathErrorCategory.USER,
                )
            arg_name = match.group(1)
            key = _is_param_name_to_jsonpath(param.name)
            result[key] = AgentToolArgumentArgumentProperties(
                is_sensitive=False,
                argument_path=arg_name,
            )

    return result


_TEMPLATE_PATTERN = re.compile(r"^\{\{(.+?)\}\}$")


def _param_name_to_segments(param_name: str) -> list[str]:
    """Parse an Integration Service dot-notation parameter name into path segments.

    Splits by '.' and expands each '[*]' suffix into a separate '*' segment.

    Examples:
        "channel"                             -> ["channel"]
        "attachment.title"                    -> ["attachment", "title"]
        "values[*][*]"                        -> ["values", "*", "*"]
        "attachments[*].actions[*].confirm.text"
            -> ["attachments", "*", "actions", "*", "confirm", "text"]
    """
    segments: list[str] = []
    for part in param_name.split("."):
        dimensions = 0
        while part.endswith("[*]"):
            part = part[:-3]
            dimensions += 1
        segments.append(part)
        segments.extend(["*"] * dimensions)
    return segments


def _escape_jsonpath_property(name: str) -> str:
    """Escape a property name for bracket-notation JSONPath.

    Per the JSONPath bracket-notation spec, escapes are applied in order:
    1. Backslashes first: \\\\ -> \\\\\\\\
    2. Single quotes second: ' -> \\\\'
    """
    return name.replace("\\", "\\\\").replace("'", "\\'")


def _is_param_name_to_jsonpath(param_name: str) -> str:
    """Convert an IS dot-notation parameter name to bracket-notation JSONPath.

    Examples:
        "channel"            -> "$['channel']"
        "attachment.title"   -> "$['attachment']['title']"
        "attachments[*].text" -> "$['attachments'][*]['text']"
    """
    segments = _param_name_to_segments(param_name)
    parts: list[str] = []
    for seg in segments:
        if seg == "*":
            parts.append("[*]")
        else:
            parts.append(f"['{_escape_jsonpath_property(seg)}']")
    return "$" + "".join(parts)


def strip_enums_from_schema(
    schema: dict[str, Any],
    parameters: list[AgentIntegrationToolParameter],
    *,
    in_place: bool = False,
) -> dict[str, Any]:
    """Remove enum constraints from fields in the schema that were configured with static args.

    We strip them so that the tool's args_schema does not enforce them at
    validation time; we add our own enum constraints only visible to the LLM.

    Args:
        schema: A JSON-schema-style dictionary (the tool's inputSchema).
        parameters: List of integration tool parameters from resource.properties.
        in_place: Update a private working schema instead of making another copy.

    Returns:
        The schema with enum constraints removed from configured fields.
    """
    if not in_place:
        schema = copy.deepcopy(schema)

    for param in parameters:
        segments = _param_name_to_segments(param.name)
        if param.field_variant == "static":
            handle_enum(schema, segments, fixed_value=param.value)
        else:
            handle_enum(schema, segments)

    return schema


def remove_asterisk_from_properties(fields: dict[str, Any]) -> dict[str, Any]:
    """
    Fix bug in integration service.
    """
    fields = copy.deepcopy(fields)

    def fix_types(props: dict[str, Any]) -> None:
        type_ = props.get("type", None)
        if "$ref" in props:
            props["$ref"] = props["$ref"].replace("[*]", "")
        if type_ == "object":
            properties = {}
            for k, v in props.get("properties", {}).items():
                # Remove asterisks!
                k = k.replace("[*]", "")
                properties[k] = v
                if isinstance(v, dict):
                    fix_types(v)
            if "properties" in props:
                props["properties"] = properties
        if type_ == "array":
            fix_types(props.get("items", {}))

    definitions = {}
    for k, value in fields.get("$defs", fields.get("definitions", {})).items():
        k = k.replace("[*]", "")
        definitions[k] = value
        fix_types(value)
    if "$defs" in fields:
        fields["$defs"] = definitions
    elif "definitions" in fields:
        fields["definitions"] = definitions

    fix_types(fields)
    return fields


def extract_top_level_field(param_name: str) -> str:
    """Extract the top-level field name from a jsonpath parameter name.

    Examples:
        metadata.field.test -> metadata
        attachments[*] -> attachments
        attachments[0].filename -> attachments
        simple_field -> simple_field
    """
    # Split by '.' to get the first part
    first_part = param_name.split(".")[0]

    # Remove array notation if present (e.g., "attachments[*]" -> "attachments")
    if "[" in first_part:
        first_part = first_part.split("[")[0]

    return first_part


def convert_to_activity_metadata(
    resource: AgentIntegrationToolResourceConfig,
) -> ActivityMetadata:
    """Convert AgentIntegrationToolResourceConfig to ActivityMetadata."""

    # normalize HTTP method (GETBYID -> GET)
    http_method = resource.properties.method
    if http_method == "GETBYID":
        http_method = "GET"

    # determine content type and json body section
    content_type = "application/json"
    json_body_section = None
    if resource.properties.body_structure is not None:
        shorthand_type = resource.properties.body_structure.get("contentType", "json")
        if shorthand_type == "multipart":
            content_type = "multipart/form-data"
        json_body_section = resource.properties.body_structure.get("jsonBodySection")

    param_location_info = ActivityParameterLocationInfo()
    # because of nested fields and array notation, use a set to avoid duplicates
    body_fields_set = set()

    # mapping parameter locations
    for param in resource.properties.parameters:
        param_name = param.name
        field_location = param.field_location

        # Skip the multipart envelope marker itself - not real data, and its
        # name can collide with an entity field of the same name (e.g. "body").
        if field_location in ("multipart", "file") and param_name == json_body_section:
            continue

        if field_location == "query":
            param_location_info.query_params.append(param_name)
        elif field_location == "path":
            param_location_info.path_params.append(param_name)
        elif field_location == "header":
            param_location_info.header_params.append(param_name)
        elif field_location in ("multipart", "file"):
            param_location_info.multipart_params.append(param_name)
        elif field_location == "body":
            # extract top-level field from jsonpath parameter name
            top_level_field = extract_top_level_field(param_name)
            body_fields_set.add(top_level_field)
        else:
            # default to body field - extract top-level field
            top_level_field = extract_top_level_field(param_name)
            body_fields_set.add(top_level_field)

    param_location_info.body_fields = list(body_fields_set)

    return ActivityMetadata(
        object_path=resource.properties.tool_path,
        method_name=http_method,
        content_type=content_type,
        parameter_location_info=param_location_info,
        json_body_section=json_body_section,
    )


def _raise_for_integration_error(e: EnrichedException, tool_name: str) -> None:
    info = e.error_info
    if (
        info
        and info.message
        and info.message.strip()
        and (
            e.status_code in (400, 404)
            or (e.status_code == 422 and info.error_code == "INVALID_DATA")
        )
        and _ACTIVITY_PATH.search(urlsplit(e.url).path)
    ):
        span = UiPathSpanUtils.get_external_current_span()
        if span is not None:
            span.set_attributes(
                {
                    "uipath.integration.error.tool_name": tool_name,
                    "uipath.integration.error.http_status": e.status_code,
                }
            )
        raise ToolException(
            f"Integration service returned an error for tool "
            f"'{tool_name}': {info.message}"
        ) from e

    raise_for_enriched(
        e,
        _INTEGRATION_ERRORS,
        title=f"Failed to execute tool '{tool_name}'",
        tool=tool_name,
    )


def create_integration_tool(
    resource: AgentIntegrationToolResourceConfig,
) -> StructuredTool:
    """Creates a StructuredTool for invoking an Integration Service connector activity."""
    if not resource.properties.tool_path.strip():
        raise AgentStartupError(
            code=AgentStartupErrorCode.INVALID_TOOL_CONFIG,
            title="Invalid integration tool path",
            detail=(
                f"Generated Integration tool '{resource.name}' has an empty "
                "'toolPath'. Try to remove and add the tool again. If the issue persists contact your Administrator."
            ),
            category=UiPathErrorCategory.SYSTEM,
        )

    tool_name: str = sanitize_tool_name(resource.name)
    if resource.properties.connection.id is None:
        raise AgentStartupError(
            code=AgentStartupErrorCode.INVALID_TOOL_CONFIG,
            title="Missing connection ID",
            detail="Connection ID cannot be None for integration tool.",
            category=UiPathErrorCategory.SYSTEM,
        )
    connection_id: str = resource.properties.connection.id

    activity_metadata = convert_to_activity_metadata(resource)

    # Schema navigation inlines references, so work on a copy of the resource schema.
    input_schema = copy.deepcopy(resource.input_schema)
    parameters = [
        _coerce_static_parameter(parameter, input_schema)
        for parameter in resource.properties.parameters
    ]
    strip_enums_from_schema(input_schema, parameters, in_place=True)
    input_model = create_model(input_schema)
    # note: IS tools output schemas were recently added and are most likely not present in all resources
    output_model: Any = (
        create_output_model(
            remove_asterisk_from_properties(resource.output_schema), resource.name
        )
        if resource.output_schema
        else create_model({"type": "object", "properties": {}})
    )
    output_schema = output_model.model_json_schema()
    if (
        not output_schema.get("properties")
        and output_schema.get("additionalProperties") is True
    ):
        output_schema = ANY_OUTPUT_SCHEMA

    argument_properties = convert_integration_parameters_to_argument_properties(
        parameters
    )

    sdk = UiPath()

    @mockable(
        name=resource.name,
        description=resource.description,
        input_schema=input_model.model_json_schema(),
        output_schema=output_schema,
        example_calls=resource.properties.example_calls,
    )
    async def integration_tool_fn(**kwargs: Any) -> Any:
        try:
            result = await sdk.connections.invoke_activity_async(
                activity_metadata=activity_metadata,
                connection_id=connection_id,
                activity_input=sanitize_dict_for_serialization(kwargs),
            )
        except EnrichedException as e:
            _raise_for_integration_error(e, resource.name)
            raise
        except httpx.TimeoutException as e:
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.HTTP_ERROR,
                title=f"Tool '{resource.name}' timed out",
                detail=(
                    f"The Integration Service request for tool '{resource.name}' "
                    "did not complete in time. This is usually a transient issue; "
                    "please retry the run later."
                ),
                category=UiPathErrorCategory.SYSTEM,
                should_wrap=False,
            ) from e

        return result

    tool = StructuredToolWithArgumentProperties(
        name=tool_name,
        description=resource.description,
        args_schema=input_model,
        coroutine=integration_tool_fn,
        handle_tool_error=True,
        output_type=output_model,
        metadata={
            "tool_type": "integration",
            "display_name": resource.name,
            "connector_key": resource.properties.connection.id,
            "connector_name": resource.properties.connection.name,
        },
        argument_properties=argument_properties,
    )

    return tool
