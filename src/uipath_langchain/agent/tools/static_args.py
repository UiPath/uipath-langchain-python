"""Handles static arguments for tool calls."""

import copy
import logging
import re
from typing import (
    Any,
    Iterator,
    Mapping,
    NoReturn,
    Sequence,
    TypeGuard,
)

from jsonpath_ng import parse  # type: ignore[import-untyped]
from jsonpath_ng.exceptions import JsonPathParserError  # type: ignore[import-untyped]
from jsonschema import Draft202012Validator
from langchain_core.messages import ToolCall
from langchain_core.tools import BaseTool, StructuredTool
from langchain_core.tools.base import ArgsSchema
from pydantic import BaseModel
from typing_extensions import deprecated
from uipath.agent.models.agent import (
    AgentToolArgumentArgumentProperties,
    AgentToolArgumentProperties,
    AgentToolArrayBuilderArgumentProperties,
    AgentToolObjectBuilderArgumentProperties,
    AgentToolStaticArgumentProperties,
    AgentToolTextBuilderArgumentProperties,
)
from uipath.agent.utils.text_tokens import build_string_from_tokens
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)
from uipath_langchain.agent.react.jsonschema_pydantic_converter import create_model
from uipath_langchain.agent.react.types import AgentGraphState
from uipath_langchain.agent.tools.schema_editing import (
    InvalidStaticArgError,
    SchemaNavigationError,
    _navigate_schema_inlining_refs,
    apply_static_value_to_schema,
    parse_jsonpath_segments,
)

from .argument_properties_mixin import (
    ArgumentPropertiesMixin as ArgumentPropertiesMixin,
)
from .structured_tool_with_argument_properties import (
    StructuredToolWithArgumentProperties,
)
from .utils import sanitize_dict_for_serialization

logger = logging.getLogger(__name__)


class ToolStaticArgument(BaseModel):
    """Tool static argument model."""

    value: Any
    display_value: Any
    is_sensitive: bool


_INDEX_AND_REST_REGEX = re.compile(r"^\[(\d+)\](.*)$")

_SENSITIVE_ITEM_PLACEHOLDER = "<hidden>"


def has_argument_bindings(
    tool: BaseTool,
) -> TypeGuard[StructuredToolWithArgumentProperties]:
    """Whether ``tool`` carries configured argument bindings.

    True for a structured tool whose ``argument_properties`` bind at least one
    argument to a static value, an agent input, or a text, array or object built
    from inputs. These are the tools :class:`StaticArgsHandler` rewrites.
    """
    return (
        isinstance(tool, ArgumentPropertiesMixin)
        and isinstance(tool, StructuredTool)
        and bool(tool.argument_properties)
    )


def _agent_input_from_state(
    state: BaseModel, input_schema: type[BaseModel]
) -> dict[str, Any]:
    """The agent input held in a graph state, keyed by the input schema's property names.

    Bindings name a schema property, which is the field's alias when the property
    is not a valid Python name (``customer-id``) or clashes with a pydantic member
    (``schema``), so the input is dumped by alias. Only the input schema's fields
    are read: channels the graph owns (``messages`` and the rest of
    ``AgentGraphState``) are left out even when the input schema also declares
    them, and the message history is neither dumped nor validated. Defaults are
    kept, nested ones included, so a binding to a field the caller left out
    resolves to the field's default.
    """
    graph_channels = set(input_schema.model_fields) & set(AgentGraphState.model_fields)
    fields = {
        name: getattr(state, name)
        for name in input_schema.model_fields
        if name not in graph_channels and hasattr(state, name)
    }
    return input_schema.model_construct(**fields).model_dump(
        by_alias=True, exclude=graph_channels
    )


def _resolve_argument_properties(
    argument_properties: Mapping[str, AgentToolArgumentProperties],
    agent_input: dict[str, Any],
    tool_name: str | None = None,
) -> dict[str, ToolStaticArgument]:
    """Resolves the different variants of argument properties to static arguments."""

    def resolve_to_static(
        props: AgentToolArgumentProperties,
        json_path: str,
    ) -> ToolStaticArgument | None:
        """Resolves argument, textBuilder, and arrayBuilder variants to static."""
        match props:
            case AgentToolStaticArgumentProperties():
                return ToolStaticArgument(
                    value=props.value,
                    display_value=props.value,
                    is_sensitive=props.is_sensitive,
                )
            case AgentToolArgumentArgumentProperties():
                try:
                    argument_expr = parse(props.argument_path)
                except JsonPathParserError as e:
                    tool_ref = f" of tool '{tool_name}'" if tool_name else ""
                    raise AgentRuntimeError(
                        code=AgentRuntimeErrorCode.INVALID_STATIC_ARGUMENT,
                        title="Malformed argument path in tool configuration",
                        detail=(
                            f"The argument binding '{json_path}'{tool_ref} has a "
                            f"malformed JSONPath expression {props.argument_path!r}: {e} "
                            "Fix the argument path in the agent configuration."
                        ),
                        category=UiPathErrorCategory.SYSTEM,
                    ) from e
                agent_argument = argument_expr.find(agent_input)
                if not agent_argument:
                    return None
                else:
                    argument_value = agent_argument[0].value
                return ToolStaticArgument(
                    value=argument_value,
                    display_value=argument_value,
                    is_sensitive=props.is_sensitive,
                )
            case AgentToolTextBuilderArgumentProperties():
                text_value = build_string_from_tokens(props.tokens, agent_input)
                return ToolStaticArgument(
                    value=text_value,
                    display_value=text_value,
                    is_sensitive=props.is_sensitive,
                )
            case AgentToolArrayBuilderArgumentProperties():
                return resolve_arraybuilder(json_path, argument_properties)
            case AgentToolObjectBuilderArgumentProperties():
                # A marker: the object's properties are resolved individually.
                return None
            case _:
                raise ValueError(f"Unsupported argument property type: {type(props)}")

    def resolve_arraybuilder(
        base_path: str,
        argument_properties: Mapping[str, AgentToolArgumentProperties],
    ) -> ToolStaticArgument:
        """Build an array value from arrayBuilder indexed children.

        Only direct indexed children ``base_path[N]`` are considered; entries
        with other nested properties are out of scope and silently skipped."""

        base_with_bracket = base_path + "["
        direct_children: dict[int, AgentToolArgumentProperties] = {}
        max_index = -1

        for path, props in argument_properties.items():
            if not path.startswith(base_with_bracket):
                continue
            match = _INDEX_AND_REST_REGEX.match(path[len(base_path) :])
            if not match or match.group(2) != "":
                continue
            idx = int(match.group(1))
            direct_children[idx] = props
            if idx > max_index:
                max_index = idx

        runtime_items: list[Any] = []
        display_items: list[Any] = []
        for i in range(max_index + 1):
            item_props = direct_children.get(i)
            if item_props is None:
                runtime_items.append(None)
                display_items.append(None)
                continue
            resolved = resolve_to_static(item_props, f"{base_path}[{i}]")
            if resolved is None:
                runtime_items.append(None)
                display_items.append(None)
            else:
                runtime_items.append(resolved.value)
                display_value = (
                    _SENSITIVE_ITEM_PLACEHOLDER
                    if resolved.is_sensitive
                    else resolved.display_value
                )
                display_items.append(display_value)

        return ToolStaticArgument(
            value=runtime_items, display_value=display_items, is_sensitive=False
        )

    def deduplicate_argument_properties(
        properties: Mapping[str, AgentToolArgumentProperties],
    ) -> Iterator[tuple[str, AgentToolArgumentProperties]]:
        """Skips more specific argument properties. In effect, prioritizes parent paths over child paths.

        An objectBuilder is only a marker and never shadows its children, which
        carry their own argument properties."""

        last_yielded: str | None = None
        for json_path in sorted(properties.keys()):
            if last_yielded is not None and json_path.startswith(last_yielded):
                continue
            if isinstance(
                properties[json_path], AgentToolObjectBuilderArgumentProperties
            ):
                continue
            yield json_path, properties[json_path]
            last_yielded = json_path

    static_args: dict[str, ToolStaticArgument] = {}
    for json_path, props in deduplicate_argument_properties(argument_properties):
        static_arg = resolve_to_static(props, json_path)
        if static_arg is not None:
            static_args[json_path] = static_arg
    return static_args


def _static_argument_target(
    schema: dict[str, Any],
    json_path: str,
    value: Any,
    integration_binding: AgentToolArgumentProperties | None,
) -> str | None:
    """Return the field to pin and update, or None to skip an unsupported binding."""
    if not isinstance(
        integration_binding,
        (AgentToolStaticArgumentProperties, AgentToolArgumentArgumentProperties),
    ):
        return json_path
    if "'][*][*][*]" in json_path:
        return None
    if not json_path.endswith("'][*][*]"):
        return json_path
    if value is None:
        return None

    # IS names the cells. Check the path first so stale bindings are still skipped,
    # then validate the whole matrix before making the field optional.
    segments = parse_jsonpath_segments(json_path)
    _navigate_schema_inlining_refs(schema, segments, preserve_ref_description=True)
    matrix = _navigate_schema_inlining_refs(
        schema, segments[:-2], preserve_ref_description=True
    )
    if (
        not isinstance(value, list)
        or not all(isinstance(row, list) for row in value)
        or not Draft202012Validator(schema).evolve(schema=matrix).is_valid(value)
    ):
        raise InvalidStaticArgError(
            f"Static value for field '{segments[-3]}' must be a list of lists "
            "matching the declared schema."
        )
    return json_path.removesuffix("[*][*]")


def _apply_static_arguments_to_schema(
    tool: StructuredToolWithArgumentProperties,
    static_args: dict[str, ToolStaticArgument],
) -> tuple[StructuredToolWithArgumentProperties, dict[str, Any]]:
    """Modify tool schema based on pre-resolved static arguments.

    Args:
        tool: The tool to modify
        static_args: The mapping from JSON paths to static arguments

    Returns:
        The schema-modified tool and the values to apply at execution time,
        keyed by target path. Paths rejected by the schema are skipped.
    """
    if not static_args:
        return tool, {}

    if isinstance(tool.args_schema, dict):
        modified_json_schema = copy.deepcopy(tool.args_schema)
    elif tool.args_schema and issubclass(tool.args_schema, BaseModel):
        modified_json_schema = tool.args_schema.model_json_schema()
    else:
        return tool, {path: arg.value for path, arg in static_args.items()}

    integration_bindings = (
        tool.argument_properties
        if (tool.metadata or {}).get("tool_type") == "integration"
        else {}
    )
    applied_values: dict[str, Any] = {}
    for json_path, static_arg in static_args.items():
        binding = integration_bindings.get(json_path)
        try:
            target = _static_argument_target(
                modified_json_schema, json_path, static_arg.value, binding
            )
            if target is None:
                continue

            # Show configured matrices as optional instead of a JSON string enum.
            is_matrix = target != json_path
            apply_static_value_to_schema(
                modified_json_schema,
                target,
                static_arg.display_value,
                is_sensitive=static_arg.is_sensitive or is_matrix,
                pin_literal_choices=isinstance(
                    binding, AgentToolStaticArgumentProperties
                ),
            )
            applied_values[target] = static_arg.value
        except InvalidStaticArgError as e:
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.INVALID_STATIC_ARGUMENT,
                title="Invalid static argument value",
                detail=f"At path '{json_path}' for tool '{tool.name}': {e}",
                category=UiPathErrorCategory.USER,
            ) from e
        except SchemaNavigationError as e:
            logger.warning(
                f"Skipping invalid static argument path '{json_path}' for tool '{tool.name}': {e}"
            )

    modified_tool = tool.model_copy(deep=True)
    modified_tool.args_schema = create_model(modified_json_schema)

    return modified_tool, applied_values


@deprecated(
    "Use StaticArgsHandler to modify LLM tool calls directly."
    "Applying static args in the tool node conflicts with guardrails"
)
def resolve_static_args(
    tool: ArgumentPropertiesMixin,
    agent_input: dict[str, Any],
) -> dict[str, Any]:
    """Resolves static arguments for a given resource with a given input.

    Args:
        tool: The tool with argument_properties.
        agent_input: The input arguments passed to the agent.

    Returns:
        A dictionary of expanded arguments to be used in the tool call.
    """

    static_arguments = _resolve_argument_properties(
        tool.argument_properties, agent_input
    )
    return {
        json_path: static_argument.value
        for json_path, static_argument in static_arguments.items()
    }


def apply_static_args(
    static_args: dict[str, Any],
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Applies static arguments to the given input arguments.

    Args:
        static_args: Dictionary of static arguments {json_path: value} to apply.
        kwargs: Original input arguments to the tool.

    Returns:
        Merged input arguments with static arguments applied.
    """

    sanitized_args = sanitize_dict_for_serialization(kwargs)
    for json_path, value in static_args.items():
        expr = parse(json_path)

        if json_path.endswith("[*]"):
            # This targets the array itself
            array_json_path = json_path[:-3]
            array_expr = parse(array_json_path)
            actual_array = array_expr.find(sanitized_args)
            actual_value = actual_array[0].value
            if isinstance(actual_value, list) and len(actual_value) == 0:
                # The array is empty. Updating it with jsonpath will leave it empty.
                # We instead replace the empty array with a single static value
                array_expr.update_or_create(sanitized_args, [value])
                continue

        expr.update_or_create(sanitized_args, value)

    return sanitized_args


class ToolWithBoundArguments(BaseTool):
    """A tool with argument bindings, as one model call offers it.

    The model sees the pinned copy's schema. Running it writes the resolved
    values over the input and runs the original tool, which validates the merged
    arguments against its own schema. The tool node runs the original on the
    model's rewritten tool call; running this covers a caller that runs an
    offered tool itself, such as the code interpreter's bridge.
    """

    pinned: BaseTool
    original: BaseTool
    bound_values: dict[str, Any]

    @property
    def tool_call_schema(self) -> ArgsSchema:
        return self.pinned.tool_call_schema

    def _with_bound_values(self, tool_input: str | dict[str, Any]) -> dict[str, Any]:
        if not isinstance(tool_input, dict):
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.INVALID_INPUT_ARGUMENT,
                title=f"Invalid input for tool '{self.name}'",
                detail=(
                    f"Tool '{self.name}' takes its arguments as an object, "
                    f"not {type(tool_input).__name__}."
                ),
                category=UiPathErrorCategory.USER,
            )
        return apply_static_args(self.bound_values, tool_input)

    def run(self, tool_input: str | dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        return self.original.run(self._with_bound_values(tool_input), *args, **kwargs)

    async def arun(
        self, tool_input: str | dict[str, Any], *args: Any, **kwargs: Any
    ) -> Any:
        return await self.original.arun(
            self._with_bound_values(tool_input), *args, **kwargs
        )

    def with_original(self, original: BaseTool) -> "ToolWithBoundArguments":
        """This tool, applying its bindings around ``original`` instead."""
        return self.model_copy(update={"original": original})

    def _run(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise NotImplementedError("run and arun delegate to the original tool")


class StaticArgsResolution:
    """Configured argument bindings resolved against one agent input.

    Pins tools on demand and writes the resolved values into tool calls. A model
    call that keeps the resolution it bound its tools with applies those values,
    whatever another invocation resolves in the meantime.
    """

    def __init__(self, agent_input: Mapping[str, Any]) -> None:
        self._agent_input = dict(agent_input)
        self._pinned_tools: dict[str, BaseTool] = {}
        self._bound_tools: dict[str, BaseTool] = {}
        self._sanitized_static_values: dict[str, dict[str, Any]] = {}

    def pin(self, tools: Sequence[BaseTool]) -> list[BaseTool]:
        """``tools`` in order, each tool with bindings swapped for a copy whose schema pins them.

        A tool without bindings is returned as is. A tool is resolved the first
        time it is seen, so one added on a later call is resolved then.
        """
        pinned: list[BaseTool] = []
        for tool in tools:
            if not has_argument_bindings(tool):
                pinned.append(tool)
                continue
            if tool.name not in self._pinned_tools:
                self._resolve(tool)
            pinned.append(self._pinned_tools[tool.name])
        return pinned

    def bind(self, tools: Sequence[BaseTool]) -> list[BaseTool]:
        """``tools`` in order, each tool with bindings swapped for one that applies them.

        The swapped-in tool has the schema :meth:`pin` gives, and running it
        writes the resolved values over its input before the original tool runs.
        A tool whose bindings resolve to nothing is returned as is.
        """
        bound: list[BaseTool] = []
        for tool, pinned in zip(tools, self.pin(tools), strict=True):
            values = self._sanitized_static_values.get(tool.name)
            if pinned is tool or not values:
                bound.append(tool)
                continue
            if tool.name not in self._bound_tools:
                self._bound_tools[tool.name] = ToolWithBoundArguments(
                    name=pinned.name,
                    description=pinned.description,
                    args_schema=pinned.args_schema,
                    return_direct=pinned.return_direct,
                    response_format=pinned.response_format,
                    tags=pinned.tags,
                    metadata=pinned.metadata,
                    extras=pinned.extras,
                    pinned=pinned,
                    original=tool,
                    bound_values=values,
                )
            bound.append(self._bound_tools[tool.name])
        return bound

    def _resolve(self, tool: StructuredToolWithArgumentProperties) -> None:
        static_args = _resolve_argument_properties(
            tool.argument_properties, self._agent_input, tool_name=tool.name
        )
        modified_tool, applied_values = _apply_static_arguments_to_schema(
            tool, static_args
        )
        self._pinned_tools[tool.name] = modified_tool
        self._sanitized_static_values[tool.name] = sanitize_dict_for_serialization(
            applied_values
        )

    def apply_to_response(self, tool_calls: list[ToolCall]) -> None:
        """Applies the resolved bindings to tool calls in-place."""
        if not tool_calls or not self._sanitized_static_values:
            return

        for tool_call in tool_calls:
            static_values = self._sanitized_static_values.get(tool_call["name"])
            if static_values:
                tool_call["args"] = apply_static_args(static_values, tool_call["args"])


class StaticArgsHandler:
    """Resolves configured argument bindings for a node or middleware that outlives one run.

    Keeps the resolution of the latest agent input, so the model calls of one run
    share it, and starts a new one when the input changes.
    """

    def __init__(self) -> None:
        self._latest: tuple[dict[str, Any], StaticArgsResolution] | None = None
        self._current: StaticArgsResolution | None = None

    def resolution_for(self, agent_input: Mapping[str, Any]) -> StaticArgsResolution:
        """The resolution for ``agent_input``: the latest one when the input is unchanged."""
        latest = self._latest
        if latest is not None and latest[0] == agent_input:
            return latest[1]
        resolution = StaticArgsResolution(agent_input)
        self._latest = (copy.deepcopy(dict(agent_input)), resolution)
        return resolution

    def resolution_from_state(
        self, state: BaseModel, input_schema: type[BaseModel]
    ) -> StaticArgsResolution:
        """The resolution for the agent input held in ``state``.

        Only the input schema's fields are read from the state. Channels the graph
        owns (``messages`` and the rest of ``AgentGraphState``) are left out even
        when the input schema also declares them.
        """
        return self.resolution_for(_agent_input_from_state(state, input_schema))

    def initialize(
        self,
        tools: Sequence[BaseTool],
        state: BaseModel,
        input_schema: type[BaseModel],
    ) -> list[BaseTool]:
        """Resolves against ``state`` and returns ``tools`` pinned, for :meth:`apply_to_response`.

        The pair shares the handler's current resolution, so calls must not
        interleave; a caller that awaits between the two should hold the
        :class:`StaticArgsResolution` from :meth:`resolution_from_state` instead.
        """
        self._current = self.resolution_from_state(state, input_schema)
        return self._current.pin(tools)

    def apply_to_response(self, tool_calls: list[ToolCall]) -> None:
        """Applies the resolution of the last :meth:`initialize` to tool calls in-place."""
        if self._current is not None:
            self._current.apply_to_response(tool_calls)
