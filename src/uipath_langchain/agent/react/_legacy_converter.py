"""Schema-to-model conversion via ``jsonschema-pydantic-converter``.

The original backend, kept selectable so the newer code-generator path can be
rolled out behind a flag. See :mod:`jsonschema_pydantic_converter` (the façade in
this package) for how the two are chosen.

An object written inline (not under ``$defs``) that contains a ``$ref`` produces a
fully defined nested model, so a consumer copying the field annotations into a
model in another module gets a complete type.

Differences that remain against the code-generator backend, none of them
failures: generated types are named ``DynamicType_N`` rather than after the
schema, and those names reach the language model through ``$defs``; models built
for inline objects keep the converter's own module rather than this conversion's
pseudo-module; and an object declared solely by ``additionalProperties`` becomes
a model rather than a dict.
"""

import inspect
import re
import sys
from types import ModuleType
from typing import Any, Type, cast

from jsonschema_pydantic_converter import transform_with_modules
from pydantic import BaseModel, PydanticUndefinedAnnotation
from pydantic_core import SchemaError, SchemaValidator, core_schema
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import AgentStartupError, AgentStartupErrorCode

# Keywords whose value is a JSON instance, not a subschema: a "pattern" key
# inside one is data and must be left alone.
_INSTANCE_KEYWORDS = frozenset({"default", "const", "enum", "examples"})

# Keywords whose value maps names to subschemas: the keys are user-chosen names
# (a property may well be called "pattern" or "default"), not keywords.
_SCHEMA_MAP_KEYWORDS = frozenset(
    {"properties", "$defs", "definitions", "patternProperties", "dependentSchemas"}
)


def _rust_regex_compiles(pattern: str) -> bool:
    """Whether pydantic-core's default ``rust-regex`` engine accepts `pattern`."""
    try:
        SchemaValidator(core_schema.str_schema(pattern=pattern))
    except SchemaError:
        return False
    return True


def _compile_pattern(pattern: str, pointer: str) -> str | re.Pattern[str]:
    """Hand pydantic a ``pattern`` it can build a validator for.

    JSON Schema patterns are ECMA-262, where look-around is valid, but the
    converter builds its models with pydantic's default ``rust-regex`` engine,
    which rejects it, and offers no way to choose another. Pydantic compiles a
    pattern given as a compiled ``re.Pattern`` with ``python-re`` whatever the
    model's ``regex_engine``, so such a pattern is passed precompiled. Patterns
    the default engine accepts are left as they are, keeping its linear-time
    matching.
    """
    if _rust_regex_compiles(pattern):
        return pattern
    try:
        return re.compile(pattern)
    except re.error as e:
        raise AgentStartupError(
            code=AgentStartupErrorCode.INVALID_TOOL_CONFIG,
            title="Invalid schema",
            detail=(
                f"The pattern '{pattern}' at '{pointer}' is not a supported "
                f"regular expression: {e}."
            ),
            # the user's own schema, not a fault to retry: shown unwrapped
            category=UiPathErrorCategory.USER,
        ) from e


def _compile_unsupported_patterns(node: Any, pointer: str = "#") -> Any:
    """A copy of `node` with every pattern ``rust-regex`` rejects precompiled."""
    if isinstance(node, list):
        return [
            _compile_unsupported_patterns(item, f"{pointer}/{index}")
            for index, item in enumerate(node)
        ]
    if not isinstance(node, dict):
        return node
    converted: dict[str, Any] = {}
    for key, value in node.items():
        child = f"{pointer}/{key}"
        if key in _INSTANCE_KEYWORDS:
            converted[key] = value
        elif key == "pattern" and isinstance(value, str):
            converted[key] = _compile_pattern(value, child)
        elif key in _SCHEMA_MAP_KEYWORDS and isinstance(value, dict):
            converted[key] = {
                name: _compile_unsupported_patterns(subschema, f"{child}/{name}")
                for name, subschema in value.items()
            }
        else:
            converted[key] = _compile_unsupported_patterns(value, child)
    return converted


def _create_dynamic_module(module_name: str) -> ModuleType:
    """Register the pseudo-module that holds one schema's generated classes.

    The converter reuses generic class names (``DynamicType_0``, ...) across
    schemas, so a shared module would let qualified-name lookups (e.g.
    LangGraph checkpoint deserialization) resolve to a class generated from a
    different schema.
    """
    pseudo_module = ModuleType(module_name)
    sys.modules[module_name] = pseudo_module
    return pseudo_module


def create_model(
    schema: dict[str, Any],
    module_name: str,
) -> Type[BaseModel]:
    """Convert a JSON schema dict to a Pydantic model homed in `module_name`.

    Raises:
        AgentStartupError: If the schema contains a type that cannot be resolved,
            or a pattern that is not a regular expression.
    """
    try:
        model, namespace = transform_with_modules(_compile_unsupported_patterns(schema))
    except PydanticUndefinedAnnotation as e:
        # Strip the __ prefix the converter adds to forward references
        # so the user sees the original type name from their JSON schema.
        type_name = e.name.lstrip("_") if e.name else None
        raise AgentStartupError(
            code=AgentStartupErrorCode.INVALID_TOOL_CONFIG,
            title="Invalid schema",
            detail=(
                f"Type '{type_name}' could not be resolved. "
                f"Check that all $ref targets have matching entries in $defs."
            ),
        ) from e

    pseudo_module = _create_dynamic_module(module_name)

    for type_name, type_def in namespace.items():
        setattr(pseudo_module, type_name, type_def)
        if inspect.isclass(type_def) and issubclass(type_def, BaseModel):
            type_def.__module__ = pseudo_module.__name__
            # the namespace key is a forward-ref alias, not the class's
            # __name__; register under __name__ too so qualified-name lookups
            # (e.g. checkpoint deserialization) resolve.
            setattr(pseudo_module, type_def.__name__, type_def)
            # per-class marker for lookups by the schema's original type name.
            cast(Any, type_def).__uipath_marker_name__ = type_name

    setattr(pseudo_module, model.__name__, model)
    model.__module__ = pseudo_module.__name__

    return model
