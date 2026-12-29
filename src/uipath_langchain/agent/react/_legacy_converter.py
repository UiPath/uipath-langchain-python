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
import sys
from types import ModuleType
from typing import Any, Type, cast

from jsonschema_pydantic_converter import transform_with_modules
from pydantic import BaseModel, PydanticUndefinedAnnotation, RootModel
from pydantic import create_model as create_pydantic_model

from uipath_langchain.agent.exceptions import AgentStartupError, AgentStartupErrorCode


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


def _transform(schema: dict[str, Any]) -> tuple[Type[BaseModel], dict[str, Any]]:
    """Run the converter, giving a schema that is not an object its own class.

    For those the converter returns ``RootModel[ForwardRef("__Name")]``, a class
    pydantic caches by the definition's name. Two schemas that both name their
    definition ``root``, as connector tools do, would share the first one's class.
    Converting the schema as a field resolves its references without that cache.
    """
    model, namespace = transform_with_modules(schema)
    if not issubclass(model, RootModel):
        return model, namespace

    definitions = {k: schema[k] for k in ("$defs", "definitions") if k in schema}
    holder, namespace = transform_with_modules(
        {
            **definitions,
            "type": "object",
            "properties": {
                "value": {k: v for k, v in schema.items() if k not in definitions}
            },
            "required": ["value"],
        }
    )
    root_type = holder.model_fields["value"].rebuild_annotation()
    own_model = create_pydantic_model(
        model.__name__, __base__=RootModel, root=(root_type, ...)
    )
    return own_model, namespace


def create_model(
    schema: dict[str, Any],
    module_name: str,
) -> Type[BaseModel]:
    """Convert a JSON schema dict to a Pydantic model homed in `module_name`.

    Raises:
        AgentStartupError: If the schema contains a type that cannot be resolved.
    """
    try:
        model, namespace = _transform(schema)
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
