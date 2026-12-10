from copy import copy
from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from langchain_core.tools.base import (
    ArgsSchema,
    _get_runnable_config_param,
    _is_injected_arg_type,
    _patch_json_schema_cache,
    get_all_basemodel_annotations,
)
from langchain_core.utils._signature import _signature_parameters
from langchain_core.utils.pydantic import _create_subset_model_v2, get_fields
from pydantic import BaseModel, ValidationError
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)


class BaseUiPathStructuredTool(StructuredTool):
    """Base class for UiPath structured tools.

    Extends LangChain's StructuredTool with two categories of override:

    1. Upstream-pinned: _run, _arun. These mirror StructuredTool's implementation
       verbatim except the self parameter is renamed to avoid colliding with a
       payload key literally named 'self'. DO NOT CHANGE — bytecode-pin tests
       catch upstream drift and require re-syncing when LangChain changes.

    2. Intentional divergence: _parse_input, tool_call_schema. These preserve
       user-facing argument names through schema generation and validation.
    """

    def _run(
        __obj_internal_self__,
        *args: Any,
        config: RunnableConfig,
        run_manager: CallbackManagerForToolRun | None = None,
        **kwargs: Any,
    ) -> Any:
        """Use the tool.

        Args:
            *args: Positional arguments to pass to the tool
            config: Configuration for the run
            run_manager: Optional callback manager to use for the run
            **kwargs: Keyword arguments to pass to the tool

        Returns:
            The result of the tool execution
        """
        if __obj_internal_self__.func:
            if run_manager and _signature_parameters(__obj_internal_self__.func).get(
                "callbacks"
            ):
                kwargs["callbacks"] = run_manager.get_child()
            if config_param := _get_runnable_config_param(__obj_internal_self__.func):
                kwargs[config_param] = config
            return __obj_internal_self__.func(*args, **kwargs)
        msg = "StructuredTool does not support sync invocation."
        raise NotImplementedError(msg)

    async def _arun(
        __obj_internal_self__,
        *args: Any,
        config: RunnableConfig,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
        **kwargs: Any,
    ) -> Any:
        """Use the tool asynchronously.

        Args:
            *args: Positional arguments to pass to the tool
            config: Configuration for the run
            run_manager: Optional callback manager to use for the run
            **kwargs: Keyword arguments to pass to the tool

        Returns:
            The result of the tool execution
        """
        if __obj_internal_self__.coroutine:
            if run_manager and _signature_parameters(
                __obj_internal_self__.coroutine
            ).get("callbacks"):
                kwargs["callbacks"] = run_manager.get_child()
            if config_param := _get_runnable_config_param(
                __obj_internal_self__.coroutine
            ):
                kwargs[config_param] = config
            return await __obj_internal_self__.coroutine(*args, **kwargs)

        # If self.coroutine is None, then this will delegate to the default
        # implementation which is expected to delegate to _run on a separate thread.
        return await super()._arun(
            *args, config=config, run_manager=run_manager, **kwargs
        )

    def _parse_input(
        self, tool_input: str | dict[str, Any], tool_call_id: str | None
    ) -> str | dict[str, Any]:
        """Parse and validate tool input, resolving aliased fields by Python name.

        Unlike _run/_arun, this method intentionally diverges from upstream.

        Upstream StructuredTool._parse_input builds the kwargs dict via
        getattr(validated_instance, alias). For aliases that shadow inherited
        BaseModel members (e.g. 'schema', 'copy', 'validate', 'dict', 'json'),
        this returns the inherited method instead of the aliased field value.
        Fields produced by jsonschema-pydantic-converter for reserved JSON property
        names use exactly such aliases (schema -> schema_ with alias='schema').
        """
        try:
            parsed = super()._parse_input(tool_input, tool_call_id)
        except ValidationError as e:
            raise self._invalid_input_error(e) from e
        if not isinstance(parsed, dict) or not isinstance(tool_input, dict):
            return parsed

        input_args = self.args_schema
        if not (isinstance(input_args, type) and issubclass(input_args, BaseModel)):
            return parsed

        fields = get_fields(input_args)
        alias_to_name = {
            field.alias: name
            for name, field in fields.items()
            if field.alias and field.alias != name
        }
        if not alias_to_name:
            return parsed

        result = input_args.model_validate(tool_input)
        for alias, python_name in alias_to_name.items():
            if alias in parsed:
                parsed[alias] = getattr(result, python_name)
        return parsed

    def _invalid_input_error(self, error: ValidationError) -> Exception:
        return AgentRuntimeError(
            code=AgentRuntimeErrorCode.INVALID_INPUT_ARGUMENT,
            title=f"Invalid input for tool '{self.name}'",
            detail=(
                "Revise the agent prompt or tool configuration so the generated "
                f"arguments match the tool input schema.\n\n{error}"
            ),
            category=UiPathErrorCategory.USER,
        )

    @property
    def tool_call_schema(self) -> ArgsSchema:
        """Return the LLM-facing schema with the original argument names."""
        if (memo := self._tool_call_schema_memo) is not None:
            return memo

        if isinstance(self.args_schema, dict):
            return super().tool_call_schema
        source = self.get_input_schema()
        if not issubclass(source, BaseModel):
            return super().tool_call_schema
        if not source.__pydantic_complete__:
            source.model_rebuild()

        annotations = get_all_basemodel_annotations(source)
        fields = [
            name
            for name, annotation in annotations.items()
            if not _is_injected_arg_type(annotation)
        ]
        # A Pydantic signature can omit literal JSON keys and validation aliases.
        # Rebuild their annotations so the injected-argument filter also sees metadata.
        omitted = {
            name: field
            for name, field in source.model_fields.items()
            if name not in annotations
            and not source.__pydantic_custom_init__
            and field.init is not False
            and not _is_injected_arg_type(field.rebuild_annotation())
        }
        fields.extend(omitted)
        aliased = {
            name: field
            for name in fields
            if (field := source.model_fields[name]).alias not in (None, name)
        }
        if not omitted and not aliased:
            return super().tool_call_schema

        if omitted:
            # Default factories can read fields that precede them in the source model.
            selected = set(fields)
            fields = [name for name in source.model_fields if name in selected]

        subset = _create_subset_model_v2(
            self.name, source, fields, fn_description=self.description
        )
        for name, source_field in omitted.items():
            subset.model_fields[name] = copy(source_field)
        for name, source_field in aliased.items():
            subset_field = subset.model_fields[name]
            subset_field.alias = source_field.alias
            subset_field.validation_alias = source_field.validation_alias
            subset_field.serialization_alias = source_field.serialization_alias

        if aliased or any(
            field.validation_alias is not None or field.serialization_alias is not None
            for field in omitted.values()
        ):
            subset.model_config["serialize_by_alias"] = True
            subset.model_config["populate_by_name"] = True
        subset.model_rebuild(force=True)

        _patch_json_schema_cache(subset)
        self._tool_call_schema_memo = subset
        return subset
