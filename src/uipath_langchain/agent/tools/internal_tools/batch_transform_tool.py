"""Batch Transform tool for creating and retrieving batch transformations."""

import uuid
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import StructuredTool
from langgraph.types import interrupt
from uipath.agent.models.agent import (
    AgentInternalBatchTransformToolProperties,
    AgentInternalToolResourceConfig,
    AgentToolArgumentArgumentProperties,
)
from uipath.core.feature_flags import FeatureFlags
from uipath.eval.mocks import mockable
from uipath.platform import UiPath
from uipath.platform.common import (
    CreateBatchTransform,
    UiPathConfig,
    WaitEphemeralIndex,
)
from uipath.platform.context_grounding import (
    BatchTransformOutputColumn,
    EphemeralIndexUsage,
)
from uipath.platform.context_grounding.context_grounding_index import (
    ContextGroundingIndex,
)
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain._utils.durable_interrupt import (
    SUSPENDS_RUN,
    SkipInterruptValue,
    durable_interrupt,
)
from uipath_langchain.agent.exceptions import AgentStartupError, AgentStartupErrorCode
from uipath_langchain.agent.react.jsonschema_pydantic_converter import create_model
from uipath_langchain.agent.tools.internal_tools.query_setting import (
    is_query_empty,
    raise_empty_query_error,
)
from uipath_langchain.agent.tools.internal_tools.schema_utils import (
    BATCH_TRANSFORM_OUTPUT_SCHEMA,
    add_query_field_to_schema,
)
from uipath_langchain.agent.tools.structured_tool_with_argument_properties import (
    StructuredToolWithArgumentProperties,
)
from uipath_langchain.agent.tools.utils import sanitize_tool_name

BATCH_TRANSFORM_FROM_ATTACHMENT_KILL_SWITCH = "DisableBatchTransformFromAttachment"


class ReadyEphemeralIndex(SkipInterruptValue):
    """An ephemeral index that is already ready (no wait needed)."""

    def __init__(self, index: ContextGroundingIndex):
        self.index = index

    @property
    def resume_value(self) -> Any:
        return self.index.model_dump()


def create_batch_transform_tool(
    resource: AgentInternalToolResourceConfig, llm: BaseChatModel
) -> StructuredTool:
    """Create a Batch Transform internal tool from resource configuration."""
    if not isinstance(resource.properties, AgentInternalBatchTransformToolProperties):
        raise AgentStartupError(
            code=AgentStartupErrorCode.INVALID_TOOL_CONFIG,
            title="Invalid Batch Transform tool properties",
            detail=f"Expected AgentInternalBatchTransformToolProperties, got {type(resource.properties)}.",
            category=UiPathErrorCategory.SYSTEM,
        )

    tool_name = sanitize_tool_name(resource.name)
    properties = resource.properties
    settings = properties.settings

    # Extract settings
    query_setting = settings.query
    folder_path_prefix_setting = settings.folder_path_prefix
    output_columns_setting = settings.output_columns
    web_search_grounding_setting = settings.web_search_grounding

    is_query_static = query_setting and query_setting.variant == "static"
    static_query = query_setting.value if is_query_static else None

    argument_properties = dict(resource.argument_properties)
    if query_setting and query_setting.variant == "argument":
        argument_properties["query"] = AgentToolArgumentArgumentProperties(
            is_sensitive=False,
            argument_path=(query_setting.value or "").strip("{}"),
        )

    static_folder_path_prefix = None
    if folder_path_prefix_setting:
        static_folder_path_prefix = getattr(folder_path_prefix_setting, "value", None)

    static_web_search = False
    if web_search_grounding_setting:
        value = getattr(web_search_grounding_setting, "value", None)
        static_web_search = value == "Enabled" if value else False

    batch_transform_output_columns = [
        BatchTransformOutputColumn(name=col.name, description=col.description or "")
        for col in output_columns_setting
    ]

    # Use resource input schema and add query field if dynamic
    input_schema = dict(resource.input_schema)
    if not is_query_static:
        add_query_field_to_schema(
            input_schema,
            query_description=query_setting.description if query_setting else None,
            default_description="Describe the task: what to research, what to synthesize.",
        )

    # Create input model from modified schema
    input_model = create_model(input_schema)
    output_model = create_model(BATCH_TRANSFORM_OUTPUT_SCHEMA)

    async def batch_transform_tool_fn(**kwargs: Any) -> dict[str, Any]:
        query = kwargs.get("query") if not is_query_static else static_query
        if is_query_empty(query):
            raise_empty_query_error(
                resource.name,
                query_setting,
                argument_properties,
                task_hint="Describe what to research and what to synthesize.",
            )

        if "attachment" not in kwargs:
            raise ValueError("Argument 'attachment' is not available")

        attachment = kwargs.get("attachment")
        if not attachment:
            raise ValueError("Attachment is required for Batch Transform tool")

        attachment_id = getattr(attachment, "ID", None)
        if not attachment_id:
            raise ValueError("Attachment ID is required")

        destination_path = kwargs.get("destination_path", "output.csv")

        @mockable(
            name=resource.name,
            description=resource.description,
            input_schema=input_model.model_json_schema() if input_model else None,
            output_schema=output_model.model_json_schema(),
            example_calls=[],  # Examples cannot be provided for internal tools
        )
        async def invoke_batch_transform(**_tool_kwargs: Any):
            if not FeatureFlags.is_flag_enabled(
                BATCH_TRANSFORM_FROM_ATTACHMENT_KILL_SWITCH, default=False
            ):
                interrupt(
                    CreateBatchTransform(
                        name=f"task-{uuid.uuid4()}",
                        prompt=query,
                        output_columns=batch_transform_output_columns,
                        attachment=attachment_id,
                        enable_web_search_grounding=static_web_search,
                        destination_path=destination_path,
                        index_folder_key=UiPathConfig.folder_key,
                    )
                )
            else:

                @durable_interrupt
                async def create_ephemeral_index():
                    uipath = UiPath()
                    ephemeral_index = (
                        await uipath.context_grounding.create_ephemeral_index_async(
                            usage=EphemeralIndexUsage.BATCH_RAG,
                            attachments=[attachment_id],
                            folder_key=UiPathConfig.folder_key,
                        )
                    )
                    if ephemeral_index.in_progress_ingestion():
                        return WaitEphemeralIndex(index=ephemeral_index)
                    return ReadyEphemeralIndex(index=ephemeral_index)

                index_result = await create_ephemeral_index()
                if isinstance(index_result, dict):
                    ephemeral_index = ContextGroundingIndex(**index_result)
                else:
                    ephemeral_index = index_result

                @durable_interrupt
                async def create_batch_transform():
                    return CreateBatchTransform(
                        name=f"task-{uuid.uuid4()}",
                        index_name=ephemeral_index.name,
                        index_id=ephemeral_index.id,
                        prompt=query,
                        output_columns=batch_transform_output_columns,
                        storage_bucket_folder_path_prefix=static_folder_path_prefix,
                        enable_web_search_grounding=static_web_search,
                        destination_path=destination_path,
                        is_ephemeral_index=True,
                    )

                await create_batch_transform()

            # create job attachment with output
            async def upload_result_attachment():
                uipath = UiPath()
                return await uipath.jobs.create_attachment_async(
                    name=destination_path,
                    source_path=destination_path,
                    job_key=UiPathConfig.job_key,
                )

            result_attachment_id = await upload_result_attachment()

            return {
                "ID": str(result_attachment_id),
                "FullName": destination_path,
                "MimeType": "text/csv",
            }

        result_attachment = await invoke_batch_transform(**kwargs)

        return {"result": result_attachment}

    # Import here to avoid circular dependency
    from uipath_langchain.agent.wrappers import get_job_attachment_wrapper

    job_attachment_wrapper = get_job_attachment_wrapper(output_type=output_model)

    tool = StructuredToolWithArgumentProperties(
        name=tool_name,
        description=resource.description,
        args_schema=input_model,
        coroutine=batch_transform_tool_fn,
        output_type=output_model,
        argument_properties=argument_properties,
        handle_tool_error=True,
        metadata={
            "tool_type": "context_grounding",
            "display_name": tool_name,
            "args_schema": input_model,
            "output_schema": output_model,
            "retrieval_mode": "BatchTransform",
            SUSPENDS_RUN: True,
            "output_columns": [
                {"name": col.name, "description": col.description}
                for col in batch_transform_output_columns
            ],
            "web_search_grounding": static_web_search,
            **({"static_query": static_query} if is_query_static else {}),
        },
    )
    tool.set_tool_wrappers(awrapper=job_attachment_wrapper)
    return tool
