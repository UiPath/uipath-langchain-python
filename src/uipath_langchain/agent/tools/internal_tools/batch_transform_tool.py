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
from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    AgentStartupError,
    AgentStartupErrorCode,
)
from uipath_langchain.agent.multimodal.utils import (
    base_mime_type,
    normalize_mime_type,
)
from uipath_langchain.agent.react.jsonschema_pydantic_converter import create_model
from uipath_langchain.agent.tools.internal_tools.schema_utils import (
    BATCH_TRANSFORM_OUTPUT_SCHEMA,
    add_query_field_to_schema,
)
from uipath_langchain.agent.tools.structured_tool_with_argument_properties import (
    StructuredToolWithArgumentProperties,
)
from uipath_langchain.agent.tools.utils import sanitize_tool_name

BATCH_TRANSFORM_FROM_ATTACHMENT_KILL_SWITCH = "DisableBatchTransformFromAttachment"

# Batch Transform from an attachment reads the file as delimited text (CSV).
# These files are known not to be: ECS cannot parse them, fails the task as a
# system error and the run ends with an Unknown "Batch transform '<id>' failed."
_NON_CSV_EXTENSIONS = frozenset(
    {
        "xlsx",
        "xlsm",
        "xlsb",
        "xls",
        "ods",
        "numbers",
        "docx",
        "doc",
        "odt",
        "pdf",
        "pptx",
        "ppt",
        "zip",
    }
)
_NON_CSV_MIME_PREFIXES = (
    "application/vnd.openxmlformats-officedocument.",
    "application/vnd.oasis.opendocument.",
    "application/vnd.ms-",
    "image/",
    "audio/",
    "video/",
)
_NON_CSV_MIME_TYPES = frozenset(
    {
        "application/pdf",
        "application/msword",
        "application/zip",
        "application/x-zip-compressed",
    }
)
# Windows labels .csv files with this type when Excel is installed, so it marks
# a non-CSV file only when the name says so (a .xls extension).
_AMBIGUOUS_EXCEL_MIME_TYPE = "application/vnd.ms-excel"


def _non_csv_attachment_error(attachment: Any) -> AgentRuntimeError | None:
    """A user error when the attachment is known not to be a CSV file, else None.

    The decision uses the file name's extension and the MIME type the upload
    declared (corrected from the extension). A text file, or one whose type is
    unknown, is left for the service to read.
    """
    file_name = str(getattr(attachment, "FullName", None) or "")
    declared_mime_type = str(getattr(attachment, "MimeType", None) or "")
    extension = file_name.rsplit(".", 1)[1].lower() if "." in file_name else ""
    mime_type = base_mime_type(normalize_mime_type(declared_mime_type, file_name))

    is_non_csv = extension in _NON_CSV_EXTENSIONS or (
        mime_type != _AMBIGUOUS_EXCEL_MIME_TYPE
        and (
            mime_type in _NON_CSV_MIME_TYPES
            or mime_type.startswith(_NON_CSV_MIME_PREFIXES)
        )
    )
    if not is_non_csv:
        return None

    subject = f"'{file_name}'" if file_name else "the attachment"
    kind = f" ({mime_type})" if mime_type else ""
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.FILE_ERROR,
        title="Batch Transform needs a CSV file",
        detail=(
            f"Batch Transform reads CSV files only, and {subject}{kind} is not "
            "a CSV file. Save the data as CSV (for an Excel workbook, save the "
            "sheet as 'CSV (Comma delimited)') and pass that file instead."
        ),
        category=UiPathErrorCategory.USER,
    )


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
        if not query:
            raise ValueError("Query is required for Batch Transform tool")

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
                # Reject a file ECS cannot parse before the run suspends, so
                # the failure is the user's input, not a failed task.
                non_csv_error = _non_csv_attachment_error(attachment)
                if non_csv_error is not None:
                    raise non_csv_error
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
