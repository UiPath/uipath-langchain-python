import base64
import dataclasses
import hashlib
import json
import logging
import mimetypes
import uuid
from collections.abc import Iterator
from typing import Any, cast

from jsonpath_ng.exceptions import JsonPathParserError  # type: ignore[import-untyped]
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AnyMessage,
    BaseMessage,
    ContentBlock,
    DataContentBlock,
    HumanMessage,
    SystemMessage,
)
from langchain_core.runnables.config import RunnableConfig, var_child_runnable_config
from langchain_core.tools import StructuredTool, ToolException
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from opentelemetry import trace as otel_trace
from uipath.agent.models.agent import (
    AgentInternalToolResourceConfig,
)
from uipath.core.tracing.span_utils import UiPathSpanUtils
from uipath.eval.mocks import mockable
from uipath.llm_client import UiPathAPIError, UiPathError
from uipath.llm_client.utils.exceptions import as_uipath_error
from uipath.platform import UiPath
from uipath.platform.errors import EnrichedException
from uipath.runtime.errors import UiPathErrorCategory
from uipath.tracing import (
    AttachmentDirection,
    AttachmentProvider,
    SpanAttachment,
)

from uipath_langchain._utils._attachments import (
    ATTACHMENT_ID_EXTRA,
    ATTACHMENT_MIME_TYPE_EXTRA,
    ATTACHMENT_NAME_EXTRA,
)
from uipath_langchain.agent.attachments.job_attachments import (
    raise_for_job_attachment_error,
)
from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    AgentStartupError,
    AgentStartupErrorCode,
)
from uipath_langchain.agent.exceptions.llm import (
    describe_attachment,
    raise_for_file_analysis_http_error,
    raise_for_llm_client_error,
)
from uipath_langchain.agent.multimodal import (
    FileInfo,
    accepts_only_pdf_documents,
    build_file_content_blocks_for,
    file_part_filename,
    is_pdf,
    normalize_mime_type,
)
from uipath_langchain.agent.multimodal.pdf_images import (
    PdfRenderBudget,
    PdfRenderingMode,
    render_pdf_images,
)
from uipath_langchain.agent.react.jsonschema_pydantic_converter import (
    create_model,
    create_output_model,
)
from uipath_langchain.agent.tools.internal_tools.pii_masker import (
    PiiMasker,
    _pii_file_type,
    masked_name_for,
)
from uipath_langchain.agent.tools.schema_editing import parse_jsonpath_segments
from uipath_langchain.agent.tools.structured_tool_with_argument_properties import (
    StructuredToolWithArgumentProperties,
)
from uipath_langchain.agent.tools.tool_node import RETURN_FILE_ERRORS_TO_MODEL
from uipath_langchain.agent.tools.utils import (
    config_without_streaming,
    sanitize_tool_name,
)
from uipath_langchain.chat.attachment_baggage import llm_call_attachment_ids
from uipath_langchain.chat.helpers import (
    append_content_blocks_to_message,
    extract_text_content,
)

logger = logging.getLogger("uipath")

# The Orchestrator attachment an image part's bytes came from, which the part cannot name.
_SENT_ATTACHMENT_ID_EXTRA = "uipath_sent_attachment_id"
_CONTENT_KEY_PREFIX = "sha256:"
# A TIFF is sent as one image part per page; the cap keeps the trace baggage header small.
_MAX_CONTENT_KEYED_PARTS = 10
_ORIGINAL_DETAIL_MODELS = ("gpt-5.4", "gpt-5.6-terra")
_PDF_MIME_TYPE = "application/pdf"

ANALYZE_FILES_SYSTEM_MESSAGE = (
    "Process the provided files to complete the given task. "
    "Analyze the files contents thoroughly to deliver an accurate response "
    "based on the extracted information."
)

# Langchain config metadata key carrying the JSON-serialized SpanAttachment list
# that should render on the llmCall span. The LLMOps callback in uipath-agents
# reads this and stamps it on the llmCall span as the ``attachments`` attribute.
LLM_CALL_ATTACHMENTS_METADATA_KEY = "uipath_llm_call_attachments"


def _is_analysis_task_configured(resource: AgentInternalToolResourceConfig) -> bool:
    for path in resource.argument_properties:
        try:
            if parse_jsonpath_segments(path) == ["analysisTask"]:
                return True
        except JsonPathParserError:
            continue
    return False


def _empty_analysis_task_error(resource: AgentInternalToolResourceConfig) -> Exception:
    """A tool error the LLM can correct, or a configuration error."""
    if not _is_analysis_task_configured(resource):
        return ToolException(
            "Argument 'analysisTask' is empty. Describe what to find or answer "
            "in the attached files, then call the tool again."
        )
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.INVALID_INPUT_ARGUMENT,
        title="Analysis task is empty",
        detail=(
            f"The analysis task configured for tool '{resource.name}' has no "
            "value. Set it in the tool settings, or give a value to the agent "
            "input it uses."
        ),
        category=UiPathErrorCategory.USER,
    )


def _original_attachment_id(file: FileInfo) -> str:
    """Return the id to use for the original file in trace attachments.

    Prefers the orchestrator attachment UUID when present; falls back to a
    UUID derived from the file URL for files that did not come from
    orchestrator (defensive, should not happen in production paths).
    """
    if file.attachment_id:
        return file.attachment_id
    return str(uuid.uuid5(uuid.NAMESPACE_URL, file.url))


def _masked_attachment_id(masked_url: str) -> str:
    """Derive a stable GUID from the masked URL for trace attachments.

    The LLMOps traces endpoint validates ``Attachment.Id`` as ``System.Guid``.
    Masked files aren't orchestrator-tracked, so we synthesize a deterministic
    UUID from the redacted blob URL to satisfy the schema while keeping the id
    stable across re-runs.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, masked_url))


def _set_span_attachments(
    span: otel_trace.Span, attachments: list[SpanAttachment]
) -> None:
    """Write a :class:`SpanAttachment` list as a JSON string on the given OTel span."""
    if not attachments or span is None or not span.is_recording():
        return
    try:
        span.set_attribute(
            "attachments",
            json.dumps([att.model_dump(by_alias=True) for att in attachments]),
        )
    except Exception:
        logger.exception("Failed to emit trace attachments")


def _llm_call_attachments_payload(files: list[FileInfo]) -> str | None:
    """Build the JSON attachments payload for the llmCall span.

    Each entry represents the file version actually sent to the model: the
    masked copy when PII masking ran (keyed by the orchestrator UUID from the
    re-upload when available, uuid5 fallback otherwise), else the original
    orchestrator attachment. Direction is ``IN`` because the file is an input
    to the LLM.
    """
    if not files:
        return None
    attachments: list[SpanAttachment] = []
    for file in files:
        if file.masked_attachment_url:
            att_id = file.masked_attachment_id or _masked_attachment_id(
                file.masked_attachment_url
            )
            name = masked_name_for(file.name)
        else:
            att_id = _original_attachment_id(file)
            name = file.name
        attachments.append(
            SpanAttachment(
                id=att_id,
                file_name=name,
                mime_type=_described_mime_type(file),
                provider=AttachmentProvider.ORCHESTRATOR,
                direction=AttachmentDirection.IN,
            )
        )
    return json.dumps([att.model_dump(by_alias=True) for att in attachments])


def _sent_mime_type(file: FileInfo) -> str:
    """The type ``file`` was sent to the model as, or would be by its name."""
    return file.sent_mime_type or normalize_mime_type(file.mime_type, file.name)


def _described_mime_type(file: FileInfo) -> str:
    """The type ``file`` is named by in spans and errors: a rendered PDF is still a PDF."""
    return _PDF_MIME_TYPE if file.rendered_pdf else _sent_mime_type(file)


def _llm_call_attachment_ids(
    files: list[FileInfo], message: BaseMessage
) -> dict[str, str]:
    """Map each file part of ``message`` to the Orchestrator attachment it was read from.

    A part sent with a ``filename`` is keyed by it. An image part (an image, a TIFF
    page) carries no filename, so it is keyed by ``sha256:`` and the hex digest of its
    bytes, which the guardrails service computes from the inline file it is handed;
    rendered PDF parts and the first :data:`_MAX_CONTENT_KEYED_PARTS` other image
    parts are listed.

    Covers the same file versions as :func:`_llm_call_attachments_payload`, but only
    ids Orchestrator can serve: a masked copy without a re-upload id, or a file that
    did not come from Orchestrator, is left out. So is a key two different attachments
    are sent with, which would link one of them to the other.
    """
    ids: dict[str, str] = {}
    ambiguous: set[str] = set()

    def add(key: str, att_id: str) -> None:
        if ids.setdefault(key, att_id) != att_id:
            ambiguous.add(key)

    for file in files:
        att_id, name = _sent_attachment(file)
        filename = file_part_filename(name, _sent_mime_type(file))
        if att_id and filename is not None:
            add(filename, att_id)
    other_keys: dict[str, None] = {}
    rendered_keys: set[str] = set()
    for key, att_id, rendered in _image_part_keys(message):
        add(key, att_id)
        if rendered:
            rendered_keys.add(key)
        else:
            other_keys[key] = None
    linked = {key: att_id for key, att_id in ids.items() if key not in ambiguous}
    content_keys = [
        key for key in other_keys if key in linked and key not in rendered_keys
    ]
    for key in content_keys[_MAX_CONTENT_KEYED_PARTS:]:
        del linked[key]
    return linked


def _sent_attachment(file: FileInfo) -> tuple[str | None, str]:
    """The Orchestrator id and name of the file version the model is sent."""
    if file.masked_attachment_url:
        return file.masked_attachment_id, masked_name_for(file.name)
    return file.attachment_id, file.name


def _image_part_keys(message: BaseMessage) -> Iterator[tuple[str, str, bool]]:
    if not isinstance(message.content, list):
        return
    for part in message.content:
        if not isinstance(part, dict) or part.get("type") not in {"image", "image_url"}:
            continue
        extras = part.get("extras")
        if not isinstance(extras, dict):
            continue
        att_id = extras.get(_SENT_ATTACHMENT_ID_EXTRA)
        rendered = extras.get(ATTACHMENT_MIME_TYPE_EXTRA) == _PDF_MIME_TYPE
        data = part.get("base64")
        if rendered and part.get("type") == "image_url":
            data = part["image_url"]["url"].partition(",")[2]
        if att_id and isinstance(data, str):
            digest = hashlib.sha256(base64.b64decode(data)).hexdigest()
            yield f"{_CONTENT_KEY_PREFIX}{digest}", att_id, rendered


def _config_with_llm_call_attachments(
    config: RunnableConfig | None, files: list[FileInfo]
) -> RunnableConfig | None:
    """Return a runnable config carrying the llmCall attachments payload.

    The LLMOps callback in ``uipath-agents`` reads the payload from
    ``metadata[LLM_CALL_ATTACHMENTS_METADATA_KEY]`` and stamps it as the
    ``attachments`` attribute on the llmCall span — so the file actually sent
    to the model (masked copy when PII masking ran, original otherwise)
    renders as a downloadable attachment on the LLM-call boundary in the
    trace UI, mirroring how the PII Masking span renders its files.
    """
    payload = _llm_call_attachments_payload(files)
    if not payload:
        return config
    new_config = cast(RunnableConfig, dict(config) if config else {})
    metadata = dict(new_config.get("metadata") or {})
    metadata[LLM_CALL_ATTACHMENTS_METADATA_KEY] = payload
    new_config["metadata"] = metadata
    return new_config


# Policy scope values that include files in PII detection. The analyze-files
# tool is a files-only flow, so masking runs only when files are in scope.
_PII_FILE_SCOPES = frozenset({"Both", "Files"})


def _is_pii_scope_for_files(policy: dict[str, Any] | None) -> bool:
    """Return True when the policy's ``pii-detection-scope`` covers files."""
    if not policy:
        return False
    return policy.get("data", {}).get("pii-detection-scope") in _PII_FILE_SCOPES


def _emit_pii_masking_attachments(span: otel_trace.Span, files: list[FileInfo]) -> None:
    """Emit originals (IN) and masked copies (OUT) on the given PII Masking span.

    Originals are keyed by the orchestrator attachment UUID; masked copies are
    keyed by the real orchestrator UUID from the re-upload when available, or
    a uuid5 derived from the redacted URL as a fallback.
    """
    if not files:
        return
    attachments: list[SpanAttachment] = []
    input_files: list[dict[str, Any]] = []
    output_files: list[dict[str, Any]] = []

    for file in files:
        original_id = _original_attachment_id(file)
        mime_type = _declared_or_guessed_mime_type(file)
        attachments.append(
            SpanAttachment(
                id=original_id,
                file_name=file.name,
                mime_type=mime_type,
                provider=AttachmentProvider.ORCHESTRATOR,
                direction=AttachmentDirection.IN,
            )
        )
        input_files.append(
            {"id": original_id, "fileName": file.name, "mimeType": mime_type}
        )

        if file.masked_attachment_url:
            # Prefer the real orchestrator UUID from the re-upload so the UI
            # can download the file; fall back to the synthesized uuid5.
            masked_id = file.masked_attachment_id or _masked_attachment_id(
                file.masked_attachment_url
            )
            masked_name = masked_name_for(file.name)
            attachments.append(
                SpanAttachment(
                    id=masked_id,
                    file_name=masked_name,
                    mime_type=mime_type,
                    provider=AttachmentProvider.ORCHESTRATOR,
                    direction=AttachmentDirection.OUT,
                )
            )
            output_files.append(
                {"id": masked_id, "fileName": masked_name, "mimeType": mime_type}
            )

    _set_span_attachments(span, attachments)

    if span is not None and span.is_recording():
        try:
            input_payload = json.dumps({"files": input_files})
            output_payload = json.dumps({"files": output_files})
            span.set_attribute("input", input_payload)
            span.set_attribute("input.value", input_payload)
            span.set_attribute("input.mime_type", "application/json")
            span.set_attribute("output", output_payload)
            span.set_attribute("output.value", output_payload)
            span.set_attribute("output.mime_type", "application/json")
        except Exception:
            logger.exception("Failed to set PII Masking input/output attributes")


def _tool_result(analysis: str) -> dict[str, str]:
    """Build the tool result, carrying the answer under both of its keys.

    ``analysis`` is the field the tool's output schema declares, so it is the one tool
    guardrail rules select. ``analysisResult`` is the key the tool returned before, kept
    so anything that reads it keeps working.
    """
    return {"analysis": analysis, "analysisResult": analysis}


def create_analyze_file_tool(
    resource: AgentInternalToolResourceConfig, llm: BaseChatModel
) -> StructuredTool:
    # Import here to avoid circular dependency
    from uipath_langchain.agent.wrappers import get_job_attachment_wrapper

    tool_name = sanitize_tool_name(resource.name)
    input_model = create_model(resource.input_schema)
    output_model = create_output_model(resource.output_schema, resource.name)

    # Explicitly disable streaming - for conversational, no streaming is needed as this
    # internal tool-call does not produce streamed conversation events.
    non_streaming_llm = llm.model_copy(update={"disable_streaming": True})
    pdf_only_documents = accepts_only_pdf_documents(llm)
    properties = resource.properties
    pdf_rendering_mode = getattr(properties, "pdf_rendering_mode", None)
    if pdf_rendering_mode is None:
        pdf_rendering_mode = (properties.model_extra or {}).get("pdfRenderingMode")
    if pdf_rendering_mode not in (None, "native", "pages", "strips"):
        raise AgentStartupError(
            code=AgentStartupErrorCode.INVALID_TOOL_CONFIG,
            title="Invalid Analyze Files PDF rendering mode",
            detail=(
                f"Analyze Files tool '{resource.name}' has an unknown pdfRenderingMode "
                f"{pdf_rendering_mode!r}. Use one of: 'native', 'pages', 'strips'."
            ),
            category=UiPathErrorCategory.USER,
        )
    rendering_mode = (
        cast(PdfRenderingMode, pdf_rendering_mode)
        if pdf_rendering_mode in ("pages", "strips")
        else None
    )
    original_detail = (
        isinstance(llm, (AzureChatOpenAI, ChatOpenAI))
        and llm.use_responses_api is True
        and any(
            llm.model_name == name or (llm.model_name or "").startswith(f"{name}-")
            for name in _ORIGINAL_DETAIL_MODELS
        )
    )

    @mockable(
        name=resource.name,
        description=resource.description,
        input_schema=input_model.model_json_schema(),
        output_schema=output_model.model_json_schema(),
    )
    async def tool_fn(**kwargs: Any):
        if "attachments" not in kwargs:
            raise ValueError("Argument 'attachments' is not available")

        analysis_task = kwargs.get("analysisTask")
        if not isinstance(analysis_task, str) or not analysis_task.strip():
            raise _empty_analysis_task_error(resource)

        attachments = kwargs["attachments"]

        files = await _resolve_job_attachment_arguments(attachments)
        if not files:
            return _tool_result("No attachments provided to analyze.")

        client: UiPath | None = None
        policy: dict[str, Any] | None = None
        try:
            client = UiPath()
            policy = await client.automation_ops.get_deployed_policy_async()
        except Exception:
            logger.exception("Failed to fetch deployed policy")

        masker: PiiMasker | None = None
        if (
            client is not None
            and PiiMasker.is_policy_enabled(policy)
            and _is_pii_scope_for_files(policy)
        ):
            # Reconcile OTel current span with the LangChain/LangGraph external
            # span provider so the new span is parented under the active tool
            # call span and shares its trace id.
            parent_ctx = UiPathSpanUtils.get_parent_context()
            tracer = otel_trace.get_tracer(__name__)
            with tracer.start_as_current_span(
                "PII Masking", context=parent_ctx
            ) as pii_span:
                # Required for the LLMOps exporter's span filter to keep this span.
                pii_span.set_attribute("uipath.custom_instrumentation", True)
                pii_span.set_attribute("span_type", "piiMasking")
                pii_span.set_attribute("type", "piiMasking")
                masker = PiiMasker(client, policy)
                try:
                    analysis_task, files = await masker.apply(analysis_task, files)
                    _emit_pii_masking_attachments(pii_span, files)
                    files = [
                        dataclasses.replace(f, mime_type=_masked_mime_type(f))
                        for f in files
                    ]
                except AgentRuntimeError as exc:
                    pii_span.record_exception(exc)
                    raise
                except Exception as exc:
                    pii_span.record_exception(exc)
                    raise AgentRuntimeError(
                        code=AgentRuntimeErrorCode.UNEXPECTED_ERROR,
                        title="PII masking failed",
                        detail=f"PII detection raised: {exc!r}",
                        category=UiPathErrorCategory.SYSTEM,
                    ) from exc

        human_message_with_files = await add_files_to_message(
            HumanMessage(content=analysis_task),
            files,
            pdf_only_documents=pdf_only_documents,
            content_typing=masker is None,
            pdf_rendering_mode=rendering_mode,
            original_detail=original_detail,
        )

        messages: list[AnyMessage] = [
            SystemMessage(content=ANALYZE_FILES_SYSTEM_MESSAGE),
            cast(AnyMessage, human_message_with_files),
        ]
        config = var_child_runnable_config.get(None)
        config = config_without_streaming(config)
        config = _config_with_llm_call_attachments(config, files)
        # Described by the type the file is sent as (a rendered PDF is still a PDF),
        # not the one it was declared as.
        described_types = [_described_mime_type(f) for f in files]
        attachment_names = [
            describe_attachment(f.name, mime_type)
            for f, mime_type in zip(files, described_types, strict=True)
        ]
        # Advice follows what was sent: a PDF sent as page images was not sent as a PDF.
        all_pdf = bool(files) and all(is_pdf(_sent_mime_type(f)) for f in files)
        rendered_pdf = bool(files) and all(f.rendered_pdf for f in files)
        try:
            with llm_call_attachment_ids(
                _llm_call_attachment_ids(files, human_message_with_files)
            ):
                result = await non_streaming_llm.ainvoke(messages, config=config)
        except UiPathAPIError as exc:
            raise_for_file_analysis_http_error(
                exc, attachment_names, all_pdf=all_pdf, rendered_pdf=rendered_pdf
            )
        except UiPathError as exc:
            raise_for_llm_client_error(exc, attachment_names, rendered_pdf=rendered_pdf)
            raise
        except Exception as exc:
            # legacy clients surface raw provider SDK exceptions.
            uipath_error = as_uipath_error(exc)
            if isinstance(uipath_error, UiPathAPIError):
                raise_for_file_analysis_http_error(
                    uipath_error,
                    attachment_names,
                    all_pdf=all_pdf,
                    rendered_pdf=rendered_pdf,
                )
            raise

        del messages, human_message_with_files, files

        analysis_result = extract_text_content(result)

        if masker is not None:
            try:
                analysis_result = masker.rehydrate(analysis_result)
            except Exception as exc:
                raise AgentRuntimeError(
                    code=AgentRuntimeErrorCode.UNEXPECTED_ERROR,
                    title="PII rehydration failed",
                    detail=f"Failed to rehydrate LLM response: {exc!r}",
                    category=UiPathErrorCategory.SYSTEM,
                ) from exc

        return _tool_result(analysis_result)

    job_attachment_wrapper = get_job_attachment_wrapper(output_type=output_model)

    tool = StructuredToolWithArgumentProperties(
        name=tool_name,
        description=resource.description,
        args_schema=input_model,
        coroutine=tool_fn,
        output_type=output_model,
        argument_properties=resource.argument_properties,
        handle_tool_error=True,
        metadata={
            "tool_type": resource.type.lower(),
            "display_name": tool_name,
            RETURN_FILE_ERRORS_TO_MODEL: True,
            "args_schema": input_model,
            "output_schema": output_model,
        },
    )
    tool.set_tool_wrappers(awrapper=job_attachment_wrapper)
    return tool


def _attachment_field(attachment: Any, name: str) -> Any:
    """Read an attachment field by its canonical name (``ID``/``FullName``/``MimeType``).

    Supports both mapping-shaped attachments (plain dicts with those keys, as
    produced by ``model_dump`` on the generated input model) and attribute-shaped
    objects (the coerced input-model instances the analyze-files tool receives, or
    a ``SimpleNamespace``). This lets the analyze-files tool and the memory
    file-key recall path share one resolver.
    """
    if isinstance(attachment, dict):
        return attachment.get(name)
    return getattr(attachment, name, None)


async def resolve_attachments_to_file_infos(
    attachments: list[Any],
) -> list[FileInfo]:
    """Resolve job attachments to FileInfo objects.

    Args:
        attachments: List of job attachments, each either a mapping with
            ``ID``/``FullName``/``MimeType`` keys or an object exposing those as
            attributes.

    Returns:
        List of FileInfo objects with blob URIs for each attachment
    """
    client: UiPath | None = None
    file_infos: list[FileInfo] = []

    for attachment in attachments:
        # Access using the Pydantic field aliases (ID, FullName, MimeType) that
        # are dynamically created from the JSON schema, or the equivalent dict keys.
        attachment_id_value = _attachment_field(attachment, "ID")
        if attachment_id_value is None:
            continue
        # Construct the platform client only once a resolvable attachment exists —
        # memory recall may call this per field, often with nothing to resolve.
        client = client or UiPath()
        attachment_name = _attachment_field(attachment, "FullName") or "<unknown>"

        try:
            attachment_id = uuid.UUID(attachment_id_value)
        except (ValueError, TypeError) as e:
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.INVALID_ATTACHMENT_ID,
                title="Invalid attachment id",
                detail=(
                    f"Attachment id {attachment_id_value!r} ('{attachment_name}') is not a valid UUID"
                ),
                category=UiPathErrorCategory.SYSTEM,
            ) from e
        try:
            blob_info = await client.attachments.get_blob_file_access_uri_async(
                key=attachment_id
            )
        except EnrichedException as e:
            raise_for_job_attachment_error(
                e,
                title="Failed to resolve job attachment",
                attachment_name=attachment_name,
                attachment_id=attachment_id,
            )
            raise

        input_mime_type = _attachment_field(attachment, "MimeType")
        mime_type = input_mime_type or _guessed_mime_type(blob_info.name)

        file_info = FileInfo(
            url=blob_info.uri,
            name=blob_info.name,
            mime_type=mime_type,
            attachment_id=str(attachment_id),
            headers=blob_info.headers,
        )
        file_infos.append(file_info)

    return file_infos


def _guessed_mime_type(name: str) -> str:
    """The type of a file declared without one, from its name.

    Empty when the guess is the type :func:`normalize_mime_type` gives the
    extension anyway, so the file stays unlabeled and its content can still
    name its type (a PDF that kept its source name ``Budget.docx``).
    """
    guessed = mimetypes.guess_type(name)[0] or ""
    by_extension = normalize_mime_type("", name)
    if by_extension and normalize_mime_type(guessed, name) == by_extension:
        return ""
    return guessed


def _declared_or_guessed_mime_type(file: FileInfo) -> str:
    return file.mime_type or (mimetypes.guess_type(file.name)[0] or "")


# The PII detection service's closed set of ``fileType`` values.
_PII_FILE_TYPE_MIME_TYPES = {
    "pdf": "application/pdf",
    "gif": "image/gif",
    "jpe": "image/jpeg",
    "jpeg": "image/jpeg",
    "jpg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
}


def _masked_mime_type(file: FileInfo) -> str:
    """The type a masked file is sent to the model as: the one PII detection scanned.

    Read from the ``fileType`` the masker sent for ``file`` (its original name and
    declared type), so the model is never sent another kind of file than the one the
    scanner was told. A ``fileType`` outside the service's set, which it rejects,
    falls back to the declared or guessed type reconciled with the extension.
    """
    scanned = _PII_FILE_TYPE_MIME_TYPES.get(_pii_file_type(file))
    return scanned or normalize_mime_type(
        _declared_or_guessed_mime_type(file), file.name
    )


async def _resolve_job_attachment_arguments(
    attachments: list[Any],
) -> list[FileInfo]:
    """Backwards-compatible wrapper around :func:`resolve_attachments_to_file_infos`."""
    return await resolve_attachments_to_file_infos(attachments)


async def add_files_to_message(
    message: BaseMessage,
    files: list[FileInfo],
    *,
    pdf_only_documents: bool = False,
    content_typing: bool = True,
    pdf_rendering_mode: PdfRenderingMode | None = None,
    original_detail: bool = False,
) -> BaseMessage:
    """Add file attachments to a message.

    Args:
        message: The message to add files to (any BaseMessage subclass)
        files: List of file attachments to add
        pdf_only_documents: The model accepts base64 documents only as PDF, so
            other files are sent as text documents (see
            :func:`build_file_content_blocks_for`).
        content_typing: Type a file declared with no useful type, or an image
            declared as another image type, by its content. Off after PII
            masking, which typed it by declared type and name (see
            :func:`build_file_content_blocks_for`).
        pdf_rendering_mode: Optional layout for rendering PDF attachments.
        original_detail: Request original detail for rendered OpenAI images.

    Returns:
        New message of the same type with file content blocks appended. An image
        part names, in its extras, the Orchestrator attachment its bytes came from.
        Each file's ``sent_mime_type`` is set to the type it is sent as.
    """
    if not files:
        return message

    file_content_blocks: list[ContentBlock] = []
    budget = PdfRenderBudget() if pdf_rendering_mode is not None else None
    for file in files:
        # Prefer the redacted URL + pii_masked_ name for LLM content when PII masking ran.
        llm_file = (
            FileInfo(
                url=file.masked_attachment_url,
                name=masked_name_for(file.name),
                mime_type=file.mime_type,
            )
            if file.masked_attachment_url
            else file
        )
        blocks = await build_file_content_blocks_for(
            llm_file,
            pdf_only_documents=pdf_only_documents,
            content_typing=content_typing,
        )
        file.sent_mime_type = llm_file.sent_mime_type
        file.rendered_pdf = False
        sent_id, sent_name = _sent_attachment(file)
        if (
            budget is not None
            and pdf_rendering_mode is not None
            and is_pdf(_sent_mime_type(file))
        ):
            pdf_data = cast(str, blocks[0].get("base64"))
            tags = {ATTACHMENT_MIME_TYPE_EXTRA: _PDF_MIME_TYPE}
            if sent_id:
                tags.update(
                    {
                        _SENT_ATTACHMENT_ID_EXTRA: sent_id,
                        ATTACHMENT_ID_EXTRA: sent_id,
                        ATTACHMENT_NAME_EXTRA: sent_name,
                    }
                )
            file_content_blocks.extend(
                await render_pdf_images(
                    pdf_data,
                    sent_name,
                    pdf_rendering_mode,
                    budget,
                    tags=tags,
                    original_detail=original_detail,
                )
            )
            file.sent_mime_type = "image/jpeg"
            file.rendered_pdf = True
            continue
        if sent_id:
            _tag_sent_images(blocks, sent_id)
        file_content_blocks.extend(cast(list[ContentBlock], blocks))
    return append_content_blocks_to_message(message, file_content_blocks)


def _tag_sent_images(blocks: list[DataContentBlock], sent_id: str) -> None:
    """Name, in each image part's extras, the Orchestrator attachment its bytes came from."""
    for block in blocks:
        if block.get("type") == "image":
            extras = cast(dict[str, Any], block).setdefault("extras", {})
            extras[_SENT_ATTACHMENT_ID_EXTRA] = sent_id
