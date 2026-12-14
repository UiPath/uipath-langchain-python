"""Job attachment utilities shared by agent implementations."""

import copy
import hashlib
import json
import logging
import uuid
from enum import Enum
from typing import Any, Iterable, Iterator, Mapping, NamedTuple, Sequence

from jsonpath_ng import parse  # type: ignore[import-untyped]
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel, ValidationError
from uipath.platform import UiPath
from uipath.platform.attachments import Attachment
from uipath.platform.common import UiPathConfig
from uipath.platform.errors import (
    BaseUrlMissingError,
    EnrichedException,
    SecretMissingError,
)
from uipath.platform.guardrails import (
    GuardrailAttachment,
    iter_attachment_mentions,
    mention_id,
    referenced_attachments,
    to_references,
)
from uipath.platform.guardrails.attachments import MAX_ATTACHMENTS
from uipath.runtime.errors import UiPathErrorCategory

from ..exceptions import AgentRuntimeError, AgentRuntimeErrorCode, raise_for_enriched
from .mime_types import guess_mime_type, with_guardrail_mime_type
from .pydantic_json import extract_values_by_paths, get_json_paths_by_type

logger = logging.getLogger(__name__)

_JOB_ATTACHMENT_ERRORS: dict[
    tuple[int, str | None], tuple[str, UiPathErrorCategory]
] = {
    (404, None): (
        "Attachment '{attachment_name}' ({attachment_id}) was not found.",
        UiPathErrorCategory.SYSTEM,
    ),
    (403, "1108"): (
        "You don't have permissions to access attachment "
        "'{attachment_name}' ({attachment_id}).",
        UiPathErrorCategory.DEPLOYMENT,
    ),
}


def raise_for_job_attachment_error(
    e: EnrichedException,
    *,
    title: str,
    attachment_name: str | None,
    attachment_id: uuid.UUID,
) -> None:
    """Raise a structured error for known job attachment failures."""
    raise_for_enriched(
        e,
        _JOB_ATTACHMENT_ERRORS,
        title=title,
        attachment_name=attachment_name or "<unknown>",
        attachment_id=str(attachment_id),
    )


class JobAttachmentSource(str, Enum):
    """Where the data given to :func:`get_job_attachments` comes from."""

    TOOL_OUTPUT = "tool_output"
    """A tool's arguments or result: an invalid attachment is a System failure."""

    AGENT_INPUT = "agent_input"
    """The run's input, as its caller gave it: an attachment id that is not a UUID
    is the caller's mistake, a User failure."""


class _SourceWording(NamedTuple):
    subject: str
    origin: str
    invalid_id_category: UiPathErrorCategory


_SOURCE_WORDING: dict[JobAttachmentSource, _SourceWording] = {
    JobAttachmentSource.TOOL_OUTPUT: _SourceWording(
        "A tool returned", "the tool's output", UiPathErrorCategory.SYSTEM
    ),
    JobAttachmentSource.AGENT_INPUT: _SourceWording(
        "The agent input has", "the agent input", UiPathErrorCategory.USER
    ),
}


def get_job_attachments(
    schema: type[BaseModel],
    data: dict[str, Any] | BaseModel,
    *,
    source: JobAttachmentSource = JobAttachmentSource.TOOL_OUTPUT,
) -> list[Attachment]:
    """Extract job attachments from data based on schema and convert to Attachment objects.

    Args:
        schema: The Pydantic model class defining the data structure
        data: The data object (dict or Pydantic model) to extract attachments from
        source: Where ``data`` comes from. It sets the wording of the error and
            the category of an invalid attachment id.

    Returns:
        List of Attachment objects.

    Raises:
        AgentRuntimeError: If an attachment fails validation. An id that is not a
            valid UUID is INVALID_ATTACHMENT_ID: SYSTEM in a tool's output, USER in
            the agent input. Any other invalid shape is a SYSTEM
            OUTPUT_VALIDATION_ERROR. Invalid data is never silently skipped.
    """
    wording = _SOURCE_WORDING[source]
    job_attachment_paths = get_job_attachment_paths(schema)
    job_attachments = extract_values_by_paths(data, job_attachment_paths)

    result = []
    for att in job_attachments:
        if not att:
            continue
        # Tool arguments are coerced into a generated input model, so an
        # extracted attachment (and its nested fields, e.g. Metadata) may be a
        # Pydantic model instance rather than plain data. model_validate with
        # from_attributes does not recursively coerce nested models to dicts, so
        # a valid Metadata map arriving as a sub-model would be rejected as "not
        # a dictionary". Materialize the model to plain data first.
        if isinstance(att, BaseModel):
            att = att.model_dump(by_alias=True)
        try:
            attachment = Attachment.model_validate(att, from_attributes=True)
        except ValidationError as e:
            id_error = _attachment_id_uuid_error(e)
            if id_error:
                raise AgentRuntimeError(
                    code=AgentRuntimeErrorCode.INVALID_ATTACHMENT_ID,
                    title="Invalid attachment id",
                    detail=(
                        f"{wording.subject} a job attachment with id "
                        f"{id_error.get('input')!r}, which is not a valid UUID. The "
                        f"agent cannot proceed with an invalid attachment."
                    ),
                    category=wording.invalid_id_category,
                ) from e
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.OUTPUT_VALIDATION_ERROR,
                title="Invalid job attachment",
                detail=(
                    f"{wording.subject} a job attachment that does not match the "
                    f"expected shape — {_describe_validation_errors(e)}. "
                    f"Verify {wording.origin} provides valid attachment fields; the "
                    f"agent cannot proceed with an invalid attachment."
                ),
                category=UiPathErrorCategory.SYSTEM,
            ) from e
        result.append(attachment)

    return result


def _attachment_id_uuid_error(exc: ValidationError) -> Any | None:
    id_field = Attachment.model_fields["id"]
    id_field_names = ("id", id_field.validation_alias, id_field.alias)
    for err in exc.errors():
        if err.get("type") not in ("uuid_parsing", "uuid_type"):
            continue
        if any(
            err.get("loc") == (name,)
            for name in id_field_names
            if isinstance(name, str)
        ):
            return err
    return None


def _describe_validation_errors(exc: ValidationError) -> str:
    """Render a pydantic ValidationError as a short, human-readable field list.

    Reports each failing field path and reason (e.g. ``'MimeType': Field required``)
    without echoing the offending input values, so the message is actionable and
    safe to surface.
    """
    issues = []
    for err in exc.errors():
        field = ".".join(str(part) for part in err.get("loc", ())) or "attachment"
        issues.append(f"'{field}': {err.get('msg', 'invalid value')}")
    return "; ".join(issues)


def get_job_attachment_paths(model: type[BaseModel]) -> list[str]:
    """Get JSONPath expressions for all job attachment fields in a Pydantic model.

    Args:
        model: The Pydantic model class to analyze

    Returns:
        List of JSONPath expressions pointing to job attachment fields
    """
    return get_json_paths_by_type(model, "__Job_attachment")


def replace_job_attachment_ids(
    json_paths: list[str],
    tool_args: dict[str, Any],
    state: dict[str, Attachment],
    errors: list[str],
) -> dict[str, Any]:
    """Replace job attachment IDs in tool_args with full attachment objects from state.

    For each JSON path, this function finds matching objects in tool_args and
    replaces them with corresponding attachment objects from state. The matching
    is done by looking up the object's 'ID' field in the state dictionary.

    If an ID is not a valid UUID or is not present in state, an error message
    is added to the errors list.

    Args:
        json_paths: List of JSONPath expressions (e.g., ["$.attachment", "$.attachments[*]"])
        tool_args: The dictionary containing tool arguments to modify
        state: Dictionary mapping attachment UUID strings to Attachment objects
        errors: List to collect error messages for invalid or missing IDs

    Returns:
        Modified copy of tool_args with attachment IDs replaced by full objects

    Example:
        >>> state = {
        ...     "123e4567-e89b-12d3-a456-426614174000": Attachment(id="123e4567-e89b-12d3-a456-426614174000", name="file1.pdf"),
        ...     "223e4567-e89b-12d3-a456-426614174001": Attachment(id="223e4567-e89b-12d3-a456-426614174001", name="file2.pdf")
        ... }
        >>> tool_args = {
        ...     "attachment": {"ID": "123"},
        ...     "other_field": "value"
        ... }
        >>> paths = ['$.attachment']
        >>> errors = []
        >>> replace_job_attachment_ids(paths, tool_args, state, errors)
        {'attachment': {'ID': '123', 'name': 'file1.pdf', ...}, 'other_field': 'value'}
    """
    result = copy.deepcopy(tool_args)

    for json_path in json_paths:
        expr = parse(json_path)
        matches = expr.find(result)

        for match in matches:
            current_value = match.value

            if isinstance(current_value, dict) and "ID" in current_value:
                attachment_id_str = str(current_value["ID"])

                try:
                    uuid.UUID(attachment_id_str)
                except (ValueError, AttributeError):
                    errors.append(
                        _create_job_attachment_error_message(attachment_id_str)
                    )
                    continue

                if attachment_id_str in state:
                    replacement_value = state[attachment_id_str]
                    match.full_path.update(
                        result, replacement_value.model_dump(by_alias=True, mode="json")
                    )
                else:
                    errors.append(
                        _create_job_attachment_error_message(attachment_id_str)
                    )

    return result


def parse_tool_content(content: Any) -> Any:
    """A tool result's content, decoded from JSON when it is a JSON string."""
    if not content or not isinstance(content, str):
        return content
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return content


async def lookup_attachment(attachment_id: uuid.UUID) -> Attachment | None:
    """The attachment Orchestrator holds under ``attachment_id``, or None.

    None also when there is no Orchestrator to ask, as in a local run without
    credentials.
    """
    try:
        info = await UiPath().attachments.get_blob_file_access_uri_async(
            key=attachment_id, folder_key=UiPathConfig.folder_key
        )
    except (BaseUrlMissingError, SecretMissingError):
        return None
    except EnrichedException as e:
        if e.status_code in (400, 403, 404):
            return None
        raise
    return Attachment(
        id=attachment_id, full_name=info.name, mime_type=guess_mime_type(info.name)
    )


class AttachmentResolution(NamedTuple):
    """Tool arguments with every attachment reference replaced by its attachment."""

    args: dict[str, Any]
    found: dict[str, Attachment]
    """Attachments the run did not know yet, keyed by id, found in Orchestrator."""

    errors: list[str]


async def resolve_attachment_references(
    json_paths: list[str],
    tool_args: dict[str, Any],
    known: dict[str, Attachment],
    *,
    lookup_unknown: bool,
) -> AttachmentResolution:
    """Replace each attachment reference in ``tool_args`` with the attachment it names.

    A reference resolves against ``known``, the attachments this run has already
    seen. With ``lookup_unknown``, any other id is looked up in Orchestrator, which
    is how a file another job or project produced becomes usable. An id that is not
    resolved, or is not a UUID, is an error.
    """
    result = copy.deepcopy(tool_args)
    found: dict[str, Attachment] = {}
    errors: list[str] = []
    for json_path in json_paths:
        for match in parse(json_path).find(result):
            value = match.value
            if not isinstance(value, dict) or "ID" not in value:
                continue
            raw_id = str(value["ID"])
            try:
                key = uuid.UUID(raw_id)
            except (ValueError, AttributeError):
                errors.append(_create_job_attachment_error_message(raw_id))
                continue
            attachment = known.get(raw_id) or found.get(raw_id)
            if attachment is None and lookup_unknown:
                attachment = await lookup_attachment(key)
                if attachment is not None:
                    found[raw_id] = attachment
            if attachment is None:
                errors.append(_create_job_attachment_error_message(raw_id))
                continue
            match.full_path.update(
                result, attachment.model_dump(by_alias=True, mode="json")
            )
    return AttachmentResolution(result, found, errors)


def _create_job_attachment_error_message(attachment_id_str: str) -> str:
    return (
        f"Could not find JobAttachment with ID='{attachment_id_str}'. "
        f"Try invoking the tool again and please make sure that you pass "
        f"valid JobAttachment IDs associated with existing JobAttachments in the current context."
    )


def parse_attachments_from_conversation_messages(
    messages: Sequence[BaseMessage],
) -> dict[str, Attachment]:
    """Parse attachments from HumanMessage additional_kwargs.

    Extracts attachment information from HumanMessages where additional_kwargs
    contains an 'attachments' list with attachment details.

    Args:
        messages: Sequence of messages to parse

    Returns:
        Dictionary mapping attachment ID to Attachment objects
    """
    attachments: dict[str, Attachment] = {}

    for message in messages:
        if not isinstance(message, HumanMessage):
            continue

        kwargs = getattr(message, "additional_kwargs", None)
        if not kwargs:
            continue

        # Handle attachments list in additional_kwargs
        attachment_list = kwargs.get("attachments", [])
        for att in attachment_list:
            id = att.get("id")
            full_name = att.get("full_name")
            mime_type = att.get("mime_type")

            if id and full_name:
                attachments[str(id)] = Attachment(
                    id=id,
                    full_name=full_name,
                    mime_type=mime_type,
                )

    return attachments


def unsent_attachments(
    registry: Mapping[str, Attachment], files_sent: Any, check: str
) -> dict[str, Attachment]:
    """The held attachments ``check`` has not sent yet, in the registry's order.

    ``files_sent`` is the run's record of the attachment ids each LLM input check
    sent, by check. On any error, all of them.
    """
    try:
        sent = {str(key).lower() for key in (files_sent or {}).get(check) or ()}
        return {key: a for key, a in registry.items() if key.lower() not in sent}
    except Exception:
        logger.warning(
            "Could not read the files the LLM input check sent; it sends every "
            "file the run holds.",
            exc_info=True,
        )
        return dict(registry)


def merge_files_sent(
    left: Mapping[str, Any] | None, right: Mapping[str, Any] | None
) -> dict[str, list[str]]:
    """The union, per check, of the attachment ids the LLM input checks sent."""
    merged = dict(left or {})
    for check, ids in (right or {}).items():
        earlier = merged.get(check)
        known = earlier if isinstance(earlier, list) else []
        merged[check] = list(dict.fromkeys([*known, *ids]))
    return merged


# Fallback for an Agents backend that does not return inspectedAttachmentIds yet (before
# UiPath/Agents#7413): its validate API answers PASSED when it skipped the check, or read
# none or only some of the files it was sent, and says so only in the details text. Remove
# the markers once every supported backend sends the field. The wording is the Agents
# backend's, in UiPath/Agents
# backend/Execution.Shared/Guardrails: Attachments/GuardrailUninspectedFiles.cs
# (NotEvaluatedDetails, AppendUninspected) and Models/GuardrailValidationModels.cs
# (SkippedByPolicyDetails).
_UNREAD_FILES_MARKERS = (
    "Not evaluated: ",
    "Not inspected: ",
    "Skipped: this guardrail is disabled by ",
)


def files_read(
    result: Any, sent: Sequence[GuardrailAttachment]
) -> list[GuardrailAttachment]:
    """The sent files a verdict shows the guardrail service read.

    An empty list when it could not complete the check (``error_type``) or says it
    read no file (``not_evaluated_reason``). Otherwise the files it names as inspected
    when it lists them (``inspected_attachment_ids``); with a service that does not, all
    of them unless its reason says it skipped the check or left a file unread.
    """
    if getattr(result, "error_type", None) is not None:
        return []
    if getattr(result, "not_evaluated_reason", None):
        return []
    inspected = getattr(result, "inspected_attachment_ids", None)
    if inspected is not None:
        read = {str(attachment_id).lower() for attachment_id in inspected}
        return [a for a in sent if a.id.lower() in read]
    reason = getattr(result, "reason", None) or ""
    if any(marker in reason for marker in _UNREAD_FILES_MARKERS):
        return []
    return list(sent)


def files_sent_key(check: str, guardrail: Any) -> str:
    """The record key of an LLM input check: its name and a digest of what it evaluates.

    A guardrail evaluated with other settings under the same name starts a new record.
    """
    parameters = [
        p.model_dump(by_alias=True, mode="json")
        for p in getattr(guardrail, "validator_parameters", None) or []
    ]
    settings = {
        "validator": getattr(guardrail, "validator_type", None),
        "byo": getattr(guardrail, "byo_validator_name", None),
        "parameters": sorted(parameters, key=lambda p: str(p.get("id"))),
    }
    encoded = json.dumps(settings, sort_keys=True, default=str).encode()
    return f"{check}_{hashlib.sha256(encoded).hexdigest()[:12]}"


def guardrail_references(*groups: Iterable[Any]) -> list[GuardrailAttachment]:
    """References for a guardrail to inspect, at most ``MAX_ATTACHMENTS``.

    The one ordering rule for every check. Candidates (``Attachment`` objects,
    attachment mentions or references) are read in order and the first valid one
    of each id describes the file, so a later group never relabels it; within one
    group a description with a type replaces an earlier one without. Files with
    their own type come first; files given a fallback type
    (:func:`with_guardrail_mime_type`) come after all of them, so a file this
    fallback makes visible never takes the place of a typed one. Each group keeps
    its order.
    """
    owner: dict[str, tuple[int, bool]] = {}
    declared: list[GuardrailAttachment] = []
    fallback: list[GuardrailAttachment] = []
    for group, items in enumerate(groups):
        for item in items:
            candidate = _as_candidate(item)
            typed = with_guardrail_mime_type(candidate)
            for reference in to_references([typed]):
                _place(
                    reference, (group, typed is candidate), owner, declared, fallback
                )
    return _limited([*declared, *fallback])


def _as_candidate(item: Any) -> Any:
    if isinstance(item, GuardrailAttachment):
        return {"ID": item.id, "FullName": item.file_name, "MimeType": item.mime_type}
    return item


def _place(
    reference: GuardrailAttachment,
    place: tuple[int, bool],
    owner: dict[str, tuple[int, bool]],
    declared: list[GuardrailAttachment],
    fallback: list[GuardrailAttachment],
) -> None:
    """Add ``reference`` unless an earlier description of its id owns it.

    ``place`` is the candidate's group and whether it has its own type. Only a
    typed description in the group that gave the id a fallback type replaces it.
    """
    group, has_type = place
    seen = owner.get(reference.id)
    if seen is not None:
        if seen != (group, False) or not has_type:
            return
        fallback[:] = [r for r in fallback if r.id != reference.id]
    owner[reference.id] = place
    (declared if has_type else fallback).append(reference)


def _limited(references: list[GuardrailAttachment]) -> list[GuardrailAttachment]:
    if len(references) > MAX_ATTACHMENTS:
        logger.warning(
            "Forwarding %d of %d attachment references; the validate API accepts "
            "at most %d per evaluation, so the rest are not inspected.",
            MAX_ATTACHMENTS,
            len(references),
            MAX_ATTACHMENTS,
        )
    return references[:MAX_ATTACHMENTS]


def self_typed(mentions: Iterable[Any]) -> Iterator[Any]:
    """The mentions that carry their own MIME type.

    Only a file the run holds is given a fallback type in
    :func:`guardrail_references`: a mention found by scanning a payload, with an id
    and a name but no type, cannot be told apart from a business record, so it is
    not a file.
    """
    for mention in mentions:
        if with_guardrail_mime_type(mention) is mention:
            yield mention


def held_attachments(
    data: Any, registry: Mapping[str, Attachment]
) -> list[Attachment] | None:
    """The registry's attachments ``data`` mentions, in mention order.

    ``None`` when ``data`` cannot be scanned, as :func:`referenced_attachments`.
    """
    if referenced_attachments(data, registry) is None:
        return None
    held: list[Attachment] = []
    for mention in iter_attachment_mentions(data):
        key = mention_id(mention)
        if key is not None and key in registry:
            held.append(registry[key])
    return held


def referenced_guardrail_attachments(
    data: Any, registry: Mapping[str, Attachment]
) -> list[GuardrailAttachment] | None:
    """:func:`guardrail_references` for the held attachments ``data`` mentions."""
    held = held_attachments(data, registry)
    return None if held is None else guardrail_references(held)
