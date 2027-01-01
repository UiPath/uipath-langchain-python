"""Map normalized LLM-client errors into agent runtime errors.

The LLM client (uipath-llm-client / uipath-langchain-client) surfaces two shapes:
a ``UiPathError`` carrying a semantic ``error_code`` (handled by
``raise_for_llm_client_error``), and a ``UiPathAPIError`` carrying an HTTP
``status_code`` + ``body`` for provider passthrough failures (handled by
``raise_for_provider_http_error``). Both are mapped to ``AgentRuntimeError`` so
upstream handling can categorise without provider-specific logic. A request the
LLM gateway's centralized (AI Trust Layer) guardrails blocked is recognised
first, by the gateway's error code or its fixed rejection message
(``centralized_guardrail_error``). ``raise_for_llm_call_error`` applies all of
this to any exception an LLM call raised.
"""

import re
from collections.abc import Sequence
from typing import NoReturn

from uipath.llm_client import UiPathAPIError, UiPathError, UiPathLLMErrorCode
from uipath.llm_client.utils.exceptions import as_uipath_error
from uipath.runtime.errors import UiPathBaseRuntimeError, UiPathErrorCategory

from uipath_langchain.agent.exceptions.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)

_LICENSE_ERROR_CODE = 10000
_LICENSE_TITLE = "license not available"

_BAD_REQUEST_DETAIL = (
    "The model provider rejected the request as invalid. Review the agent's model "
    "settings (output-token limit, temperature, effort). The provider's own message "
    "is recorded on the LLM call span for this run."
)

# The LLM client has already retried a 429 (with backoff, honouring Retry-After)
# before this mapping sees it, so "try again" alone is not enough advice.
_RATE_LIMIT_DETAIL = (
    "The model call was refused as too many requests (HTTP 429) and the "
    "automatic retries were used up. Wait and run the agent again, run fewer "
    "agents in parallel, or use a different model. If it keeps happening, ask "
    "your administrator to check the rate limits that apply to this model."
)

_Verdict = tuple[AgentRuntimeErrorCode, UiPathErrorCategory, str, str | None]
_ResponseSignature = tuple[re.Pattern[str], _Verdict]

_CONTENT_FILTER_VERDICT: _Verdict = (
    AgentRuntimeErrorCode.LLM_PROVIDER_BAD_REQUEST,
    UiPathErrorCategory.USER,
    "The model provider's content filter blocked the request",
    "The provider's content policy rejected the input sent to the model. "
    "Change the input that triggered it, or ask your administrator to "
    "review the content filter settings for this model.",
)
_CONTENT_FILTER_CODES = frozenset({"content_filter", "responsibleaipolicyviolation"})

_BAD_REQUEST_SIGNATURES: tuple[_ResponseSignature, ...] = (
    (
        re.compile(r"too many images in request"),
        (
            AgentRuntimeErrorCode.FILE_ERROR,
            UiPathErrorCategory.USER,
            "The files sent to the model contain too many images or pages",
            "The model provider limits the number of images in one request and "
            "counts each PDF page as one image. Split large PDFs into smaller "
            "files, or analyze fewer files in one call.",
        ),
    ),
    (
        re.compile(r"image exceeds (?P<limit>\d+(?:\.\d+)?) mb"),
        (
            AgentRuntimeErrorCode.FILE_ERROR,
            UiPathErrorCategory.USER,
            "An image sent to the model is too large",
            "The model accepts images of up to {limit} MB (base64 encoding). "
            "Reduce the image's resolution or compress it, or use a different "
            "model.",
        ),
    ),
    (
        re.compile(r"maximum document size is (?P<limit>\d+(?:\.\d+)?) mb"),
        (
            AgentRuntimeErrorCode.FILE_ERROR,
            UiPathErrorCategory.USER,
            "A document sent to the model is too large",
            "The model accepts documents of up to {limit} MB. Reduce the file "
            "size or split it into smaller files, or use a different model.",
        ),
    ),
    (re.compile(r"content management policy"), _CONTENT_FILTER_VERDICT),
)

_NOT_FOUND_SIGNATURES: tuple[_ResponseSignature, ...] = (
    (
        re.compile(r"no active connection found for endpoint"),
        (
            AgentRuntimeErrorCode.LLM_BYO_CONNECTION_UNAVAILABLE,
            UiPathErrorCategory.DEPLOYMENT,
            "The agent's model connection is not available",
            "The model this agent uses is served through a bring-your-own-model "
            "connection whose relay is not connected. Start the relay client for "
            "that connection, or reload the relay on your nodes if you recently "
            "changed its configuration, then run the agent again.",
        ),
    ),
    (
        re.compile(r"deploymentnotfound"),
        (
            AgentRuntimeErrorCode.LLM_PROVIDER_NOT_FOUND,
            UiPathErrorCategory.DEPLOYMENT,
            "The agent's model deployment does not exist",
            "If you are using a Bring Your Own configuration "
            "make sure it is correctly configured. If the error "
            "persists, contact your administrator.",
        ),
    ),
    (
        re.compile(r"reached the end of its life"),
        (
            AgentRuntimeErrorCode.LLM_PROVIDER_NOT_FOUND,
            UiPathErrorCategory.DEPLOYMENT,
            "The agent's model has been retired",
            "The provider has retired the model version this agent is configured "
            "to use. Point the agent at a currently supported model.",
        ),
    ),
)

_GATEWAY_ERROR_CODE_HEADER = "X-UiPath-LlmGateway-ErrorCode"

_HOSTED_SPEND_CAP_ERROR_CODE = "4000"
_HOSTED_SPEND_CAP_TITLE = "Allowance for UiPath-hosted models used up"
_HOSTED_SPEND_CAP_DETAIL = (
    "This organization has used its allowance for UiPath-hosted models. To continue, "
    "use your own model (BYOM), upgrade your plan or contact sales."
)
# The gateway's whole message. Every part is fixed text or a date, so a message that
# matches it is safe to show as it is.
_HOSTED_SPEND_CAP_TEMPLATE = re.compile(
    r"This organization has used (?:today's|this month's|its) allowance for "
    r"UiPath-hosted models\. "
    r"(?:It resets on [0-9]{4}-[0-9]{2}-[0-9]{2}(?: [0-9]{2}:[0-9]{2})? UTC\. )?"
    r"To continue(?: now)?, use your own model \(BYOM\), upgrade your plan or "
    r"contact sales\."
)

_GUARDRAIL_BLOCK_ERROR_CODE = "3040"
_GUARDRAIL_BLOCK_DETAIL = (
    "Execution was blocked by your organization's AI Trust Layer policy."
)
_GUARDRAIL_BLOCK_MESSAGE_LIMIT = 300
# CentralizedGuardrailsRejection.Message in the gateway: the failed guardrails' display
# names joined by ", ", then ": " and the validators' details when there are any.
_GUARDRAIL_DISPLAY_NAME = r"[^\s,:][^,:\r\n]{0,127}"
_GUARDRAIL_BLOCK_TEMPLATE = re.compile(
    r"Request rejected due to Centralized guardrails "
    rf"(?P<names>{_GUARDRAIL_DISPLAY_NAME}(?:, {_GUARDRAIL_DISPLAY_NAME}){{0,19}})"
    r"(?P<details>: .+)?",
    re.DOTALL,
)
_GUARDRAIL_NAMES = re.compile(r"[a-z0-9_]{1,64}(?:, [a-z0-9_]{1,64}){0,9}")


def centralized_guardrail_error(error: BaseException) -> AgentRuntimeError | None:
    """The agent error for an LLM call the gateway's centralized guardrails blocked.

    The AI Trust Layer policy of the organization is enforced by the LLM gateway
    on every LLM call, and a blocked call is answered 400 with gateway error
    code 3040, in the ``X-UiPath-LlmGateway-ErrorCode`` header or in the body.
    Neither retrying nor changing the model settings helps, so this is a
    ``TERMINATION_GUARDRAIL_VIOLATION``. Its detail carries the gateway's own
    message up to the validators' details, which can quote the request.

    A raw vendor passthrough body carries no code (the OpenAI shape has
    ``"code": null``) and the header does not always reach the client, so a 400
    that names no error code is also a block when one of its messages is the
    whole gateway rejection template, and an OpenAI-shaped envelope has the
    ``"type": null`` the gateway writes. Display names are free text, so
    without the validators' details the names must be plain identifiers. Nothing
    vouches for such a message, so its detail is the fixed text plus the
    guardrail names only when they are plain identifiers.

    Args:
        error: Any exception from an LLM call: a ``UiPathAPIError``, a raw
            provider SDK error or ``httpx.HTTPStatusError`` carrying the
            response, or an exception chained from one.

    Returns:
        The error to raise, chained on ``error``, or ``None`` when ``error`` is
        not a centralized guardrail block.
    """
    api_error = as_uipath_error(error) if isinstance(error, Exception) else None
    if not isinstance(api_error, UiPathAPIError) or api_error.status_code != 400:
        return None
    detail = _guardrail_block_detail_for(api_error)
    if detail is None:
        return None

    blocked = AgentRuntimeError(
        code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION,
        title="Guardrail violation",
        detail=detail,
        category=UiPathErrorCategory.USER,
        status=api_error.status_code,
    )
    blocked.__cause__ = error
    return blocked


def _guardrail_block_detail_for(error: UiPathAPIError) -> str | None:
    """The detail of a centralized block, or ``None`` when ``error`` is not one."""
    codes = _gateway_error_codes(error)
    if _GUARDRAIL_BLOCK_ERROR_CODE in codes:
        return _guardrail_block_detail(error.body)
    envelope = error.body.get("error") if isinstance(error.body, dict) else None
    if codes or (isinstance(envelope, dict) and envelope.get("type") is not None):
        return None
    # Stopgap until the gateway sends the code in the passthrough body (AL-760).
    for message in _gateway_messages(error.body):
        match = _GUARDRAIL_BLOCK_TEMPLATE.fullmatch(message)
        if match is None:
            continue
        names = match["names"]
        plain_names = _GUARDRAIL_NAMES.fullmatch(names) is not None
        if plain_names:
            return (
                f"{_GUARDRAIL_BLOCK_DETAIL} Request rejected due to "
                f"Centralized guardrails {names}"
            )
        if match["details"]:
            return _GUARDRAIL_BLOCK_DETAIL
    return None


def _gateway_error_codes(error: UiPathAPIError) -> set[str]:
    """The error codes the response names, in its header or in its body."""
    body = error.body if isinstance(error.body, dict) else {}
    envelope = body.get("error")
    envelope_code = _error_code_text(
        envelope.get("code") if isinstance(envelope, dict) else None
    )
    codes = (
        _error_code_text(body.get("ErrorCode")),
        _error_code_text(error.response.headers.get(_GATEWAY_ERROR_CODE_HEADER)),
        # The Vertex AI shape carries the HTTP status as its code.
        None if envelope_code == str(error.status_code) else envelope_code,
    )
    return {code for code in codes if code is not None}


def _error_code_text(code: object) -> str | None:
    if not isinstance(code, (int, str)) or isinstance(code, bool):
        return None
    return str(code).strip() or None


def _guardrail_block_detail(body: object) -> str:
    # After the first colon come the validators' details, which can quote the request (pii_detection
    # lists the values it matched); the gateway's audit sanitiser drops them at the same place.
    for message in _gateway_messages(body):
        summary = _printable(message.partition(":")[0])
        if len(summary) > _GUARDRAIL_BLOCK_MESSAGE_LIMIT:
            summary = summary[:_GUARDRAIL_BLOCK_MESSAGE_LIMIT].rstrip() + "…"
        if summary:
            return f"{_GUARDRAIL_BLOCK_DETAIL} {summary}"
    return _GUARDRAIL_BLOCK_DETAIL


def _gateway_messages(body: object) -> list[str]:
    """The message of each gateway error envelope the body may be, verbatim."""
    if isinstance(body, str):
        return [body]
    if not isinstance(body, dict):
        return []
    error = body.get("error")
    detail = body.get("detail")
    candidates = (
        body.get("Message"),
        body.get("message"),
        error.get("message") if isinstance(error, dict) else error,
        # The classifier tool's TypeSafe calls put the message under "detail".
        detail.get("message") if isinstance(detail, dict) else None,
    )
    return [message for message in candidates if isinstance(message, str)]


def _printable(text: str) -> str:
    # A line break or bidi control in the gateway's message would forge lines in the error.
    return "".join(ch if ch.isprintable() else " " for ch in text).strip()


def raise_for_llm_client_error(
    error: UiPathError,
    attachments: Sequence[str] = (),
    *,
    rendered_pdf: bool = False,
) -> None:
    """Raise a structured agent error for known LLM-client error codes.

    Args:
        error: The LLM-client error.
        attachments: Descriptions of the files sent with the request (see
            :func:`describe_attachment`), named in the error when given.
        rendered_pdf: Every attachment is a PDF that was sent as page images
            (pdfRenderingMode is not 'native'), so the advice is to send PDFs
            natively or use a model that accepts images.
    """
    if error.error_code == UiPathLLMErrorCode.UNSUPPORTED_MIME_TYPE:
        if rendered_pdf:
            files = ", ".join(attachments) or "the PDF attachments"
            message = (
                f"The model does not support the page images rendered from {files}. "
                "Set the Analyze Files tool's pdfRenderingMode to 'native' or use a "
                "model that accepts images."
            )
        else:
            subject = (
                f"one of these attachments: {', '.join(attachments)}"
                if attachments
                else "this attachment"
            )
            message = (
                f"The model does not support the file type of {subject}. "
                "Remove the attachment or convert it to a supported format."
            )
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.FILE_ERROR,
            title="Unsupported file attachment format.",
            detail=(
                message + (f" Provider detail: {error.detail}" if error.detail else "")
            ),
            category=UiPathErrorCategory.USER,
        ) from error


def describe_attachment(name: str, mime_type: str) -> str:
    """An attachment as it is named in user-facing errors: ``'a.csv' (text/csv)``."""
    return f"'{name}' ({mime_type or 'no file type'})"


# Lowercased fragments of the providers' "input exceeds the context window" 400s.
_CONTEXT_LIMIT_MARKERS = (
    "prompt is too long",
    "input is too long",
    "context window",
    "context length",
    "maximum context",
    "too many tokens",
    # Gemini: "The input token count (N) exceeds the maximum number of tokens
    # allowed (M)."
    "maximum number of tokens",
)


def raise_for_file_analysis_http_error(
    error: UiPathAPIError,
    attachments: Sequence[str],
    *,
    all_pdf: bool = False,
    rendered_pdf: bool = False,
) -> NoReturn:
    """Convert a provider rejection of a file-analysis request into an agent error.

    A 400 on a request whose only inputs are a task and the attached files is
    about those files: either the model cannot read them, or their content does
    not fit its context window. The error names the files and says which, so
    the user knows what to change -- unlike the generic bad-request detail,
    which points at model settings. A centralized guardrail block is a
    guardrail violation, not a file error. Any other status, a 400 carrying the
    gateway's own ProblemDetails ``detail`` (the gateway, not the provider,
    rejected the call), and a 400 matching one of the ``_BAD_REQUEST_SIGNATURES``
    (which already names its cause) are mapped as usual by
    :func:`raise_for_provider_http_error`.

    The provider's own message is matched for the context-window case but never
    copied into the error: it may carry customer content, and it is already
    recorded on the LLM call span.

    Args:
        error: The normalized provider error.
        attachments: Descriptions of the files sent with the request (see
            :func:`describe_attachment`).
        all_pdf: Every attachment was sent to the model as a PDF document, so
            converting to PDF is not the advice to give. A PDF sent as page
            images is not one (see ``rendered_pdf``).
        rendered_pdf: Every attachment is a PDF that was sent as page images, so
            the advice is to set pdfRenderingMode to 'native' or use a model that
            accepts images. Wins over ``all_pdf``.
    """
    if (blocked := centralized_guardrail_error(error)) is not None:
        raise blocked from error

    fields = _body_fields(error.body)
    if (
        error.status_code != 400
        or _gateway_detail(error.body)
        or _match_bad_request(error.body) is not None
    ):
        raise_for_provider_http_error(error)

    files = ", ".join(attachments) or "the attached files"
    if _has_marker(fields, _CONTEXT_LIMIT_MARKERS):
        title = "The attached files are too large for the model"
        detail = (
            f"The content of {files} does not fit in the model's context window. "
            "Split the file or reduce its content, or use a model with a larger "
            "context window."
        )
    elif rendered_pdf:
        title = "The model could not read the attached files"
        detail = (
            f"The model provider rejected the request to analyze {files}. The "
            "PDF pages were sent as images, which the model may not accept. Set "
            "the Analyze Files tool's pdfRenderingMode to 'native' or use a model "
            "that accepts images, then run the agent again."
        )
    elif all_pdf:
        title = "The model could not read the attached files"
        detail = (
            f"The model provider rejected the request to analyze {files}. The "
            "PDF may be damaged, password-protected or have more pages than the "
            "model accepts. Check the file or use a different model, then run "
            "the agent again."
        )
    else:
        title = "The model could not read the attached files"
        detail = (
            f"The model provider rejected the request to analyze {files}. The "
            "model may not support this file type or its content. Convert the "
            "file to PDF or use a different model, then run the agent again."
        )

    raise AgentRuntimeError(
        code=AgentRuntimeErrorCode.FILE_ERROR,
        title=title,
        detail=detail,
        category=UiPathErrorCategory.USER,
        status=error.status_code,
    ) from error


def _has_marker(fields: Sequence[str], markers: Sequence[str]) -> bool:
    return any(marker in field for field in fields for marker in markers)


def _gateway_detail(body: object) -> str | None:
    """The gateway's own ProblemDetails ``detail``, when it has a non-blank one."""
    detail = body.get("detail") if isinstance(body, dict) else None
    return (detail.strip() or None) if isinstance(detail, str) else None


def _is_license_error(body: object) -> bool:
    """True only for the LLM gateway's own licensing ProblemDetails.

    Anything else -- a passthrough body, an HTML edge page, an empty body, or a
    403 carrying a different ``errorCode`` such as 10900 (authorization) -- is
    not a licensing failure, whatever its status code.
    """
    if not isinstance(body, dict):
        return False

    error_code = body.get("errorCode")
    # bool is an int subclass, so True would otherwise compare equal to 1.
    if isinstance(error_code, (int, str)) and not isinstance(error_code, bool):
        try:
            if int(error_code) == _LICENSE_ERROR_CODE:
                return True
        except ValueError:
            pass

    title = body.get("title")
    return isinstance(title, str) and title.strip().lower() == _LICENSE_TITLE


def _body_fields(body: object) -> list[str]:
    """The body's free-text fields, lowercased, for signature matching only."""
    if isinstance(body, str):
        return [body.lower()]
    if not isinstance(body, dict):
        return []

    sources: list[object] = [body]
    error = body.get("error")
    if isinstance(error, dict):
        sources.append(error)
    elif isinstance(error, str):
        sources.append({"message": error})

    return [
        value.lower()
        for source in sources
        if isinstance(source, dict)
        for key in ("message", "code", "detail", "title")
        if isinstance(value := source.get(key), str)
    ]


def _match_signature(
    signatures: tuple[_ResponseSignature, ...], body: object
) -> _Verdict | None:
    """The verdict for a body that names its own cause, else ``None``.

    The verdict's detail is a template filled with the pattern's named groups.
    """
    fields = _body_fields(body)
    for pattern, (code, category, title, detail) in signatures:
        for field in fields:
            if match := pattern.search(field):
                if detail is not None:
                    detail = detail.format_map(match.groupdict())
                return code, category, title, detail
    return None


def _error_codes(body: object) -> set[str]:
    """The body's error codes, lowercased."""
    if not isinstance(body, dict):
        return set()
    error = body.get("error")
    inner = error.get("innererror") if isinstance(error, dict) else None
    sources = (body, error, inner)
    return {
        code.strip().lower()
        for source in sources
        if isinstance(source, dict)
        if isinstance(code := source.get("code"), str)
    }


def _match_bad_request(body: object) -> _Verdict | None:
    """The verdict for a 400 body that names its own cause, else ``None``."""
    if (verdict := _match_signature(_BAD_REQUEST_SIGNATURES, body)) is not None:
        return verdict
    if _error_codes(body) & _CONTENT_FILTER_CODES:
        return _CONTENT_FILTER_VERDICT
    return None


def _forbidden_verdict(body: object) -> _Verdict:
    """The verdict for a 403, whose meaning is in the body rather than the status."""
    if not _is_license_error(body):
        return (
            AgentRuntimeErrorCode.LLM_PROVIDER_FORBIDDEN,
            UiPathErrorCategory.DEPLOYMENT,
            "LLM provider returned HTTP 403",
            None,
        )

    title = body.get("title") if isinstance(body, dict) else None
    return (
        AgentRuntimeErrorCode.LICENSE_NOT_AVAILABLE,
        UiPathErrorCategory.DEPLOYMENT,
        title if isinstance(title, str) and title.strip() else "License not available",
        None,
    )


def _hosted_spend_cap_detail(error: UiPathAPIError) -> str | None:
    """The detail of a spent hosted-model allowance, or ``None`` for any other error.

    The LLM gateway answers 403 with error code 4000 once an organization has used
    its daily or monthly allowance for UiPath-hosted models. As for a guardrail
    block, the code does not always reach the client, so a 403 that names no code
    is recognised by the gateway's whole message. That message says when the
    allowance resets, so it is shown as written; one that does not match the
    template is not quoted.
    """
    if error.status_code != 403:
        return None
    codes = _gateway_error_codes(error)
    if codes and _HOSTED_SPEND_CAP_ERROR_CODE not in codes:
        return None
    for message in _gateway_messages(error.body):
        if _HOSTED_SPEND_CAP_TEMPLATE.fullmatch(message):
            return message
    return _HOSTED_SPEND_CAP_DETAIL if codes else None


def _status_verdict(status_code: int, body: object) -> _Verdict:
    """The verdict this mapping decides for a status, before the gateway's detail.

    Only 400, 403 and 404 are classified beyond the 5xx/other split; 429 keeps
    that split and gains a canned detail.

    400, 403 and 404 are the statuses whose meaning depends on the body; keeping the
    code, category, title and detail decided in one place stops them drifting
    apart. They name a cause only for a body that names its own --
    ``_is_license_error`` for 403, ``_BAD_REQUEST_SIGNATURES`` for 400,
    ``_NOT_FOUND_SIGNATURES`` for 404 -- and leave the rest unnamed rather than
    guessing.
    """
    if status_code == 403:
        return _forbidden_verdict(body)

    if status_code == 400:
        if (verdict := _match_bad_request(body)) is not None:
            return verdict
        # The relayed provider message is deliberately not quoted from the
        # body: it may carry customer PII, and it is already recorded on the
        # LLM call span, which is tenant-scoped.
        return (
            AgentRuntimeErrorCode.LLM_PROVIDER_BAD_REQUEST,
            UiPathErrorCategory.USER,
            "LLM provider rejected the request",
            _BAD_REQUEST_DETAIL,
        )

    if (
        status_code == 404
        and (verdict := _match_signature(_NOT_FOUND_SIGNATURES, body)) is not None
    ):
        return verdict

    return (
        AgentRuntimeErrorCode.HTTP_ERROR,
        UiPathErrorCategory.SYSTEM
        if status_code >= 500
        else UiPathErrorCategory.UNKNOWN,
        f"LLM provider returned HTTP {status_code}",
        # Whether the limit is the tenant's quota or shared capacity is not in
        # the status, so the category stays as it was; only the advice is added.
        _RATE_LIMIT_DETAIL if status_code == 429 else None,
    )


def _classify(status_code: int, body: object) -> _Verdict:
    """Map an LLM provider HTTP status onto (code, category, title, detail).

    The gateway's own ProblemDetails ``detail`` is first-party UiPath text and
    more specific, so it wins over the detail ``_status_verdict`` decided. A
    ``detail`` of ``None`` means "fall back to the HTTP reason phrase" -- the
    useless two-word message, so only statuses whose cause neither the gateway
    nor this mapping can name are left with it.
    """
    code, category, title, own_detail = _status_verdict(status_code, body)
    return code, category, title, _gateway_detail(body) or own_detail


def raise_for_llm_call_error(error: Exception) -> None:
    """Raise the structured agent error for a failed LLM call, when there is one.

    Applies the mapping of :func:`raise_for_provider_http_error` and
    :func:`raise_for_llm_client_error` to any exception an LLM call raised:
    a normalized ``UiPathAPIError``, another ``UiPathError``, or a raw provider
    SDK error that :func:`as_uipath_error` normalizes. An error that is already a
    structured runtime error is left as it is.

    Args:
        error: The exception the LLM call raised.

    Returns:
        ``None`` when the error has no mapping; the caller re-raises it.
    """
    if isinstance(error, UiPathBaseRuntimeError):
        return
    if isinstance(error, UiPathAPIError):
        raise_for_provider_http_error(error)
    elif isinstance(error, UiPathError):
        raise_for_llm_client_error(error)
        return
    if isinstance(uipath_error := as_uipath_error(error), UiPathAPIError):
        raise_for_provider_http_error(uipath_error)


def raise_for_provider_http_error(error: UiPathAPIError) -> NoReturn:
    """Convert a normalized ``UiPathAPIError`` into a structured ``AgentRuntimeError``.

    Reads the HTTP status code and ``error.body``, and re-raises as an
    ``AgentRuntimeError`` chained on the original. A centralized guardrail block
    is recognised first (:func:`centralized_guardrail_error`), then a spent
    allowance for UiPath-hosted models (:func:`_hosted_spend_cap_detail`). When
    ``_classify`` names no detail, the error's own message -- the HTTP reason
    phrase -- is all that is left.
    """
    if (blocked := centralized_guardrail_error(error)) is not None:
        raise blocked from error

    status_code = error.status_code
    if (spend_cap_detail := _hosted_spend_cap_detail(error)) is not None:
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.LLM_PROVIDER_FORBIDDEN,
            title=_HOSTED_SPEND_CAP_TITLE,
            detail=spend_cap_detail,
            category=UiPathErrorCategory.DEPLOYMENT,
            status=status_code,
        ) from error

    code, category, title, detail = _classify(status_code, error.body)

    raise AgentRuntimeError(
        code=code,
        title=title,
        detail=detail or error.message or str(error),
        category=category,
        status=status_code,
    ) from error
