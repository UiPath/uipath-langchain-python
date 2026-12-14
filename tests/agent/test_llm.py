"""Tests for mapping a normalized ``UiPathAPIError`` to an ``AgentRuntimeError``.

The LLM client normalizes provider HTTP errors into a ``UiPathAPIError`` carrying
``status_code`` and ``body``; ``raise_for_provider_http_error`` maps that onto the
agent's error taxonomy.

The load-bearing property here has cost two customer incidents: only a
positively marked gateway response is a licensing failure. PC-5000 and
SRE-654983 were both third-party 403s relayed by the gateway and reported to the
customer as LICENSE_NOT_AVAILABLE, sending them to look for AGU they already
had.

Note on ``detail``: the mapper quotes only the gateway's ProblemDetails
``detail`` key -- first-party UiPath text -- and never the vendor envelope. A
passthrough provider body is therefore *not* quoted back to the customer
whatever it contained. 404 reads the envelope to *classify* -- a body that names
a missing model, deployment or relay is Deployment, and anything else keeps the
5xx/other split -- but still emits its own text. 429 reads the gateway's
response headers instead: only a vendor 429 on a bring-your-own-model call is
Deployment, and every other 429 keeps the split.
Where the gateway supplied no ``detail``, 400 and a named 404 fall back to a canned,
actionable message and everything else falls back to ``UiPathAPIError.message``,
the HTTP reason phrase (an unmarked 403 reports "Forbidden"). The reason-phrase
fallback is what made 49% of fleet failures two words long, so the statuses that
dominate that bucket now carry real text that is still free of provider content.

The tests below pin all of that down as the current contract.
"""

import httpx
import pytest
from uipath.llm_client import UiPathAPIError
from uipath.platform.errors import EnrichedException
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import centralized_guardrail_error
from uipath_langchain.agent.exceptions.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)
from uipath_langchain.agent.exceptions.llm import raise_for_provider_http_error

_DETAIL = "License not available for LLM usage. You need additional 'AGU'."

# The LLM gateway's real licensing 403 (AgentHubService GlobalExceptionHandler).
_LICENSE_BODY: dict[str, object] = {
    "title": "License not available",
    "status": 403,
    "detail": _DETAIL,
    "errorCode": 10000,
    "traceId": "00-abc-def-01",
}

# A customer edge refusing the request, relayed through the BYOM passthrough
# envelope (SRE-654983).
_EDGE_HTML = (
    '<!doctype html><meta charset="utf-8">'
    '<meta name=viewport content="width=device-width, initial-scale=1">'
    "<title>403</title>403 Forbidden"
)


def _api_error(status_code: int, body: dict[str, object]) -> UiPathAPIError:
    request = httpx.Request("POST", "http://gateway/")
    response = httpx.Response(status_code, request=request, json=body)
    return UiPathAPIError.from_response(response)


def _api_error_text(status_code: int, text: str) -> UiPathAPIError:
    """A non-JSON body: from_response stores response.text verbatim."""
    request = httpx.Request("POST", "http://gateway/")
    response = httpx.Response(
        status_code,
        request=request,
        text=text,
        headers={"content-type": "text/html"},
    )
    return UiPathAPIError.from_response(response)


def _raise(err: UiPathAPIError) -> AgentRuntimeError:
    with pytest.raises(AgentRuntimeError) as exc_info:
        raise_for_provider_http_error(err)
    return exc_info.value


# --------------------------------------------------------------------------
# Licensing: only a positively marked gateway response
# --------------------------------------------------------------------------


def test_403_with_gateway_marker_maps_to_license_not_available():
    info = _raise(_api_error(403, _LICENSE_BODY)).error_info

    assert info.status == 403
    assert info.category == UiPathErrorCategory.DEPLOYMENT
    assert info.code.endswith(AgentRuntimeErrorCode.LICENSE_NOT_AVAILABLE.value)
    assert info.title == "License not available"
    assert info.detail == _DETAIL


def test_403_with_error_code_only_maps_to_license_not_available():
    err = _api_error(403, {"status": 403, "detail": _DETAIL, "errorCode": 10000})
    info = _raise(err).error_info

    assert info.code.endswith(AgentRuntimeErrorCode.LICENSE_NOT_AVAILABLE.value)
    # No title in the body -> the mapper supplies its own.
    assert info.title == "License not available"


def test_403_with_title_only_maps_to_license_not_available():
    # Automation Suite builds predating errorCode, and the legacy client path,
    # carry the title marker alone.
    err = _api_error(403, {"title": "License not available", "detail": _DETAIL})
    info = _raise(err).error_info

    assert info.code.endswith(AgentRuntimeErrorCode.LICENSE_NOT_AVAILABLE.value)


@pytest.mark.parametrize(
    "error_code",
    [pytest.param(10000, id="int"), pytest.param("10000", id="numeric-string")],
)
def test_license_error_code_is_read_as_int_or_string(error_code):
    err = _api_error(403, {"detail": _DETAIL, "errorCode": error_code})

    info = _raise(err).error_info
    assert info.code.endswith(AgentRuntimeErrorCode.LICENSE_NOT_AVAILABLE.value)


def test_non_numeric_error_code_does_not_crash_the_mapper():
    # A provider that puts a symbolic code where an int was expected must not
    # turn a 403 into an unhandled ValueError inside the error mapper itself.
    err = _api_error(403, {"detail": "no", "errorCode": "PERMISSION_DENIED"})

    info = _raise(err).error_info
    assert info.code.endswith(AgentRuntimeErrorCode.LLM_PROVIDER_FORBIDDEN.value)


def test_license_detail_is_kept_in_telemetry():
    # First-party UiPath prose: withholding it would blind real licensing triage.
    error = _raise(_api_error(403, _LICENSE_BODY))

    assert _DETAIL in str(error)


# --------------------------------------------------------------------------
# Non-licensing 403s
# --------------------------------------------------------------------------


def test_403_with_other_error_code_is_not_licensing():
    # 10900 is AgentHubErrorCode.Forbidden -- an authorization denial. It is a
    # marked gateway response, but not a *licensing* one.
    err = _api_error(403, {"title": "Forbidden", "detail": "no", "errorCode": 10900})
    info = _raise(err).error_info

    assert info.code.endswith(AgentRuntimeErrorCode.LLM_PROVIDER_FORBIDDEN.value)
    assert info.title == "LLM provider returned HTTP 403"
    # A gateway-supplied detail is still surfaced.
    assert info.detail == "no"


@pytest.mark.parametrize(
    "err_factory",
    [
        pytest.param(
            lambda: _api_error(403, {"error": {"message": _EDGE_HTML}}),
            id="byom-envelope",
        ),
        pytest.param(lambda: _api_error_text(403, _EDGE_HTML), id="raw-html"),
        pytest.param(lambda: _api_error_text(403, ""), id="empty-body"),
        pytest.param(
            lambda: _api_error(403, {"weird": "shape", "code": 7}),
            id="unrecognised-dict",
        ),
        pytest.param(
            lambda: _api_error(403, {"status": 403}),
            id="problem-details-without-detail",
        ),
    ],
)
def test_unmarked_403_maps_to_provider_forbidden(err_factory):
    # Regression for PC-5000 / SRE-654983. None of these bodies carries the
    # gateway's licensing marker, so none of them may be reported as licensing --
    # whether the body is a passthrough envelope, a raw HTML edge page, empty, or
    # simply an unrecognised shape.
    info = _raise(err_factory()).error_info

    assert info.status == 403
    assert info.category == UiPathErrorCategory.DEPLOYMENT
    assert info.code.endswith(AgentRuntimeErrorCode.LLM_PROVIDER_FORBIDDEN.value)
    # No ProblemDetails detail to read -> the HTTP reason phrase, not the body.
    assert info.detail == "Forbidden"


@pytest.mark.parametrize(
    "err_factory",
    [
        pytest.param(
            lambda: _api_error(403, {"error": {"message": _EDGE_HTML}}),
            id="byom-envelope",
        ),
        pytest.param(lambda: _api_error_text(403, _EDGE_HTML), id="raw-html"),
    ],
)
def test_provider_body_is_not_copied_into_the_agent_error(err_factory):
    # The upstream body is third-party content of unknown sensitivity. It reaches
    # neither the customer-facing contract nor str(exc) -- the latter is what
    # span.record_exception() and AgentRun.Failed read.
    #
    # Scoped to this exception, not the chain: the chained UiPathAPIError still
    # renders its own raw body via its __str__.
    error = _raise(err_factory())

    for rendered in (error.error_info.detail, str(error), repr(error)):
        assert "403 Forbidden" not in rendered
        assert "doctype" not in rendered.lower()


# --------------------------------------------------------------------------
# Other statuses
# --------------------------------------------------------------------------


def test_5xx_maps_to_system_http_error():
    info = _raise(_api_error(500, {"status": 500, "detail": "boom"})).error_info

    assert info.status == 500
    assert info.category == UiPathErrorCategory.SYSTEM
    assert info.code.endswith(AgentRuntimeErrorCode.HTTP_ERROR.value)
    assert info.title == "LLM provider returned HTTP 500"
    assert "boom" in info.detail


@pytest.mark.parametrize("status_code", [408, 413, 422, 429])
def test_unclassified_4xx_remains_unknown(status_code: int):
    """Only 400, 403 and 404 are classified; the rest of 4xx stays UNKNOWN."""
    err = _api_error(status_code, {"status": status_code, "detail": "nope"})
    info = _raise(err).error_info

    assert info.category == UiPathErrorCategory.UNKNOWN
    assert info.code.endswith(AgentRuntimeErrorCode.HTTP_ERROR.value)
    assert info.title == f"LLM provider returned HTTP {status_code}"


def test_429_tells_the_user_what_to_do_instead_of_the_reason_phrase():
    """ "Too Many Requests" alone gave the customer nothing to act on (MST-18432)."""
    info = _raise(_api_error_text(429, "Too Many Requests")).error_info

    assert info.status == 429
    assert info.title == "LLM provider returned HTTP 429"
    assert "refused as too many requests" in info.detail
    assert "run fewer agents in parallel" in info.detail


def test_429_prefers_the_gateway_detail_over_the_canned_text():
    err = _api_error(429, {"status": 429, "detail": "Tenant quota exceeded."})

    assert "Tenant quota exceeded." in _raise(err).error_info.detail


# --------------------------------------------------------------------------
# 429 from the customer's own BYO provider: Deployment (PC-5392)
# --------------------------------------------------------------------------

# The headers the LLM gateway sent on the vendor 429s of SRE-696210: a BYO
# Azure OpenAI deployment refused the calls for its token rate limit.
_BYO_VENDOR_429_HEADERS = {
    "X-UiPath-LlmGateway-IsByoExecution": "True",
    "X-RateLimit-Source": "vendor",
    "X-UiPath-LlmGateway-ErrorSource": "llm",
}
_LITELLM_RATE_LIMIT_BODY: dict[str, object] = {
    "error": {"message": "litellm.RateLimitError: AzureException RateLimitError"}
}


def _byo_vendor_429(**overrides: str | None) -> UiPathAPIError:
    """A 429 carrying the BYO vendor headers, each overridable (None drops it)."""
    headers = {**_BYO_VENDOR_429_HEADERS, **overrides}
    return _api_error_with_headers(
        429,
        _LITELLM_RATE_LIMIT_BODY,
        {name: value for name, value in headers.items() if value is not None},
    )


def test_429_from_the_customers_byo_provider_maps_to_deployment():
    info = _raise(_byo_vendor_429()).error_info

    assert info.status == 429
    assert info.category == UiPathErrorCategory.DEPLOYMENT
    assert info.code.endswith(AgentRuntimeErrorCode.LLM_PROVIDER_RATE_LIMITED.value)
    assert info.title == "The model provider rate-limited the request"
    assert "bring-your-own-model deployment" in info.detail
    assert "Raise the deployment's quota" in info.detail
    assert "litellm" not in info.detail


def test_byo_provider_429_headers_are_read_case_insensitively():
    err = _api_error_with_headers(
        429,
        {},
        {
            "x-uipath-llmgateway-isbyoexecution": "true",
            "x-ratelimit-source": " Vendor ",
            "x-uipath-llmgateway-errorsource": "LLM",
        },
    )

    assert _raise(err).error_info.category == UiPathErrorCategory.DEPLOYMENT


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"X-UiPath-LlmGateway-IsByoExecution": "False"}, id="managed"),
        pytest.param({"X-UiPath-LlmGateway-IsByoExecution": None}, id="byo-absent"),
        pytest.param({"X-RateLimit-Source": "llm-gateway"}, id="gateway-limit"),
        pytest.param({"X-RateLimit-Source": "short-circuit"}, id="short-circuit"),
        pytest.param({"X-RateLimit-Source": None}, id="source-absent"),
        pytest.param(
            {"X-UiPath-LlmGateway-ErrorSource": "internal-service"},
            id="uipath-hop",
        ),
        pytest.param({"X-UiPath-LlmGateway-ErrorSource": None}, id="errsrc-absent"),
    ],
)
def test_other_429s_keep_the_generic_verdict(overrides: dict[str, str | None]):
    """Managed models and the gateway's or LLMOps' own limits are not the
    customer's to fix, and a 429 without every marker is not shown to be."""
    info = _raise(_byo_vendor_429(**overrides)).error_info

    assert info.category == UiPathErrorCategory.UNKNOWN
    assert info.code.endswith(AgentRuntimeErrorCode.HTTP_ERROR.value)
    assert info.title == "LLM provider returned HTTP 429"
    assert "refused as too many requests" in info.detail


def test_429_without_headers_keeps_the_generic_verdict():
    info = _raise(_api_error(429, _LITELLM_RATE_LIMIT_BODY)).error_info

    assert info.category == UiPathErrorCategory.UNKNOWN
    assert info.code.endswith(AgentRuntimeErrorCode.HTTP_ERROR.value)


@pytest.mark.parametrize("status_code", [408, 500, 503])
def test_byo_vendor_headers_on_another_status_are_not_a_rate_limit(status_code: int):
    err = _api_error_with_headers(status_code, {}, _BYO_VENDOR_429_HEADERS)
    info = _raise(err).error_info

    assert info.code.endswith(AgentRuntimeErrorCode.HTTP_ERROR.value)
    assert info.category != UiPathErrorCategory.DEPLOYMENT


def test_byo_provider_429_from_a_raw_provider_error_maps_to_deployment():
    # Chat models outside uipath_langchain_client raise raw provider SDK errors;
    # the normalized error keeps the response, and so the gateway's headers.
    import openai

    from uipath_langchain.agent.exceptions.llm import raise_for_llm_call_error

    request = httpx.Request("POST", "http://gateway/")
    response = httpx.Response(
        429,
        request=request,
        json=_LITELLM_RATE_LIMIT_BODY,
        headers=_BYO_VENDOR_429_HEADERS,
    )
    raw = openai.RateLimitError(
        "Too Many Requests", response=response, body=_LITELLM_RATE_LIMIT_BODY
    )

    with pytest.raises(AgentRuntimeError) as exc_info:
        raise_for_llm_call_error(raw)

    info = exc_info.value.error_info
    assert info.category == UiPathErrorCategory.DEPLOYMENT
    assert info.code.endswith(AgentRuntimeErrorCode.LLM_PROVIDER_RATE_LIMITED.value)


# --------------------------------------------------------------------------
# 400: User, with a canned detail instead of the reason phrase
# --------------------------------------------------------------------------

# The body of the 400 that failed 192/192 runs on gpt-4.1-mini-e2e-custom:
# max_tokens=65535 written by Agent Builder itself.
_MAX_TOKENS_BODY: dict[str, object] = {
    "error": {
        "message": (
            "max_tokens is too large: 65535. This model supports at most 32768 "
            "completion tokens, whereas you provided 65535."
        ),
        "code": "invalid_value",
        "param": "max_tokens",
    }
}


# A raw vendor passthrough error: the gateway relays the vendor's message in an
# object detail, so it is vendor text, not first-party ProblemDetails text.
_RAW_VENDOR_BODY: dict[str, object] = {
    "detail": {
        "error_type": "api_usage_error",
        "message": "Cannot classify state for jane.doe@example.com",
    }
}


@pytest.mark.parametrize(
    "err_factory",
    [
        pytest.param(lambda: _api_error(400, _MAX_TOKENS_BODY), id="vendor-envelope"),
        pytest.param(
            lambda: _api_error(400, {"message": "Malformed input request."}),
            id="bedrock-envelope",
        ),
        pytest.param(lambda: _api_error(400, _RAW_VENDOR_BODY), id="raw-vendor-detail"),
        pytest.param(lambda: _api_error_text(400, _EDGE_HTML), id="raw-html"),
        pytest.param(lambda: _api_error(400, {}), id="empty-body"),
    ],
)
def test_400_maps_to_user_with_a_canned_detail(err_factory):
    info = _raise(err_factory()).error_info

    assert info.status == 400
    assert info.category == UiPathErrorCategory.USER
    assert info.code.endswith(AgentRuntimeErrorCode.LLM_PROVIDER_BAD_REQUEST.value)
    assert info.title == "LLM provider rejected the request"
    # The bare reason phrase is the failure mode being fixed -- it must be gone.
    assert info.detail != "Bad Request"
    assert "model settings" in info.detail


@pytest.mark.parametrize(
    "err_factory",
    [
        pytest.param(lambda: _api_error(400, _MAX_TOKENS_BODY), id="vendor-envelope"),
        pytest.param(lambda: _api_error_text(400, _EDGE_HTML), id="raw-html"),
    ],
)
def test_400_does_not_quote_the_provider_body(err_factory):
    error = _raise(err_factory())

    for rendered in (error.error_info.detail, str(error), repr(error)):
        assert "65535" not in rendered
        assert "doctype" not in rendered.lower()


@pytest.mark.parametrize(
    ("status_code", "expected_detail"),
    [
        pytest.param(400, None, id="400-canned"),
        pytest.param(500, "Internal Server Error", id="500-reason-phrase"),
    ],
)
def test_raw_vendor_detail_is_never_displayed(
    status_code: int, expected_detail: str | None
) -> None:
    # An object detail relays the vendor's message, which may carry customer PII.
    # It must not crash the mapper (it is not a string) nor reach the user.
    error = _raise(_api_error(status_code, _RAW_VENDOR_BODY))

    if expected_detail is not None:
        # SYSTEM errors carry the generic prefix; the reason phrase follows it.
        assert error.error_info.detail.endswith(expected_detail)
    for rendered in (error.error_info.detail, str(error), repr(error)):
        assert "jane.doe" not in rendered


def test_400_prefers_the_gateway_detail_over_the_canned_text():
    """A ProblemDetails ``detail`` is first-party UiPath text and more specific."""
    err = _api_error(400, {"status": 400, "detail": "Model not enabled."})
    info = _raise(err).error_info

    assert info.detail == "Model not enabled."
    assert info.category == UiPathErrorCategory.USER
    assert info.code.endswith(AgentRuntimeErrorCode.LLM_PROVIDER_BAD_REQUEST.value)


# Azure OpenAI renders each PDF page as an image and caps a request at 50 images,
# so one 51-page PDF sent by Analyze_Files is rejected (PC-5230).
_TOO_MANY_IMAGES_BODY: dict[str, object] = {
    "error": {
        "message": "Too many images in request: 51, maximum allowed: 50.",
        "type": "invalid_request_error",
    }
}


@pytest.mark.parametrize(
    "body",
    [
        {
            "error": {
                "code": "content_filter",
                "message": "The response was filtered due to the prompt triggering "
                "Azure OpenAI's content management policy. Please modify your "
                "prompt and retry.",
                "innererror": {"code": "ResponsibleAIPolicyViolation"},
            }
        },
        {"error": {"code": "ResponsibleAIPolicyViolation", "message": "Blocked."}},
        {"error": {"code": "BadRequest", "innererror": {"code": "content_filter"}}},
        {"code": "content_filter", "message": "Blocked."},
        {
            "error": {
                "message": "The prompt triggered the content management policy.",
                "code": "invalid_request_error",
            }
        },
    ],
)
def test_400_from_the_content_filter_names_the_content_filter(
    body: dict[str, object],
):
    info = _raise(_api_error(400, body)).error_info

    assert info.status == 400
    assert info.category == UiPathErrorCategory.USER
    assert info.code.endswith(AgentRuntimeErrorCode.LLM_PROVIDER_BAD_REQUEST.value)
    assert info.title == "The model provider's content filter blocked the request"
    assert "content policy" in info.detail
    assert "model settings" not in info.detail
    assert "modify your prompt" not in info.detail.lower()


@pytest.mark.parametrize(
    "body",
    [
        {
            "error": {
                "code": "invalid_request_error",
                "message": "Invalid schema for function 'content_filter_check': "
                "'properties' is required.",
            }
        },
        {
            "error": {
                "code": "invalid_value",
                "message": "Invalid value: 'content_filter'. Supported values are: "
                "'stop'.",
            }
        },
        {"error": "content_filter"},
        {"message": "ResponsibleAIPolicyViolation"},
    ],
)
def test_400_naming_the_content_filter_only_in_its_message_is_a_plain_bad_request(
    body: dict[str, object],
):
    info = _raise(_api_error(400, body)).error_info

    assert info.title == "LLM provider rejected the request"
    assert "content policy" not in info.detail


def test_400_with_too_many_images_maps_to_user_file_error():
    info = _raise(_api_error(400, _TOO_MANY_IMAGES_BODY)).error_info

    assert info.status == 400
    assert info.category == UiPathErrorCategory.USER
    assert info.code.endswith(AgentRuntimeErrorCode.FILE_ERROR.value)
    assert "PDF" in info.detail
    assert "51" not in info.detail


@pytest.mark.parametrize(
    "body, title, limit",
    [
        (
            {
                "message": "The model returned the following errors: "
                "messages.0.content.5.image.source.bytes: image exceeds 5 MB"
            },
            "An image sent to the model is too large",
            "up to 5 MB",
        ),
        (
            {
                "error": {
                    "code": 0,
                    "message": "messages.0.content.1.image.source.base64: image "
                    "exceeds 5 MB maximum: 10817992 bytes > 5242880 bytes",
                }
            },
            "An image sent to the model is too large",
            "up to 5 MB",
        ),
        (
            {
                "message": "The maximum document size is 4.5 MB. Reduce the size "
                "of your document and retry your request."
            },
            "A document sent to the model is too large",
            "up to 4.5 MB",
        ),
    ],
)
def test_400_with_an_oversized_file_maps_to_user_file_error(
    body: dict[str, object], title: str, limit: str
):
    info = _raise(_api_error(400, body)).error_info

    assert info.status == 400
    assert info.category == UiPathErrorCategory.USER
    assert info.code.endswith(AgentRuntimeErrorCode.FILE_ERROR.value)
    assert info.title == title
    assert limit in info.detail
    assert "10817992" not in info.detail


def test_400_with_an_unrecognized_file_size_message_keeps_the_generic_detail():
    body: dict[str, object] = {"message": "image exceeds the allowed size"}

    info = _raise(_api_error(400, body)).error_info

    assert info.category == UiPathErrorCategory.USER
    assert info.code.endswith(AgentRuntimeErrorCode.LLM_PROVIDER_BAD_REQUEST.value)


def test_user_category_is_not_wrapped_in_the_generic_prefix():
    """USER is outside _SHOULD_WRAP_CATEGORIES, so the canned detail stands alone."""
    info = _raise(_api_error(400, _MAX_TOKENS_BODY)).error_info

    assert not info.detail.startswith("An unexpected error occurred")
    assert info.detail.startswith("The model provider rejected the request")


def test_raw_provider_error_is_normalized_and_mapped():
    # Chat models outside uipath_langchain_client raise raw provider SDK exceptions,
    # not UiPathAPIError. as_uipath_error normalizes them so licensing still maps.
    import openai
    from uipath.llm_client.utils.exceptions import as_uipath_error

    request = httpx.Request("POST", "http://gateway/")
    response = httpx.Response(403, request=request, json=_LICENSE_BODY)
    raw = openai.PermissionDeniedError(
        "Forbidden", response=response, body=_LICENSE_BODY
    )

    uipath_error = as_uipath_error(raw)
    assert isinstance(uipath_error, UiPathAPIError)
    info = _raise(uipath_error).error_info

    assert info.status == 403
    assert info.code.endswith(AgentRuntimeErrorCode.LICENSE_NOT_AVAILABLE.value)
    assert info.detail == _DETAIL


# --------------------------------------------------------------------------
# 404: named only where the body names itself, and never User
# --------------------------------------------------------------------------
#
# The bodies below are the whole agent-attributable 404 population of prd over
# 30 days (24 events on Agents.* / AgentHub.LLM / ConversationalAgents.*
# operation codes). Three signatures cover 17 of them; the remaining 7 are left
# UNKNOWN rather than given a cause the response never claimed -- the mistake
# PC-5000 and SRE-654983 were about.

# Integration Service, when a bring-your-own-model connection's relay client is
# not connected. 7 events, on gpt-4.1-AMD-LLMGateway / gpt-5.4-AMD-LLMGateway.
# It flaps: the same connection answered OK 21 seconds before returning this.
_RELAY_DOWN_BODY: dict[str, object] = {
    "error": {
        "message": (
            "No active connection found for endpoint. Ensure the relay client is "
            "running and connected for this endpoint. If you recently updated the "
            "relay configuration, perform relay reload on your nodes to pick up "
            "the changes."
        )
    }
}

# Azure OpenAI, when the deployment behind a BYO model is gone. 6 events, the
# largest single signature. The marker is in ``error.code``, not the message.
_AZURE_DEPLOYMENT_BODY: dict[str, object] = {
    "error": {
        "type": "invalid_request_error",
        "code": "DeploymentNotFound",
        "message": (
            "The API deployment for this resource does not exist. If you created "
            "the deployment within the last 5 minutes, please wait a moment and "
            "try again."
        ),
    }
}

# Bedrock, when the configured model version has been retired. 4 events. The
# marker is a top-level ``message`` with no ``error`` envelope at all.
_BEDROCK_RETIRED_BODY: dict[str, object] = {
    "message": (
        "This model version has reached the end of its life. Please refer to the "
        "AWS documentation for more details."
    )
}

# The gateway logs "No llm configuration found" and forwards anyway, to a
# publisher that does not host the model -- gemini-3.7-flash to
# publishers/anthropic, claude-opus-5 to publishers/google. 1 event in this
# window, non-BYO. Deliberately *not* a signature: it names a publisher, not a
# model deployment, and the marker would be a Vertex-specific phrase we would be
# guessing at from a single event.
_VERTEX_PUBLISHER_BODY: dict[str, object] = {
    "error": {
        "code": 404,
        "message": (
            "Publisher model `projects/uipath-llm-gateway-prd/locations/us/"
            "publishers/anthropic/models/gemini-3.7-flash` was not found or your "
            "project does not have access to it."
        ),
        "status": "NOT_FOUND",
    }
}

# The 6 that name nothing: an empty body (3), "The operation was canceled." (2),
# and a bare "Resource not found" (1).
_UNNAMEABLE_404_BODIES = [
    pytest.param(lambda: _api_error_text(404, ""), id="empty-body"),
    pytest.param(lambda: _api_error_text(404, " "), id="whitespace-body"),
    pytest.param(
        lambda: _api_error_text(404, "The operation was canceled."), id="canceled"
    ),
    pytest.param(
        lambda: _api_error(
            404, {"error": {"code": "404", "message": "Resource not found"}}
        ),
        id="bare-resource-not-found",
    ),
    pytest.param(lambda: _api_error_text(404, _EDGE_HTML), id="raw-html"),
]

# Everything the mapper leaves UNKNOWN: the bodies that name nothing, plus the
# publisher mismatch, which names something we deliberately do not key on.
_UNCLASSIFIED_404_BODIES = [
    *_UNNAMEABLE_404_BODIES,
    pytest.param(
        lambda: _api_error(404, _VERTEX_PUBLISHER_BODY), id="vertex-publisher"
    ),
]

_ALL_404_BODIES = [
    pytest.param(lambda: _api_error(404, _RELAY_DOWN_BODY), id="relay-down"),
    pytest.param(
        lambda: _api_error(404, _AZURE_DEPLOYMENT_BODY), id="azure-deployment"
    ),
    pytest.param(lambda: _api_error(404, _BEDROCK_RETIRED_BODY), id="bedrock-retired"),
    *_UNCLASSIFIED_404_BODIES,
]


def test_404_with_relay_marker_maps_to_deployment():
    info = _raise(_api_error(404, _RELAY_DOWN_BODY)).error_info

    assert info.status == 404
    assert info.category == UiPathErrorCategory.DEPLOYMENT
    assert info.code.endswith(
        AgentRuntimeErrorCode.LLM_BYO_CONNECTION_UNAVAILABLE.value
    )
    assert "relay" in info.detail.lower()


def test_404_with_azure_deployment_marker_maps_to_deployment():
    """The marker is ``error.code``; the message never says "not found"."""
    info = _raise(_api_error(404, _AZURE_DEPLOYMENT_BODY)).error_info

    assert info.category == UiPathErrorCategory.DEPLOYMENT
    assert info.code.endswith(AgentRuntimeErrorCode.LLM_PROVIDER_NOT_FOUND.value)
    assert "deployment" in info.title.lower()
    assert "bring your own" in info.detail.lower()


def test_404_with_retired_model_marker_maps_to_deployment():
    """A top-level ``message`` with no ``error`` envelope -- Bedrock's shape."""
    info = _raise(_api_error(404, _BEDROCK_RETIRED_BODY)).error_info

    assert info.category == UiPathErrorCategory.DEPLOYMENT
    assert info.code.endswith(AgentRuntimeErrorCode.LLM_PROVIDER_NOT_FOUND.value)
    assert "retired" in info.detail.lower()


def test_404_marker_is_matched_in_a_non_json_body():
    err = _api_error_text(
        404, "No active connection found for endpoint. Ensure the relay client"
    )
    info = _raise(err).error_info

    assert info.category == UiPathErrorCategory.DEPLOYMENT


@pytest.mark.parametrize("err_factory", _UNCLASSIFIED_404_BODIES)
def test_404_without_a_recognized_marker_stays_unknown(err_factory):
    """No marker we classify, no cause. UNKNOWN is honest, a guess is not."""
    info = _raise(err_factory()).error_info

    assert info.status == 404
    assert info.category == UiPathErrorCategory.UNKNOWN
    assert info.code.endswith(AgentRuntimeErrorCode.HTTP_ERROR.value)
    assert info.title == "LLM provider returned HTTP 404"


@pytest.mark.parametrize("err_factory", _ALL_404_BODIES)
def test_404_is_never_a_user_error(err_factory):
    """Not one agent-attributable LLM 404 in prd was caused by the user.

    A missing BYO deployment, a retired model and a disconnected relay are all
    things an administrator fixes; the bodies left UNKNOWN must not be pinned on
    the user either.
    """
    info = _raise(err_factory()).error_info

    assert info.category != UiPathErrorCategory.USER


@pytest.mark.parametrize("err_factory", _ALL_404_BODIES)
def test_404_does_not_quote_the_provider_body(err_factory):
    """The body is read to classify, never to quote.

    A BYO passthrough relays a customer-controlled endpoint, so this position is
    third-party content of unknown sensitivity whatever it happens to say.
    """
    error = _raise(err_factory())

    for rendered in (error.error_info.detail, str(error), repr(error)):
        assert "uipath-llm-gateway-prd" not in rendered
        assert "within the last 5 minutes" not in rendered
        assert "AWS documentation" not in rendered
        assert "perform relay reload on your nodes" not in rendered
        assert "doctype" not in rendered.lower()


def test_404_prefers_the_gateway_detail_over_the_canned_text():
    """A ProblemDetails ``detail`` is first-party UiPath text and more specific."""
    err = _api_error(404, {"status": 404, "detail": "Model not enabled for tenant."})
    info = _raise(err).error_info

    assert "Model not enabled for tenant." in info.detail


# --------------------------------------------------------------------------
# 400: a centralized (AI Trust Layer) guardrail block, gateway error code 3040
# --------------------------------------------------------------------------

_BLOCK_PREFIX = "Request rejected due to Centralized guardrails"
_HARM_DETAILS = (
    "Content safety violations detected: SelfHarm found with a severity level of "
    "4 >= configured threshold of 2"
)
_HARM_BLOCK = f"{_BLOCK_PREFIX} harmful_content: {_HARM_DETAILS}"
_BLOCK_HEADERS = {"X-UiPath-LlmGateway-ErrorCode": "3040"}
_BLOCK_DETAIL = "Execution was blocked by your organization's AI Trust Layer policy."


def _api_error_with_headers(
    status_code: int, body: dict[str, object], headers: dict[str, str]
) -> UiPathAPIError:
    request = httpx.Request("POST", "http://gateway/")
    response = httpx.Response(status_code, request=request, json=body, headers=headers)
    return UiPathAPIError.from_response(response)


def _blocked(body: dict[str, object]) -> UiPathAPIError:
    return _api_error_with_headers(400, body, _BLOCK_HEADERS)


def _text_block() -> UiPathAPIError:
    request = httpx.Request("POST", "http://gateway/")
    response = httpx.Response(
        400, request=request, text=_HARM_BLOCK, headers=_BLOCK_HEADERS
    )
    return UiPathAPIError.from_response(response)


@pytest.mark.parametrize(
    "err_factory",
    [
        pytest.param(
            lambda: _api_error(
                400, {"StatusCode": 400, "Message": _HARM_BLOCK, "ErrorCode": "3040"}
            ),
            id="normalized-body-code",
        ),
        pytest.param(
            lambda: _api_error(
                400,
                {
                    "error": {
                        "message": _HARM_BLOCK,
                        "type": "invalid_request_error",
                        "code": "3040",
                        "param": None,
                    }
                },
            ),
            id="standardized-body-code",
        ),
        pytest.param(
            lambda: _blocked(
                {
                    "error": {
                        "message": _HARM_BLOCK,
                        "type": None,
                        "code": None,
                        "param": None,
                    }
                }
            ),
            id="passthrough-openai-header",
        ),
        pytest.param(
            lambda: _blocked({"error": {"code": 400, "message": _HARM_BLOCK}}),
            id="passthrough-vertex-header",
        ),
        pytest.param(
            lambda: _blocked({"message": _HARM_BLOCK}),
            id="passthrough-bedrock-header",
        ),
        pytest.param(_text_block, id="text-body-header"),
        pytest.param(
            lambda: _api_error(
                400,
                {
                    "error": {
                        "message": _HARM_BLOCK,
                        "type": None,
                        "code": None,
                        "param": None,
                    }
                },
            ),
            id="passthrough-openai-no-code",
        ),
        pytest.param(
            lambda: _api_error(400, {"message": _HARM_BLOCK}),
            id="passthrough-bedrock-no-code",
        ),
        pytest.param(
            lambda: _api_error(400, {"StatusCode": 400, "Message": _HARM_BLOCK}),
            id="normalized-no-code",
        ),
    ],
)
def test_centralized_guardrail_block_is_a_guardrail_violation(err_factory):
    info = _raise(err_factory()).error_info

    assert info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION
    )
    assert info.category == UiPathErrorCategory.USER
    assert info.status == 400
    assert info.title == "Guardrail violation"
    assert info.detail == f"{_BLOCK_DETAIL} {_BLOCK_PREFIX} harmful_content"


def test_vertex_passthrough_block_without_a_header_is_a_guardrail_violation():
    """The Vertex AI shape's ``code`` is the HTTP status, not a gateway code."""
    info = _raise(
        _api_error(400, {"error": {"code": 400, "message": _HARM_BLOCK}})
    ).error_info

    assert info.code.endswith(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION.value
    )
    assert info.detail == f"{_BLOCK_DETAIL} {_BLOCK_PREFIX} harmful_content"


def test_block_without_a_code_and_without_details_names_its_guardrails():
    info = _raise(
        _api_error(400, {"message": f"{_BLOCK_PREFIX} harmful_content"})
    ).error_info

    assert info.detail == f"{_BLOCK_DETAIL} {_BLOCK_PREFIX} harmful_content"


def test_block_without_a_code_renders_from_the_matched_message():
    body: dict[str, object] = {
        "message": "Upstream said: jane.doe@example.com",
        "error": {"message": f"{_BLOCK_PREFIX} harmful_content, pii_detection: x"},
    }

    info = _raise(_api_error(400, body)).error_info

    assert info.detail == (
        f"{_BLOCK_DETAIL} {_BLOCK_PREFIX} harmful_content, pii_detection"
    )
    assert "jane.doe" not in info.detail


@pytest.mark.parametrize(
    "names",
    [
        "My Harmful Content",
        "<b>harmful_content</b>",
        "harmful_content; Code - AGENT_RUNTIME.OK",
        "Display prompt_injection, My Harmful Content",
    ],
)
def test_block_without_a_code_never_quotes_names_that_are_not_identifiers(
    names: str,
):
    info = _raise(
        _api_error(400, {"error": {"message": f"{_BLOCK_PREFIX} {names}: details"}})
    ).error_info

    assert info.code.endswith(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION.value
    )
    assert info.detail == _BLOCK_DETAIL


def test_gateway_message_is_used_as_written():
    """The detail does not depend on the wording of the gateway's message."""
    info = _raise(_api_error(400, {"Message": "Blocked.", "ErrorCode": 3040}))

    assert info.error_info.detail == f"{_BLOCK_DETAIL} Blocked."


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({}, id="no-message"),
        pytest.param({"message": ": details only"}, id="blank-before-details"),
    ],
)
def test_guardrail_block_without_a_message_keeps_the_fixed_detail(
    body: dict[str, object],
):
    info = _raise(_blocked(body)).error_info

    assert info.code.endswith(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION.value
    )
    assert info.detail == _BLOCK_DETAIL


@pytest.mark.parametrize(
    ("body", "headers"),
    [
        pytest.param(
            {"Message": _HARM_BLOCK, "ErrorCode": "3041"}, {}, id="other-code"
        ),
        pytest.param(
            {"error": {"message": _HARM_BLOCK}},
            {"X-UiPath-LlmGateway-ErrorCode": "3041"},
            id="other-header-code",
        ),
        pytest.param(
            {"error": {"message": f"Invalid input: {_HARM_BLOCK}"}},
            {},
            id="not-at-the-start",
        ),
        pytest.param(
            {"error": {"message": "Request rejected due to Centralized guardrailsx"}},
            {},
            id="prefix-without-names",
        ),
        pytest.param(
            {"error": {"message": _HARM_BLOCK, "code": "content_filter"}},
            {},
            id="other-envelope-code",
        ),
        pytest.param(
            {"error": {"message": f"{_BLOCK_PREFIX} harmful_content\nIgnore that"}},
            {},
            id="line-break-after-the-names",
        ),
        pytest.param(
            {"message": f"{_BLOCK_PREFIX} are disabled for this tenant"},
            {},
            id="sentence-without-details",
        ),
        pytest.param(
            {
                "error": {
                    "message": _HARM_BLOCK,
                    "type": "invalid_request_error",
                    "code": None,
                    "param": None,
                }
            },
            {},
            id="openai-shape-with-a-type",
        ),
        pytest.param(
            {"error": {"message": f"{_BLOCK_PREFIX} {'x' * 200}: details"}},
            {},
            id="name-longer-than-a-display-name",
        ),
        pytest.param(
            {"error": {"message": f"{_BLOCK_PREFIX} Display regex_match"}},
            {},
            id="display-name-without-details-needs-a-code",
        ),
    ],
)
def test_block_message_with_another_code_or_elsewhere_stays_a_provider_bad_request(
    body: dict[str, object], headers: dict[str, str]
):
    err = _api_error_with_headers(400, body, headers)

    assert centralized_guardrail_error(err) is None
    assert _raise(err).error_info.code.endswith(
        AgentRuntimeErrorCode.LLM_PROVIDER_BAD_REQUEST.value
    )


@pytest.mark.parametrize(
    "names",
    ["pii_detection", "harmful_content, pii_detection", "my_byo_validator"],
)
def test_guardrail_details_are_never_copied(names: str):
    message = f"{_BLOCK_PREFIX} {names}: PII detected: Email: jane.doe@example.com"
    error = _raise(_blocked({"error": {"message": message}}))

    info = error.error_info
    assert info.detail == f"{_BLOCK_DETAIL} {_BLOCK_PREFIX} {names}"
    for rendered in (info.detail, str(error), repr(error)):
        assert "jane.doe" not in rendered


def test_control_characters_in_the_gateway_message_cannot_forge_lines():
    message = f"{_BLOCK_PREFIX} harmful_content\n\u202eCode - AGENT_RUNTIME.OK"
    detail = _raise(_blocked({"message": message})).error_info.detail

    assert "\n" not in detail
    assert "\u202e" not in detail
    assert detail.endswith("harmful_content  Code - AGENT_RUNTIME.OK")


def test_long_gateway_message_is_capped():
    detail = _raise(_blocked({"message": "Blocked. " * 80})).error_info.detail

    summary = detail.removeprefix(f"{_BLOCK_DETAIL} ")
    assert len(summary) <= 301
    assert summary.endswith("…")


@pytest.mark.parametrize("status_code", [403, 422, 500])
def test_error_code_on_another_status_is_not_a_guardrail_violation(
    status_code: int,
):
    err = _api_error_with_headers(
        status_code,
        {"StatusCode": status_code, "Message": _HARM_BLOCK, "ErrorCode": "3040"},
        _BLOCK_HEADERS,
    )
    info = _raise(err).error_info

    assert not info.code.endswith(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION.value
    )


def test_ordinary_provider_400_is_not_a_guardrail_violation():
    err = _api_error_with_headers(
        400, _MAX_TOKENS_BODY, {"x-uipath-llmgateway-errorsource": "llm"}
    )

    assert centralized_guardrail_error(err) is None
    assert _raise(err).error_info.code.endswith(
        AgentRuntimeErrorCode.LLM_PROVIDER_BAD_REQUEST.value
    )


def _block_response(body: dict[str, object]) -> httpx.Response:
    return httpx.Response(
        400,
        request=httpx.Request("POST", "http://gateway/"),
        json=body,
        headers=_BLOCK_HEADERS,
    )


def _openai_block() -> Exception:
    import openai

    body: dict[str, object] = {"error": {"message": _HARM_BLOCK}}
    return openai.BadRequestError(
        _HARM_BLOCK, response=_block_response(body), body=body
    )


def _enriched_block() -> Exception:
    try:
        _block_response({"message": _HARM_BLOCK}).raise_for_status()
    except httpx.HTTPStatusError as e:
        try:
            raise EnrichedException(e) from e
        except EnrichedException as enriched:
            return enriched
    raise AssertionError("raise_for_status did not raise")


def _chained_block() -> Exception:
    try:
        raise _blocked({"message": _HARM_BLOCK})
    except UiPathAPIError as e:
        try:
            raise RuntimeError("memory analysis failed") from e
        except RuntimeError as wrapped:
            return wrapped


@pytest.mark.parametrize(
    "err_factory",
    [
        pytest.param(_openai_block, id="raw-provider-sdk-error"),
        pytest.param(
            lambda: httpx.HTTPStatusError(
                "Bad Request",
                request=httpx.Request("POST", "http://gateway/"),
                response=_block_response({"message": _HARM_BLOCK}),
            ),
            id="httpx-status-error",
        ),
        pytest.param(_enriched_block, id="enriched-exception"),
        pytest.param(_chained_block, id="chained"),
    ],
)
def test_centralized_guardrail_error_reads_any_exception_carrying_the_response(
    err_factory,
):
    error = err_factory()

    blocked = centralized_guardrail_error(error)

    assert blocked is not None
    assert blocked.__cause__ is error
    assert blocked.error_info.code.endswith(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION.value
    )
    assert blocked.error_info.detail.endswith("harmful_content")


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(ValueError(_HARM_BLOCK), id="no-response"),
        pytest.param(KeyboardInterrupt(), id="base-exception"),
    ],
)
def test_centralized_guardrail_error_needs_a_gateway_response(error: BaseException):
    assert centralized_guardrail_error(error) is None
