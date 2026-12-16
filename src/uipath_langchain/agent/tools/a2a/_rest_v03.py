"""A2A 0.3 REST conversions for the tool's non-streaming send and poll."""

from base64 import b64encode
from functools import partial
from typing import Any, NoReturn
from urllib.parse import quote

import httpx
import httpx2
from a2a.client import ClientCallContext
from a2a.client.errors import A2AClientError
from a2a.client.transports.http_helpers import get_http_args, send_http_request
from a2a.compat.v0_3 import a2a_v0_3_pb2 as v03
from a2a.compat.v0_3 import conversions, types
from a2a.compat.v0_3.extension_headers import add_legacy_extension_header
from a2a.compat.v0_3.proto_utils import FromProto, ToProto
from a2a.compat.v0_3.rest_transport import CompatRestTransport
from a2a.types import GetTaskRequest, SendMessageRequest, SendMessageResponse, Task
from a2a.utils.errors import (
    JSON_RPC_ERROR_CODE_MAP,
    A2AError,
    MethodNotFoundError,
    TaskNotFoundError,
)
from google.protobuf.json_format import MessageToDict, ParseDict

# The 0.3 REST binding identifies protocol errors by class name.
_ERROR_TYPES = {cls.__name__: cls for cls in JSON_RPC_ERROR_CODE_MAP}


def _raise_http_error(
    error: httpx.HTTPStatusError | httpx2.HTTPStatusError,
    not_found: type[A2AError] = MethodNotFoundError,
) -> NoReturn:
    """Keep typed A2A failures distinct from HTTP failures that polling can retry.

    A 404 without an A2A error type raises ``not_found``.
    """
    try:
        body = error.response.json()
    except (ValueError, RecursionError):
        body = None

    if isinstance(body, dict):
        kind = body.get("type")
        if isinstance(kind, str) and kind in _ERROR_TYPES:
            raise _ERROR_TYPES[kind](body.get("message", str(error))) from error

    status = error.response.status_code
    if status == httpx.codes.NOT_FOUND:
        raise not_found(f"Resource not found: {error.request.url}") from error
    raise A2AClientError(f"HTTP Error {status}: {error}") from error


class _FromProto(FromProto):
    """Keep the original status and file content through the SDK's 0.3 models."""

    @classmethod
    def task_status(cls, status: v03.TaskStatus) -> types.TaskStatus:
        # SDK 1.1.2 drops the timestamp used to detect stale turns and creates
        # an empty message that masks replies in the task's history.
        return types.TaskStatus(
            state=cls.task_state(status.state),
            message=cls.message(status.update) if status.HasField("update") else None,
            timestamp=status.timestamp.ToJsonString()
            if status.HasField("timestamp")
            else None,
        )

    @classmethod
    def file(cls, file: v03.FilePart) -> types.FileWithUri | types.FileWithBytes:
        if file.HasField("file_with_uri"):
            return super().file(file)
        # ProtoJSON has already decoded base64. The SDK's intermediate model
        # expects a base64 string, even when the file is arbitrary binary data.
        return types.FileWithBytes(
            bytes=b64encode(file.file_with_bytes).decode("ascii"),
            mime_type=file.mime_type or None,
            name=file.name or None,
        )


class RestTransportV03(CompatRestTransport):
    """Use the SDK's public HTTP helpers with the corrected 0.3 conversions."""

    async def _request_json(
        self,
        method: str,
        path: str,
        context: ClientCallContext | None,
        *,
        body: dict[str, Any] | None = None,
        params: dict[str, int] | None = None,
        not_found: type[A2AError] = MethodNotFoundError,
    ) -> dict[str, Any]:
        options = get_http_args(context)
        add_legacy_extension_header(options.setdefault("headers", {}))
        request = self.httpx_client.build_request(
            method, f"{self.url}{path}", json=body, params=params, **options
        )
        request.headers["A2A-Version"] = "0.3"
        return await send_http_request(
            self.httpx_client, request, partial(_raise_http_error, not_found=not_found)
        )

    async def send_message(
        self, request: SendMessageRequest, *, context: ClientCallContext | None = None
    ) -> SendMessageResponse:
        params = conversions.to_compat_send_message_request(
            request, request_id=0
        ).params
        body = v03.SendMessageRequest(
            request=ToProto.message(params.message),
            configuration=ToProto.message_send_configuration(params.configuration),
            metadata=ToProto.metadata(params.metadata),
        )
        data = await self._request_json(
            "POST", "/v1/message:send", context, body=MessageToDict(body)
        )
        reply = ParseDict(data, v03.SendMessageResponse(), ignore_unknown_fields=True)
        if reply.HasField("task"):
            return SendMessageResponse(
                task=conversions.to_core_task(_FromProto.task(reply.task))
            )
        if reply.HasField("msg"):
            return SendMessageResponse(
                message=conversions.to_core_message(_FromProto.message(reply.msg))
            )
        return SendMessageResponse()

    async def get_task(
        self, request: GetTaskRequest, *, context: ClientCallContext | None = None
    ) -> Task:
        params = {}
        if request.HasField("history_length"):
            params["historyLength"] = request.history_length
        # A 404 with no A2A error type, such as a google.rpc status, means the task is gone.
        data = await self._request_json(
            "GET",
            f"/v1/tasks/{quote(request.id, safe='')}",
            context,
            params=params,
            not_found=TaskNotFoundError,
        )
        task = ParseDict(data, v03.Task(), ignore_unknown_fields=True)
        return conversions.to_core_task(_FromProto.task(task))
