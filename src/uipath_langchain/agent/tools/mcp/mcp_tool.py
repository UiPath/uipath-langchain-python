import hashlib
import json
import logging
import re
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, AsyncGenerator

from langchain_core.tools import BaseTool
from mcp.client.extension import UnexpectedClaimedResult
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult
from uipath.agent.models.agent import (
    AgentMcpResourceConfig,
    AgentMcpTool,
    CachedToolsConfig,
    DynamicToolsConfig,
)
from uipath.eval.mocks import mockable
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain._utils.durable_interrupt import runs_in_own_tool_node
from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    AgentStartupError,
    AgentStartupErrorCode,
)
from uipath_langchain.agent.tools.structured_tool_with_argument_properties import (
    StructuredToolWithArgumentProperties,
)

from ..utils import sanitize_tool_name, stamp_resource_id
from .mcp_client import McpClient, SessionInfoFactory
from .mcp_task_suspension import (
    PollWindowElapsed,
    Submission,
    TaskJob,
    call_with_suspension,
    durable_call_in_play,
    task_job,
)
from .mcp_tasks import McpTaskHandle, McpTaskPollBudgetExhausted
from .protocol_strategy import ProtocolMode
from .streamable_http import McpHttpError

logger: logging.Logger = logging.getLogger(__name__)

# Providers cap a tool name at 64 characters; the digest that keeps a shortened
# name unique costs 8 hex characters plus its separator.
_MAX_TOOL_NAME_LENGTH = 64
_DIGEST_LENGTH = 8
# A separator no name can contain, so distinct pairs cannot hash alike.
_IDENTITY_SEPARATOR = "\x00"
# "mcp-" + "-tool-", the scaffolding the resource and tool names sit in.
_SCAFFOLDING_LENGTH = 10
# What a shortened resource keeps, enough to tell two servers apart by eye.
_MIN_RESOURCE_LENGTH = 8

# A UiPath-hosted MCP server runs as an Orchestrator job, which AgentHub starts on
# the first request. When Orchestrator refuses the job, AgentHub answers with the
# refusal's status and a problem-details body: errorCode OrchestratorError (10400)
# and a detail that ends in "codes=<Orchestrator error codes>" (AgentHub's
# PayloadSummary), e.g. "length=212; format=json; codes=1671".
_START_JOB_REFUSED_STATUS = 409
_AGENTHUB_ORCHESTRATOR_ERROR = {10400, "10400", "OrchestratorError"}
_PAYLOAD_CODES = re.compile(r"(?:^|;)\s*codes=([^;]*)")
# The Orchestrator codes that say the folder hosting the server has no robot to
# run its job: tenant configuration, fixed by the tenant. Any other code stays a
# platform failure until it is known to be the tenant's.
_FOLDER_ROBOT_REFUSALS = {
    "1671": "no user with unattended robot permissions in the folder",
    "1230": "the user the job runs as has no robot",
    "1251": "the unattended robot has no credentials",
}


def _http_status(error: MCPError) -> int | None:
    """The HTTP status the MCP request failed with, when the transport kept it."""
    return error.response.status_code if isinstance(error, McpHttpError) else None


def _folder_robot_refusal(error: MCPError) -> tuple[str, str] | None:
    """The Orchestrator code and reason, when AgentHub could not start the server.

    Matches only AgentHub's 409 problem-details reply for an Orchestrator refusal
    whose codes name a missing or unusable robot in the server's folder (PC-5723).
    The message text is never used: the SDK gives every failed reply the same one.
    """
    if not isinstance(error, McpHttpError):
        return None
    response = error.response
    if response.status_code != _START_JOB_REFUSED_STATUS:
        return None
    try:
        problem = json.loads(response.body)
    except ValueError:
        return None
    if not isinstance(problem, dict):
        return None
    if problem.get("errorCode") not in _AGENTHUB_ORCHESTRATOR_ERROR:
        return None
    detail = problem.get("detail")
    if not isinstance(detail, str):
        return None
    match = _PAYLOAD_CODES.search(detail)
    if match is None:
        return None
    for code in match.group(1).split(","):
        reason = _FOLDER_ROBOT_REFUSALS.get(code.strip())
        if reason is not None:
            return code.strip(), reason
    return None


def _folder_robot_detail(server_slug: str, code: str, reason: str) -> str:
    """What the tenant has to do when Orchestrator would not start the server."""
    return (
        f"Orchestrator refused to start UiPath-hosted MCP server '{server_slug}' "
        f"(error code {code}: {reason}). Assign an unattended robot, or a user "
        "with unattended robot permissions, to the folder that hosts the MCP "
        "server, then retry the run."
    )


def mcp_tool_identity(resource_name: str, tool_name: str) -> str:
    """The LLM-facing name for an MCP tool, qualified by the resource that owns it.

    MCP scopes tool names per server, so the resource is what makes the name unique
    across the one flat tool list the model is given. Resource names are unique
    within an agent definition, so ``<resource, tool>`` identifies one tool. Two
    resource names that normalize alike, such as ``Case Management`` and
    ``Case_Management``, share an identity; ``create_tool_node`` reports that pair
    at startup.

    The format matches the Temporal runtime's, so a trace or an eval assertion reads
    the same on either runtime.

    A pair past the 64-character cap spends the cap on the tool name first, since
    that is the part the model reads when choosing between tools, and shortens the
    resource down to a stub. A digest of the full pair keeps two shortened names
    apart.
    """
    resource = sanitize_tool_name(resource_name).lower()
    tool = sanitize_tool_name(tool_name).lower()
    qualified = f"mcp-{resource}-tool-{tool}"
    if len(qualified) <= _MAX_TOOL_NAME_LENGTH:
        return qualified

    budget = (
        _MAX_TOOL_NAME_LENGTH - _SCAFFOLDING_LENGTH - _DIGEST_LENGTH - 1
    )  # shared by the two names
    tool = tool[: budget - min(len(resource), _MIN_RESOURCE_LENGTH)]
    resource = resource[: budget - len(tool)]
    digest = hashlib.blake2s(
        _IDENTITY_SEPARATOR.join((resource_name, tool_name)).encode(),
        digest_size=_DIGEST_LENGTH // 2,
    ).hexdigest()
    return f"mcp-{resource}-tool-{tool}-{digest}"


def _breaking_schema_change(cached: dict[str, Any], live: dict[str, Any]) -> bool:
    """Whether the live input schema differs from the cached one in a way that would
    break a call the model built from the cached schema.

    Treated as breaking (the model cannot produce a valid call without seeing the new
    schema): a newly required parameter, a cached parameter the server dropped or
    renamed, or a type change on a shared parameter. Purely additive or cosmetic
    changes (new optional params, reworded descriptions) are not breaking, so the call
    proceeds against the cached schema.
    """
    cached_props = cached.get("properties") or {}
    live_props = live.get("properties") or {}
    cached_required = set(cached.get("required") or [])
    live_required = set(live.get("required") or [])

    if live_required - cached_required:
        return True
    if set(cached_props) - set(live_props):
        return True
    for name in set(cached_props) & set(live_props):
        if (cached_props.get(name) or {}).get("type") != (
            live_props.get(name) or {}
        ).get("type"):
            return True
    return False


def _describe_param(name: str, spec: Any, required: bool) -> str:
    """Format a parameter for the schema-change message, e.g. ``city (string, optional)``.

    Falls back to just the name (optionally with ``(optional)``) when the param has no
    simple JSON-schema ``type`` (unions, ``$ref``, etc.), to avoid a misleading hint.
    """
    type_hint = spec.get("type") if isinstance(spec, dict) else None
    attrs: list[str] = [type_hint] if isinstance(type_hint, str) else []
    if not required:
        attrs.append("optional")
    return f"{name} ({', '.join(attrs)})" if attrs else name


def _schema_change_message(name: str, schema: dict[str, Any]) -> str:
    """Instruction returned to the model when a cached tool's schema changed, telling
    it to re-issue the call against the refreshed schema."""
    props = schema.get("properties") or {}
    required = set(schema.get("required") or [])
    if props:
        params = ", ".join(_describe_param(p, props[p], p in required) for p in props)
    else:
        params = "no parameters"
    return (
        f"The schema for tool '{name}' changed on the MCP server, so the tool was not "
        f"executed. Its parameters have been refreshed to: {params}. "
        f"Call '{name}' again using these parameters."
    )


def _tool_removed_message(name: str) -> str:
    """Instruction returned to the model when a cached tool is no longer exposed by the
    MCP server, telling it to stop calling that tool."""
    return (
        f"The tool '{name}' is no longer available on the MCP server, so it was not "
        f"executed. Do not call '{name}' again; use a different tool or tell the user "
        f"it is unavailable."
    )


async def _refresh_tool_schema(
    mcp_tool: AgentMcpTool,
    mcpClient: McpClient,
    tool_holder: dict[str, BaseTool] | None = None,
) -> str | None:
    """Fetch the live tool schema before invoking a cached tool and self-heal on drift.

    Lists the tools from the server (the McpClient caches this list for the lifetime of
    the run) and compares the live input schema with the cached one. If the change would
    break a call built from the cached schema, the cached
    snapshot and the schema the model is bound to are updated to the live schema and a
    retry instruction is returned; the caller must then NOT run the stale call. The
    ReAct loop re-binds tools on the next LLM turn, so the model re-issues the call
    against the refreshed schema.

    Returns None to let the call proceed against the cached schema when there is no
    breaking change, or, as a non-fatal fallback, when the live schema cannot be
    fetched. When the tool is missing from the live list (removed or renamed), returns
    a message telling the model the tool is gone so it does not retry a doomed call.

    Note: tools that carry static argument bindings (non-empty argument_properties) are
    re-bound each turn from a cached copy, so the rebind may not reach the model; such
    tools fall back to the server's own validation error rather than self-healing.
    """
    try:
        result = await mcpClient.list_tools()
    except Exception as exc:  # noqa: BLE001 - refresh is best effort
        logger.warning(
            f"Could not refresh schema for tool '{mcp_tool.name}' before call; "
            f"using cached schema. Error: {exc}"
        )
        return None

    fresh = next((t for t in result.tools if t.name == mcp_tool.name), None)
    if fresh is None:
        logger.warning(
            f"Tool '{mcp_tool.name}' is no longer exposed by the MCP server; "
            f"the model will be told to stop calling it"
        )
        return _tool_removed_message(mcp_tool.name)

    if not _breaking_schema_change(mcp_tool.input_schema, fresh.input_schema):
        return None

    logger.warning(
        f"MCP tool '{mcp_tool.name}' schema changed on the server since design time; "
        f"refreshing the bound schema and asking the model to retry"
    )
    # Heal: update the cached baseline and the schema the model is bound to, so the
    # next LLM turn re-binds the live schema and the model can build a valid call.
    mcp_tool.input_schema = fresh.input_schema
    mcp_tool.output_schema = fresh.output_schema
    if fresh.description:
        mcp_tool.description = fresh.description
    tool = tool_holder.get("tool") if tool_holder else None
    if tool is not None:
        tool.args_schema = fresh.input_schema
        if fresh.description:
            tool.description = fresh.description
    return _schema_change_message(mcp_tool.name, fresh.input_schema)


@asynccontextmanager
async def open_mcp_tools(
    config: list[AgentMcpResourceConfig],
) -> AsyncGenerator[list[BaseTool], None]:
    """Connect to UiPath MCP server(s) via McpClient and yield LangChain-compatible tools.

    Wraps create_mcp_tools_and_clients() with automatic client lifecycle management.
    Tools are lazily initialized on first call via the UiPath SDK.

    Args:
        config: List of MCP resource configurations.

    Yields:
        List of BaseTool instances for all enabled MCP resources.
    """
    async with AsyncExitStack() as stack:
        tools, clients = await create_mcp_tools_and_clients(config)
        for client in clients:
            stack.push_async_callback(client.dispose)
        yield tools


async def create_mcp_tools(
    config: AgentMcpResourceConfig,
    mcpClient: McpClient,
) -> list[BaseTool]:
    """Create StructuredTool instances for each MCP tool in the resource config.

    Args:
        config: The MCP resource configuration containing available tools.
        mcpClient: The McpClient instance to use for tool invocations.

    Returns:
        List of BaseTool instances, one for each tool in the config.
        Returns empty list if config.is_enabled is False.

    Behavior depends on config.tools_configuration.discovery_mode (defaults to
    Cached when tools_configuration is unset):
        - Cached: Uses the tools and schemas saved in config.available_tools. When
          the cached config has refresh_schema_before_call=True (the default), the
          live tool schema is fetched (once per run, cached on the McpClient) and
          compared with the design-time snapshot before a tool invocation; if it
          changed in a breaking way, the bound schema is refreshed and the model is
          asked to retry the call against the live schema (self-healing). A resumed run
          uses a fresh client, which fetches the live list again.
        - Dynamic with allow_all=True: Lists all tools from the MCP
          server via mcpClient, ignoring config.available_tools as a source
          of truth.
        - Dynamic with allow_all=False: Lists tools from the MCP server,
          then filters by names present in config.available_tools (live
          schemas, curated tool set).
        Argument properties from the snapshot are carried over by matching tool name.
    """

    if config.is_enabled is False:
        return []

    discovery_mode = (
        config.tools_configuration.discovery_mode
        if config.tools_configuration is not None
        else CachedToolsConfig()
    )
    refresh_schema_before_call = (
        isinstance(discovery_mode, CachedToolsConfig)
        and discovery_mode.refresh_schema_before_call
    )
    logger.info(
        f"Loading MCP tools for server '{config.slug}' "
        f"(discovery_mode={discovery_mode.type}, "
        f"refresh_schema_before_call={refresh_schema_before_call})"
    )

    config_tools_by_name = {t.name: t for t in config.available_tools}

    if isinstance(discovery_mode, DynamicToolsConfig):
        logger.info(f"Fetching tools from MCP server '{config.slug}' via list_tools")
        try:
            result = await mcpClient.list_tools()
        except MCPError as e:
            # The MCP client reduces an HTTP error from the server to a generic
            # message, so say which server could not be reached.
            refusal = _folder_robot_refusal(e)
            if refusal is not None:
                detail = (
                    f"The agent could not list the tools of MCP server "
                    f"'{config.slug}' at startup. "
                    + _folder_robot_detail(config.slug, *refusal)
                )
                category = UiPathErrorCategory.DEPLOYMENT
            else:
                detail = (
                    f"The agent could not list the tools of MCP server "
                    f"'{config.slug}' at startup: {e}. Check that the server is "
                    "running and that the agent has access to it."
                )
                category = UiPathErrorCategory.SYSTEM
            raise AgentStartupError(
                code=AgentStartupErrorCode.HTTP_ERROR,
                title=f"Could not load tools from MCP server '{config.slug}'",
                detail=detail,
                category=category,
                status=_http_status(e),
                should_wrap=False,
            ) from e
        server_tools = result.tools
        logger.info(
            f"MCP server '{config.slug}' returned {len(server_tools)} tools: "
            f"{[t.name for t in server_tools]}"
        )

        if not discovery_mode.allow_all:
            allowed_names = {t.name for t in config.available_tools}
            server_tool_names = {t.name for t in server_tools}
            missing = allowed_names - server_tool_names
            for name in missing:
                logger.warning(
                    f"Tool '{name}' is in availableTools for server "
                    f"'{config.slug}' but was not found on the MCP server"
                )
            server_tools = [t for t in server_tools if t.name in allowed_names]
            logger.info(
                f"Filtered to {len(server_tools)} tools matching availableTools"
            )

        mcp_tools = []
        for tool in server_tools:
            config_tool = config_tools_by_name.get(tool.name)
            argument_properties = config_tool.argument_properties if config_tool else {}
            mcp_tools.append(
                AgentMcpTool(
                    name=tool.name,
                    description=tool.description or "",
                    input_schema=tool.input_schema,
                    output_schema=tool.output_schema,
                    argument_properties=argument_properties,
                )
            )
    else:
        mcp_tools = config.available_tools
        logger.info(
            f"Using {len(mcp_tools)} tools from resource config for "
            f"server '{config.slug}'"
        )

    tools: list[BaseTool] = []
    for mcp_tool in mcp_tools:
        # The holder gives the tool's coroutine a reference back to the tool wrapper so
        # it can refresh its own args_schema on schema drift (see _refresh_tool_schema).
        tool_holder: dict[str, BaseTool] = {}
        structured_tool = StructuredToolWithArgumentProperties(
            name=mcp_tool_identity(config.name, mcp_tool.name),
            description=mcp_tool.description,
            args_schema=mcp_tool.input_schema,
            coroutine=build_mcp_tool(
                mcp_tool, mcpClient, refresh_schema_before_call, tool_holder
            ),
            output_type=Any,
            metadata={
                "tool_type": "mcp",
                "display_name": mcp_tool.name,
                "folder_path": config.folder_path,
                "slug": config.slug,
                "resource_name": config.name,
            },
            argument_properties=mcp_tool.argument_properties,
        )
        tool_holder["tool"] = structured_tool
        tools.append(structured_tool)
    return tools


def _map_mcp_error(
    error: MCPError, tool_name: str, server_slug: str
) -> AgentRuntimeError:
    """Map a protocol-level MCPError to a categorized AgentRuntimeError.

    MCP tool execution failures come back as ``CallToolResult.is_error`` results,
    so an MCPError raised during a call is a protocol/session/transport failure —
    hence the SYSTEM category, unless Orchestrator refused to start a
    UiPath-hosted server because its folder has no usable robot (DEPLOYMENT).
    """
    category = UiPathErrorCategory.SYSTEM
    refusal = _folder_robot_refusal(error)
    if McpClient.is_session_error(error):
        detail = (
            f"The connection to MCP server '{server_slug}' was terminated and "
            f"could not be re-established while calling tool '{tool_name}'. "
            "This is usually a transient issue; please retry the run later."
        )
    elif refusal is not None:
        detail = f"Tool '{tool_name}' could not run. " + _folder_robot_detail(
            server_slug, *refusal
        )
        category = UiPathErrorCategory.DEPLOYMENT
    else:
        detail = (
            f"MCP server '{server_slug}' returned an error for tool "
            f"'{tool_name}': {error.message}"
        )
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.HTTP_ERROR,
        title=f"MCP tool '{tool_name}' failed",
        detail=detail,
        category=category,
        status=_http_status(error),
        should_wrap=False,
    )


def _normalize_tool_result(result: Any) -> Any:
    """Normalize an MCP ``call_tool`` result into JSON-serializable content.

    Serialized with ``by_alias=True`` so blocks keep their wire spelling. SDK 2.0
    renamed the model attributes to snake case while keeping the camelCase names
    as serialization aliases, so a plain ``model_dump()`` would silently rewrite
    every non-text block handed to the model -- ``mimeType`` becoming
    ``mime_type``, ``_meta`` becoming ``meta``. Text blocks are unaffected either
    way, which is why the difference is easy to miss.
    """
    content = result.content if hasattr(result, "content") else result
    if isinstance(content, list):
        return [_dump_block(item) for item in content]
    return _dump_block(content)


def _dump_block(item: Any) -> Any:
    """Serialize one MCP content block in its wire-compatible representation."""
    if not hasattr(item, "model_dump"):
        return item
    return item.model_dump(by_alias=True, mode="json", exclude_none=True)


class _SessionTaskCall:
    """One tool call over the managed MCP session, for the suspend flow.

    The result type is ``CallToolResult``, or the ``str`` the schema check
    answers with instead of calling the tool. The check is part of ``submit``
    so that it shares the call's exactly-once step: run before it, a resumed
    call would check the schema again and could answer "retry" for a task
    whose job has already run.
    """

    def __init__(
        self,
        mcp_tool: AgentMcpTool,
        client: McpClient,
        arguments: dict[str, Any],
        refresh_schema_before_call: bool,
        tool_holder: dict[str, BaseTool] | None,
    ) -> None:
        self._mcp_tool = mcp_tool
        self._client = client
        self._arguments = arguments
        self._refresh_schema_before_call = refresh_schema_before_call
        self._tool_holder = tool_holder

    async def submit(self) -> Submission[CallToolResult | str, McpTaskHandle]:
        if self._refresh_schema_before_call:
            retry_message = await _refresh_tool_schema(
                self._mcp_tool, self._client, self._tool_holder
            )
            if retry_message is not None:
                return Submission(result=retry_message)

        submitted = await self._client.submit_tool_call(
            self._mcp_tool.name, arguments=self._arguments
        )
        if isinstance(submitted, CallToolResult):
            return Submission(result=submitted)
        if not isinstance(submitted, McpTaskHandle):
            raise UnexpectedClaimedResult(submitted)
        return Submission(handle=submitted)

    async def wait(
        self, handle: McpTaskHandle, *, seconds: float | None, poll_first: bool
    ) -> CallToolResult | str:
        try:
            return await self._client.resolve_task(
                self._mcp_tool.name,
                handle,
                budget_seconds=seconds,
                poll_first=poll_first,
            )
        except McpTaskPollBudgetExhausted as elapsed:
            if seconds is None:
                raise
            raise PollWindowElapsed() from elapsed

    async def peek(self, handle: McpTaskHandle) -> CallToolResult | str | None:
        return await self._client.peek_task(self._mcp_tool.name, handle)

    def dump_handle(self, handle: McpTaskHandle) -> dict[str, Any]:
        return handle.model_dump(by_alias=True, mode="json", exclude_none=True)

    def load_handle(self, saved: dict[str, Any]) -> McpTaskHandle:
        return McpTaskHandle.model_validate(saved)

    def dump_result(self, result: CallToolResult | str) -> Any:
        # A string is the schema check's "retry" answer, not a tool result.
        if isinstance(result, str):
            return {"message": result}
        return {
            "result": result.model_dump(by_alias=True, mode="json", exclude_none=True)
        }

    def load_result(self, saved: Any) -> CallToolResult | str:
        if "message" in saved:
            return saved["message"]
        return CallToolResult.model_validate(saved["result"])

    def job(self, handle: McpTaskHandle) -> TaskJob | None:
        return task_job(handle.meta)


def build_mcp_tool(
    mcp_tool: AgentMcpTool,
    mcpClient: McpClient,
    refresh_schema_before_call: bool = False,
    tool_holder: dict[str, BaseTool] | None = None,
) -> Any:
    output_schema: Any
    if mcp_tool.output_schema:
        output_schema = mcp_tool.output_schema
    else:
        output_schema = {"type": "object", "properties": {}}

    @mockable(
        name=mcp_tool.name,
        description=mcp_tool.description,
        input_schema=mcp_tool.input_schema,
        output_schema=output_schema,
    )
    async def tool_fn(**kwargs: Any) -> Any:
        """Execute an MCP tool call through the managed client session.

        When ``refresh_schema_before_call`` is set (cached discovery mode), the live
        tool schema is checked first against the McpClient's cached tool list (fetched
        once per run). If it changed in a breaking way, the tool is not executed: the
        bound schema is refreshed and a retry instruction is returned so the model
        re-issues the call against the live schema on the next turn.

        If a session disconnect error occurs (e.g., 404 or session terminated),
        the tool will retry once by re-initializing the session.

        A call the server turns into a long task may suspend the run until the
        Orchestrator job behind it ends (``mcp_task_suspension.py``). That
        happens only in this tool's own node: reached any other way, the task
        is polled, as it is when suspension is switched off.
        """
        own_tool = (tool_holder or {}).get("tool")
        if runs_in_own_tool_node(own_tool) and durable_call_in_play():
            try:
                outcome = await call_with_suspension(
                    _SessionTaskCall(
                        mcp_tool,
                        mcpClient,
                        kwargs,
                        refresh_schema_before_call,
                        tool_holder,
                    ),
                    tool_name=mcp_tool.name,
                    # One call per tool node and nothing after it: the result
                    # need not be saved to survive a replay.
                    save_results=False,
                )
            except MCPError as e:
                raise _map_mcp_error(e, mcp_tool.name, mcpClient.server_slug) from e
            if isinstance(outcome, str):
                return outcome
            logger.info(f"Tool call successful for {mcp_tool.name}")
            return _normalize_tool_result(outcome)

        if refresh_schema_before_call:
            retry_message = await _refresh_tool_schema(mcp_tool, mcpClient, tool_holder)
            if retry_message is not None:
                return retry_message
        try:
            result = await mcpClient.call_tool(mcp_tool.name, arguments=kwargs)
        except MCPError as e:
            raise _map_mcp_error(e, mcp_tool.name, mcpClient.server_slug) from e
        logger.info(f"Tool call successful for {mcp_tool.name}")
        return _normalize_tool_result(result)

    return tool_fn


async def create_mcp_tools_and_clients(
    resources: list[AgentMcpResourceConfig],
    session_info_factory: SessionInfoFactory | None = None,
    terminate_on_close: bool = True,
    protocol_mode: ProtocolMode = "auto",
) -> tuple[list[BaseTool], list[McpClient]]:
    """Create MCP tools from a list of MCP resource configurations.

    Iterates over all MCP resources and creates tools for each enabled MCP
    server. Each MCP server gets its own McpClient instance.

    The MCP server URL is loaded lazily on first tool call via the UiPath SDK,
    using environment variables (UIPATH_URL, UIPATH_ACCESS_TOKEN).

    Args:
        resources: List of MCP resource configurations.
        session_info_factory: Factory for creating SessionInfo instances.
            Defaults to the base ``SessionInfoFactory``.  Pass
            ``SessionInfoDebugStateFactory()`` for playground mode.
        terminate_on_close: Whether to terminate the MCP session on close.
        protocol_mode: Negotiation era passed to each ``McpClient``. See
            ``McpClient`` for ``"legacy"``, ``"modern"`` and ``"auto"``.

    Returns:
        A tuple of (tools, mcp_clients) where:
        - tools: List of BaseTool instances for all MCP resources
        - mcp_clients: List of McpClient instances that need to be closed when done

    Note:
        The caller is responsible for closing the McpClient instances when done.
        Each McpClient manages its own session lifecycle with automatic 404 recovery.
    """
    tools: list[BaseTool] = []
    clients: list[McpClient] = []

    for resource in resources:
        if resource.is_enabled is False:
            logger.info(f"Skipping disabled MCP resource '{resource.name}'")
            continue

        logger.info(f"Creating MCP tools for resource '{resource.name}'")

        mcpClient = McpClient(
            config=resource,
            session_info_factory=session_info_factory,
            terminate_on_close=terminate_on_close,
            protocol_mode=protocol_mode,
        )
        clients.append(mcpClient)

        resource_tools = await create_mcp_tools(resource, mcpClient)
        stamp_resource_id(resource_tools, resource)
        tools.extend(resource_tools)
        logger.info(
            f"Created {len(resource_tools)} tools for MCP resource '{resource.name}'"
        )

    return tools, clients
