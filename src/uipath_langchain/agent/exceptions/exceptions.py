"""Exceptions for the agent graph."""

from enum import Enum

from uipath.runtime.errors import (
    UiPathBaseRuntimeError,
    UiPathErrorCategory,
)

_SHOULD_WRAP_CATEGORIES = {UiPathErrorCategory.SYSTEM, UiPathErrorCategory.UNKNOWN}


def _try_wrap(
    category: UiPathErrorCategory,
    should_wrap: bool | None,
    wrap_prefix: str,
    detail: str,
) -> str:
    if should_wrap is None:
        should_wrap = category in _SHOULD_WRAP_CATEGORIES
    if not should_wrap:
        return detail
    detail = f"{wrap_prefix}\nError Details:\n{detail}"
    return detail


class AgentRuntimeErrorCode(str, Enum):
    """Error codes for exceptions thrown within the agent graph during execution."""

    UNEXPECTED_ERROR = "UNEXPECTED_ERROR"
    HTTP_ERROR = "HTTP_ERROR"
    LICENSE_NOT_AVAILABLE = "LICENSE_NOT_AVAILABLE"
    LLM_PROVIDER_FORBIDDEN = "LLM_PROVIDER_FORBIDDEN"
    LLM_PROVIDER_BAD_REQUEST = "LLM_PROVIDER_BAD_REQUEST"
    LLM_PROVIDER_NOT_FOUND = "LLM_PROVIDER_NOT_FOUND"
    LLM_BYO_CONNECTION_UNAVAILABLE = "LLM_BYO_CONNECTION_UNAVAILABLE"

    # Routing
    ROUTING_ERROR = "ROUTING_ERROR"
    THINKING_LIMIT_EXCEEDED = "THINKING_LIMIT_EXCEEDED"

    # Termination
    TERMINATION_MAX_ITERATIONS = "TERMINATION_MAX_ITERATIONS"
    TERMINATION_LLM_RAISED_ERROR = "TERMINATION_LLM_RAISED_ERROR"
    TERMINATION_GUARDRAIL_VIOLATION = "TERMINATION_GUARDRAIL_VIOLATION"
    TERMINATION_GUARDRAIL_ERROR = "TERMINATION_GUARDRAIL_ERROR"
    TERMINATION_ESCALATION_REJECTED = "TERMINATION_ESCALATION_REJECTED"
    TERMINATION_ESCALATION_ERROR = "TERMINATION_ESCALATION_ERROR"

    # State
    STATE_ERROR = "STATE_ERROR"

    # Input / output validation
    INVALID_ATTACHMENT_ID = "INVALID_ATTACHMENT_ID"
    OUTPUT_VALIDATION_ERROR = "OUTPUT_VALIDATION_ERROR"
    INVALID_STATIC_ARGUMENT = "INVALID_STATIC_ARGUMENT"
    INVALID_INPUT_ARGUMENT = "INVALID_INPUT_ARGUMENT"

    FILE_ERROR = "FILE_ERROR"

    LLM_INVALID_RESPONSE = "LLM_INVALID_RESPONSE"
    TOOL_INVALID_WRAPPER_STATE = "TOOL_INVALID_WRAPPER_STATE"
    TOOL_NEEDS_SIMULATION = "TOOL_NEEDS_SIMULATION"

    # Resources
    CONTEXT_GROUNDING_INDEX_NOT_FOUND = "CONTEXT_GROUNDING_INDEX_NOT_FOUND"
    CONTEXT_GROUNDING_INDEX_INGESTION_IN_PROGRESS = (
        "CONTEXT_GROUNDING_INDEX_INGESTION_IN_PROGRESS"
    )
    ESCALATION_APP_NOT_FOUND = "ESCALATION_APP_NOT_FOUND"
    A2A_NO_COMPATIBLE_INTERFACE = "A2A_NO_COMPATIBLE_INTERFACE"
    STORAGE_BUCKET_NOT_FOUND = "STORAGE_BUCKET_NOT_FOUND"
    ONTOLOGY_INVALID_REFERENCE = "ONTOLOGY_INVALID_REFERENCE"
    ONTOLOGY_NOT_DEPLOYED = "ONTOLOGY_NOT_DEPLOYED"
    ONTOLOGY_SERVICE_UNAVAILABLE = "ONTOLOGY_SERVICE_UNAVAILABLE"
    ONTOLOGY_GROUNDING_UNAVAILABLE = "ONTOLOGY_GROUNDING_UNAVAILABLE"


class AgentStartupErrorCode(str, Enum):
    """Error codes for agent startup errors detected before graph execution."""

    # General configuration errors
    UNEXPECTED_ERROR = "UNEXPECTED_ERROR"

    # HTTP/Network errors
    HTTP_ERROR = "HTTP_ERROR"

    # Package file not found
    FILE_NOT_FOUND = "FILE_NOT_FOUND"

    # LLM configuration errors
    LLM_INVALID_MODEL = "LLM_INVALID_MODEL"

    # Tool configuration errors
    INVALID_TOOL_CONFIG = "INVALID_TOOL_CONFIG"

    # Guardrail configuration errors
    INVALID_GUARDRAIL_CONFIG = "INVALID_GUARDRAIL_CONFIG"

    # Agent configuration errors (agent.json structure)
    INVALID_AGENT_CONFIG = "INVALID_AGENT_CONFIG"

    # Input validation errors (user input doesn't match schema)
    INPUT_VALIDATION_ERROR = "INPUT_VALIDATION_ERROR"


class AgentRuntimeError(UiPathBaseRuntimeError):
    """Custom exception for agent loop runtime errors with structured error information.

    This exception is raised for errors that occur during agent graph execution
    (runtime context). SYSTEM and UNKNOWN category errors are automatically
    wrapped with user-friendly messaging unless should_wrap is explicitly False.

    Args:
        code: Error code identifying the specific type of runtime error
        title: Brief error title for display
        detail: Detailed error message with context
        category: Error category (USER, DEPLOYMENT, SYSTEM, UNKNOWN)
        status: Optional HTTP status code if applicable
        should_wrap: Controls wrapping. None (default) infers from category:
            True for SYSTEM/UNKNOWN, False for USER/DEPLOYMENT.
            Explicit True/False overrides inference.
        include_traceback: Whether to include stack trace in error output.
            Defaults to False for clean user-facing messages.
    """

    _WRAP_PREFIX = "An unexpected error occurred during agent execution, please try again later or contact your Administrator."
    _PREFIX = "AGENT_RUNTIME"

    @staticmethod
    def full_code(code: AgentRuntimeErrorCode) -> str:
        """Return the prefixed error code string, e.g. ``'AGENT_RUNTIME.ROUTING_ERROR'``."""
        return f"AGENT_RUNTIME.{code.value}"

    def __init__(
        self,
        code: AgentRuntimeErrorCode,
        title: str,
        detail: str,
        category: UiPathErrorCategory = UiPathErrorCategory.UNKNOWN,
        status: int | None = None,
        should_wrap: bool | None = None,
        include_traceback: bool = False,
    ):
        detail = _try_wrap(category, should_wrap, self._WRAP_PREFIX, detail)
        super().__init__(
            code.value,
            title,
            detail,
            category,
            status,
            include_traceback=include_traceback,
            prefix="AGENT_RUNTIME",
        )


class AgentStartupError(UiPathBaseRuntimeError):
    """Custom exception for agent startup errors with structured error information.

    This exception is raised for errors that occur during agent initialization
    and setup (config context). SYSTEM and UNKNOWN category errors are automatically
    wrapped with user-friendly messaging unless should_wrap is explicitly False.

    Args:
        code: Error code identifying the specific type of startup error
        title: Brief error title for display
        detail: Detailed error message with context
        category: Error category (USER, DEPLOYMENT, SYSTEM, UNKNOWN)
        status: Optional HTTP status code if applicable
        should_wrap: Controls wrapping. None (default) infers from category:
            True for SYSTEM/UNKNOWN, False for USER/DEPLOYMENT.
            Explicit True/False overrides inference.
        include_traceback: Whether to include stack trace in error output.
            Defaults to False for clean user-facing messages.
    """

    _WRAP_PREFIX = "An unexpected error occurred during agent startup, please try again later or contact your Administrator."
    _PREFIX = "AGENT_STARTUP"

    @staticmethod
    def full_code(code: AgentStartupErrorCode) -> str:
        """Return the prefixed error code string, e.g. ``'AGENT_STARTUP.LLM_INVALID_MODEL'``."""
        return f"AGENT_STARTUP.{code.value}"

    def __init__(
        self,
        code: AgentStartupErrorCode,
        title: str,
        detail: str,
        category: UiPathErrorCategory = UiPathErrorCategory.UNKNOWN,
        status: int | None = None,
        should_wrap: bool | None = None,
        include_traceback: bool = False,
    ):
        detail = _try_wrap(category, should_wrap, self._WRAP_PREFIX, detail)
        super().__init__(
            code.value,
            title,
            detail,
            category,
            status,
            prefix="AGENT_STARTUP",
            include_traceback=include_traceback,
        )


def max_iterations_error(max_iterations: int) -> AgentRuntimeError:
    """The termination error raised when an agent loop exhausts its iteration budget."""
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.TERMINATION_MAX_ITERATIONS,
        title=f"Maximum iterations of '{max_iterations}' reached.",
        detail="Verify the agent's trajectory or consider increasing the max iterations in the agent's settings.",
        category=UiPathErrorCategory.USER,
    )


def llm_raised_error(message: str, details: str) -> AgentRuntimeError:
    """The termination error raised when the model calls the raise_error tool."""
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.TERMINATION_LLM_RAISED_ERROR,
        title=message,
        detail=details,
        category=UiPathErrorCategory.USER,
    )


def tool_needs_simulation_error(tool_name: str, reason: str) -> AgentRuntimeError:
    """The error that ends an evaluation row, as nobody is there to answer the tool."""
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.TOOL_NEEDS_SIMULATION,
        title=f"Tool '{tool_name}' has to be simulated",
        detail=f"{tool_name} {reason}, so it can't run in an evaluation. Simulate it in the dataset.",
        category=UiPathErrorCategory.USER,
    )


def needs_simulation(error: Exception) -> bool:
    return isinstance(
        error, AgentRuntimeError
    ) and error.error_info.code == AgentRuntimeError.full_code(
        AgentRuntimeErrorCode.TOOL_NEEDS_SIMULATION
    )
