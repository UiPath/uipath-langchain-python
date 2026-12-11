"""Business rule tool creation for UiPath Business Rules evaluation."""

from typing import Any

from langchain_core.tools import StructuredTool
from uipath.agent.models.agent import AgentBusinessRuleToolResourceConfig
from uipath.eval.mocks import mockable
from uipath.platform import UiPath
from uipath.platform.business_rules import (
    BusinessRuleDecision,
    BusinessRuleRunResult,
    BusinessRuleStatus,
)
from uipath.platform.errors import EnrichedException
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    raise_for_enriched,
)
from uipath_langchain.agent.react.jsonschema_pydantic_converter import (
    create_model,
    create_output_model,
)
from uipath_langchain.agent.tools.structured_tool_with_argument_properties import (
    StructuredToolWithArgumentProperties,
)

from .utils import SOLUTION_LOCAL_FOLDER_PLACEHOLDERS, sanitize_tool_name

_EVALUATE_ERRORS: dict[tuple[int, str | None], tuple[str, UiPathErrorCategory]] = {
    (404, None): (
        "Could not find business rule '{rule}' for tool '{tool}'. Please check that the rule is "
        "deployed in the configured folder.",
        UiPathErrorCategory.USER,
    ),
    (400, None): (
        "Business rule '{rule}' rejected the input sent by tool '{tool}'. Server message: {message}",
        UiPathErrorCategory.USER,
    ),
    (403, None): (
        "Not allowed to run business rule '{rule}' for tool '{tool}'. Please check the folder "
        "permissions. Server message: {message}",
        UiPathErrorCategory.USER,
    ),
}


def _failed_decision_messages(decisions: list[BusinessRuleDecision]) -> list[str]:
    return [
        f"{decision.decision_name or 'decision'}: {decision.error.message or decision.error.code}"
        for decision in decisions
        if decision.error is not None
    ]


def _explain_why_nothing_evaluated(result: BusinessRuleRunResult, rule: str) -> str:
    # `errors` fail the input as a whole, so they explain the run better than any decision does.
    reasons = [
        error.message or error.code for error in result.errors
    ] or _failed_decision_messages(result.decisions)
    if result.top_level_error:
        reasons.insert(0, result.top_level_error)
    joined = "; ".join(reason for reason in reasons if reason)
    return f"Business rule '{rule}' evaluated no decision" + (
        f": {joined}" if joined else "."
    )


def _decisions_keyed_by_name(result: BusinessRuleRunResult) -> dict[str, Any]:
    """Matches the decision-keyed object the stored output schema declares.

    A decision that errored keeps its slot and carries the error instead of outputs, so a partial
    run stays readable without a reserved top-level key that a decision name could collide with.
    """
    output: dict[str, Any] = {}
    for decision in result.decisions:
        key = decision.decision_name or ""
        if decision.error is not None:
            output[key] = {
                "error": {
                    "code": decision.error.code,
                    "message": decision.error.message,
                }
            }
        else:
            output[key] = decision.outputs
    return output


def create_business_rule_tool(
    resource: AgentBusinessRuleToolResourceConfig,
) -> StructuredTool:
    """Evaluate a deployed business rule. A direct call, so the graph never suspends."""
    tool_name: str = sanitize_tool_name(resource.name)
    rule_name = resource.properties.business_rule_name or resource.name
    # Only the folder the tool names, and only when it names a real one. The designer stores a
    # sentinel for a rule that lives in the solution, because its folder is not known until the
    # solution is deployed; both packagers drop it from the bindings, and sending it here would have
    # the service look up a folder called "solution_folder". Deliberately not defaulted to the
    # agent's folder either: naming any folder tells the service to run a deployed rule, which would
    # stop a debug session reaching the undeployed rule in the solution being debugged. Left unset,
    # the service routes to that rule during a debug run and otherwise falls back to the execution
    # folder itself.
    folder_path = resource.properties.folder_path
    if folder_path in SOLUTION_LOCAL_FOLDER_PLACEHOLDERS:
        folder_path = None
    version = resource.properties.version
    decision_names = resource.properties.decision_names

    input_model: Any = create_model(resource.input_schema)
    output_model: Any = create_output_model(resource.output_schema, resource.name)

    @mockable(
        name=resource.name,
        description=resource.description,
        input_schema=input_model.model_json_schema(),
        output_schema=output_model.model_json_schema(),
        example_calls=resource.properties.example_calls,
    )
    async def evaluate_business_rule(**kwargs: Any) -> dict[str, Any]:
        input_arguments = input_model.model_validate(kwargs).model_dump(mode="json")

        try:
            result = await UiPath().business_rules.run_async(
                rule_name,
                input_arguments,
                version=version,
                decision_names=decision_names,
                folder_path=folder_path,
            )
        except EnrichedException as e:
            raise_for_enriched(
                e,
                _EVALUATE_ERRORS,
                title=f"Failed to execute tool '{resource.name}'",
                tool=resource.name,
                rule=rule_name,
            )
            raise

        # Nothing was evaluated, so there is no partial answer worth returning: fault the step with
        # the reason rather than hand the model an object of errors to interpret.
        if (
            result.top_level_error
            or result.errors
            or result.status is BusinessRuleStatus.ALL_FAILED
        ):
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.INVALID_INPUT_ARGUMENT,
                title=f"Failed to execute tool '{resource.name}'",
                detail=_explain_why_nothing_evaluated(result, rule_name),
                category=UiPathErrorCategory.USER,
            )

        # PartialSuccess reaches here: the decisions that did evaluate are returned, and the ones
        # that failed carry their error, so the model can use what it has or ask for a correction.
        return _decisions_keyed_by_name(result)

    return StructuredToolWithArgumentProperties(
        name=tool_name,
        description=resource.description,
        args_schema=input_model,
        coroutine=evaluate_business_rule,
        output_type=output_model,
        metadata={
            "tool_type": "business_rule",
            "display_name": rule_name,
            "folder_path": folder_path,
            "decision_names": decision_names,
            "args_schema": input_model,
            "output_schema": output_model,
        },
        argument_properties=resource.argument_properties,
    )
