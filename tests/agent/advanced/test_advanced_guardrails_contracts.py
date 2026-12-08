"""Contract tests for the shared middleware internals the advanced-agent guardrails use."""

import inspect
import re

import pytest

from uipath_langchain.agent.advanced.guardrails._custom import (
    AgentJsonCustomGuardrailMiddleware,
)
from uipath_langchain.agent.advanced.guardrails._middleware import (
    AgentJsonGuardrailMiddleware,
)
from uipath_langchain.guardrails.middlewares._base import (
    BuiltInGuardrailMiddlewareMixin,
)

_CALLED_METHODS = {
    "_build_scope_instances",
    "_extract_tool_input_data",
    "_resolve_tool_names",
}


def _overrides() -> list[tuple[type, str]]:
    return [
        (cls, name)
        for cls in (
            AgentJsonGuardrailMiddleware,
            AgentJsonCustomGuardrailMiddleware,
        )
        for name, value in vars(cls).items()
        if name.startswith("_") and not name.startswith("__") and callable(value)
    ]


@pytest.mark.parametrize(
    ("cls", "name"), _overrides(), ids=lambda v: getattr(v, "__name__", v)
)
def test_each_override_matches_a_mixin_method(cls: type, name: str) -> None:
    base = getattr(BuiltInGuardrailMiddlewareMixin, name, None)
    assert base is not None, f"{name} is no longer a mixin method"
    assert list(inspect.signature(getattr(cls, name)).parameters) == list(
        inspect.signature(base).parameters
    )


@pytest.mark.parametrize("name", sorted({n for _, n in _overrides()}))
def test_the_mixin_still_calls_each_overridden_method(name: str) -> None:
    source = inspect.getsource(BuiltInGuardrailMiddlewareMixin)
    calls = len(re.findall(rf"\w\.{name}\b", source))
    assert calls > 0, f"the mixin no longer calls {name}"


@pytest.mark.parametrize("name", sorted(_CALLED_METHODS))
def test_each_called_mixin_method_still_exists(name: str) -> None:
    assert callable(getattr(BuiltInGuardrailMiddlewareMixin, name, None))
