"""The ``agent.json`` Block action, as a middleware action."""

from dataclasses import dataclass

from uipath.platform.guardrails.decorators import BlockAction

from uipath_langchain.guardrails._configured_reason import ConfiguredReason


@dataclass
class AgentJsonBlockAction(BlockAction, ConfiguredReason):
    """``BlockAction`` whose span records the reason set in ``agent.json``."""

    configured_reason: str | None = None
