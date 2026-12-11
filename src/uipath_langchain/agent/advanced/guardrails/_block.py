"""The ``agent.json`` Block action, as a middleware action."""

from dataclasses import dataclass

from uipath.platform.guardrails.decorators import BlockAction

from uipath_langchain.guardrails.middlewares._spans import ConfiguredReason


@dataclass
class AgentJsonBlockAction(BlockAction, ConfiguredReason):
    """``BlockAction`` whose span records the reason set in ``agent.json``."""

    configured_reason: str | None = None


AgentJsonBlockAction.__name__ = BlockAction.__name__
AgentJsonBlockAction.__qualname__ = BlockAction.__qualname__
