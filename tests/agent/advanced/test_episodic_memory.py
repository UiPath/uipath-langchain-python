"""Episodic memory (recall from the agent's memory space) on the advanced graphs.

The wrapper searches the memory space before the agent starts, keeps the
``systemPromptInjection`` in graph state and appends it to the system prompt of
every model call, the way the standard agent appends it.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from deepagents.backends.filesystem import FilesystemBackend
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from uipath.agent.models.agent import AdvancedAgentBuiltInToolSettings

from uipath_langchain.agent.advanced import (
    FILE_TOOL_NAMES,
    ResolvedBuiltInTools,
    resolve_built_in_tools,
)
from uipath_langchain.agent.advanced.agent import (
    create_advanced_agent_graph,
    create_conversational_advanced_agent_graph,
)
from uipath_langchain.agent.advanced.types import AdvancedAgentGraphState
from uipath_langchain.agent.react.types import MemoryConfig

_RECALL = "uipath_langchain.agent.advanced.agent.recall_memory_injection"
_EXAMPLES = "\n\nEXAMPLE-FROM-FEEDBACK"


class _Input(BaseModel):
    task: str


class _Output(BaseModel):
    result: str = ""


class _ConversationalInput(BaseModel):
    messages: list[Any] = Field(default_factory=list)
    tenant: str = ""


class _RecordingModel(GenericFakeChatModel):
    """Records the messages of every call, so the system prompt can be checked."""

    model_name: str = "test-model-episodic-memory"
    calls: list[list[BaseMessage]]

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        return {"ls_provider": "openai", "ls_model_name": self.model_name}

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "_RecordingModel":
        return self

    def _generate(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> ChatResult:
        self.calls.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


@tool
def ask_manager(question: str) -> str:
    """Escalate a question to the account manager."""
    return str(interrupt({"question": question}))


def _recording_model(*replies: AIMessage) -> _RecordingModel:
    messages = list(replies) or [AIMessage(content="done")] * 5
    return _RecordingModel(messages=iter(messages), calls=[])


def _system_prompt(messages: list[BaseMessage]) -> str:
    return "".join(
        block["text"]
        for message in messages
        if isinstance(message, SystemMessage)
        for block in message.content_blocks
        if block["type"] == "text"
    )


def _memory_config() -> MemoryConfig:
    return MemoryConfig(
        memory_space_id="space-1",
        memory_space_name="Account Desk",
        field_weights={"task": 1.0},
    )


def _no_edit_file() -> ResolvedBuiltInTools:
    settings: dict[str, AdvancedAgentBuiltInToolSettings] = {
        name: AdvancedAgentBuiltInToolSettings.model_validate({"enabled": True})
        for name in FILE_TOOL_NAMES
    }
    settings["edit_file"] = AdvancedAgentBuiltInToolSettings.model_validate(
        {"enabled": False}
    )
    return resolve_built_in_tools(settings)


def _autonomous_graph(
    model: BaseChatModel,
    backend: Any,
    episodic_memory: MemoryConfig | None = None,
    **kwargs: Any,
) -> Any:
    return create_advanced_agent_graph(
        model=model,
        system_prompt="You are a desk assistant.",
        backend=backend,
        response_format=None,
        input_schema=_Input,
        output_schema=_Output,
        build_user_message=lambda args: args.get("task", ""),
        episodic_memory=episodic_memory,
        **{"tools": [], **kwargs},
    )


def _structured_inner() -> Any:
    """A stand-in deep agent that answers at once with a structured response."""

    def respond(state: AdvancedAgentGraphState) -> dict[str, Any]:
        return {"structured_response": {"result": "ok"}}

    inner = StateGraph(AdvancedAgentGraphState)
    inner.add_node("respond", respond)
    inner.add_edge(START, "respond")
    inner.add_edge("respond", END)
    return inner.compile()


class TestAutonomousRecall:
    """Recall runs once before the agent; the examples reach every model call."""

    async def test_examples_are_appended_to_the_system_prompt(
        self, tmp_path: Path
    ) -> None:
        model = _recording_model()
        recall = AsyncMock(return_value=_EXAMPLES)
        with patch(_RECALL, recall):
            graph = _autonomous_graph(
                model,
                FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
                _memory_config(),
            ).compile()
            await graph.ainvoke({"task": "refund for ACME"})

        recall.assert_awaited_once()
        assert recall.await_args_list[0].args[1] == {"task": "refund for ACME"}
        prompt = _system_prompt(model.calls[0])
        assert prompt.startswith("You are a desk assistant.")
        assert _EXAMPLES in prompt
        assert not (tmp_path / "memory-space").exists()

    async def test_examples_follow_the_agent_prompt_ahead_of_skills_and_memory(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "memory").mkdir()
        (tmp_path / "memory" / "MEMORY.md").write_text("AGENT-NOTES")
        skill = tmp_path / "skills" / "refunds"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            "---\nname: refunds\ndescription: Handle refunds.\n---\nSteps.\n"
        )
        model = _recording_model()
        with patch(_RECALL, AsyncMock(return_value=_EXAMPLES)):
            graph = _autonomous_graph(
                model,
                FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
                _memory_config(),
                skills=["/skills/"],
            ).compile()
            await graph.ainvoke({"task": "refund for ACME"})

        prompt = _system_prompt(model.calls[0])
        assert prompt.startswith("You are a desk assistant." + _EXAMPLES)
        skills_at = prompt.index("## Skills System")
        memory_at = prompt.index("<agent_memory>")
        assert len("You are a desk assistant." + _EXAMPLES) <= skills_at < memory_at

    async def test_no_match_leaves_the_system_prompt_unchanged(
        self, tmp_path: Path
    ) -> None:
        baseline, recalled = _recording_model(), _recording_model()
        backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
        await _autonomous_graph(baseline, backend).compile().ainvoke({"task": "x"})
        with patch(_RECALL, AsyncMock(return_value="")):
            graph = _autonomous_graph(recalled, backend, _memory_config()).compile()
            await graph.ainvoke({"task": "x"})

        assert _system_prompt(recalled.calls[0]) == _system_prompt(baseline.calls[0])

    async def test_examples_do_not_need_a_workspace(self) -> None:
        model = _recording_model()
        with patch(_RECALL, AsyncMock(return_value=_EXAMPLES)):
            graph = _autonomous_graph(model, None, _memory_config()).compile()
            await graph.ainvoke({"task": "refund for ACME"})

        assert _EXAMPLES in _system_prompt(model.calls[0])

    async def test_examples_stay_without_write_tools(self, tmp_path: Path) -> None:
        model = _recording_model()
        with patch(_RECALL, AsyncMock(return_value=_EXAMPLES)):
            graph = _autonomous_graph(
                model,
                FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
                _memory_config(),
                built_in_tools=_no_edit_file(),
            ).compile()
            await graph.ainvoke({"task": "refund for ACME"})

        prompt = _system_prompt(model.calls[0])
        assert _EXAMPLES in prompt
        assert "<agent_memory>" not in prompt

    async def test_examples_survive_a_resume_without_a_second_search(
        self, tmp_path: Path
    ) -> None:
        model = _recording_model(
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "ask_manager", "args": {"question": "ok?"}, "id": "c1"}
                ],
            ),
            AIMessage(content="done"),
        )
        saver = InMemorySaver()
        config: Any = {"configurable": {"thread_id": "t1"}}
        recall = AsyncMock(return_value=_EXAMPLES)
        with patch(_RECALL, recall):
            first = _autonomous_graph(
                model,
                FilesystemBackend(root_dir=tmp_path / "run-1", virtual_mode=True),
                _memory_config(),
                tools=[ask_manager],
            ).compile(checkpointer=saver)
            suspended = await first.ainvoke({"task": "refund for ACME"}, config)
            # A resumed job rebuilds the graph over a fresh workspace.
            resumed = _autonomous_graph(
                model,
                FilesystemBackend(root_dir=tmp_path / "run-2", virtual_mode=True),
                _memory_config(),
                tools=[ask_manager],
            ).compile(checkpointer=saver)
            await resumed.ainvoke(Command(resume="approved"), config)

        assert "__interrupt__" in suspended
        recall.assert_awaited_once()
        assert len(model.calls) == 2
        assert all(_EXAMPLES in _system_prompt(call) for call in model.calls)

    async def test_searches_the_raw_input_before_attachments_are_downloaded(
        self,
    ) -> None:
        order: list[str] = []

        async def recall(*args: Any, **kwargs: Any) -> str:
            order.append("recall")
            return ""

        async def resolve(
            backend: Any, paths: list[str], args: dict[str, Any]
        ) -> dict[str, Any]:
            order.append("resolve_attachments")
            return args

        prefix = "uipath_langchain.agent.advanced.agent"
        with (
            patch(_RECALL, side_effect=recall),
            patch(f"{prefix}.get_job_attachment_paths", return_value=["$.task"]),
            patch(f"{prefix}.get_job_attachments", return_value=[]),
            patch(f"{prefix}.resolve_input_attachments", side_effect=resolve),
            patch(f"{prefix}._create_deep_agent", return_value=_structured_inner()),
        ):
            graph = _autonomous_graph(
                MagicMock(spec=BaseChatModel), None, _memory_config()
            ).compile()
            await graph.ainvoke({"task": "refund for ACME"})

        assert order == ["recall", "resolve_attachments"]

    async def test_without_episodic_memory_nothing_is_recalled(self) -> None:
        recall = AsyncMock(return_value="unused")
        with (
            patch(_RECALL, recall),
            patch(
                "uipath_langchain.agent.advanced.agent._create_deep_agent",
                return_value=_structured_inner(),
            ),
        ):
            graph = _autonomous_graph(MagicMock(spec=BaseChatModel), None).compile()
            await graph.ainvoke({"task": "refund for ACME"})

        recall.assert_not_awaited()


class TestConversationalRecall:
    """Each exchange recalls on its declared input and replaces the examples."""

    async def test_each_exchange_sends_only_its_own_examples(self) -> None:
        model = _recording_model()
        saver = InMemorySaver()
        config: Any = {"configurable": {"thread_id": "t1"}}
        recall = AsyncMock(side_effect=[_EXAMPLES, ""])
        with patch(_RECALL, recall):
            graph = create_conversational_advanced_agent_graph(
                model=model,
                tools=[],
                system_prompt="sys",
                backend=None,
                input_schema=_ConversationalInput,
                episodic_memory=_memory_config(),
            ).compile(checkpointer=saver)
            first = [HumanMessage(content="hi", id="u1")]
            await graph.ainvoke({"messages": first, "tenant": "finance"}, config)
            second = [*first, AIMessage(content="done", id="a1")]
            second.append(HumanMessage(content="again", id="u2"))
            await graph.ainvoke({"messages": second, "tenant": "finance"}, config)

        assert recall.await_count == 2
        assert recall.await_args_list[0].args[1] == {"tenant": "finance"}
        assert _EXAMPLES in _system_prompt(model.calls[0])
        assert _EXAMPLES not in _system_prompt(model.calls[-1])
