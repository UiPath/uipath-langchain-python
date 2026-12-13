"""Tests for projecting a run's attachments into guardrail attachment references."""

import uuid
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel
from uipath.platform.attachments import Attachment
from uipath.platform.guardrails import BuiltInValidatorGuardrail
from uipath.platform.guardrails.guardrails import EnumParameterValue

from uipath_langchain.agent.attachments.job_attachments import guardrail_references
from uipath_langchain.agent.react.guardrails._attachment_refs import (
    _MAX_ATTACHMENTS,
    _resolve_attachments,
    resolve_guardrail_attachments,
    resolve_referenced_attachments,
)
from uipath_langchain.agent.react.types import (
    AgentGuardrailsGraphState,
    InnerAgentGuardrailsGraphState,
)

_UUID = "7f2c1e44-0b3a-4a1e-9d55-2f9a1c3b8e10"


def _judge() -> MagicMock:
    """A judge scoped to text and files, so the run's files are in scope."""
    return _scoped_judge("Both")


def _scoped_judge(
    detection_scope: str | None, parameter_id: str = "detectionScope"
) -> MagicMock:
    """A judge guardrail carrying the ``detectionScope`` parameter the designer writes.

    ``detection_scope=None`` carries no ``detectionScope`` parameter at all.
    """
    guardrail = MagicMock(spec=BuiltInValidatorGuardrail)
    guardrail.name = "Example"
    guardrail.validator_type = "llm_as_judge"
    guardrail.validator_parameters = (
        []
        if detection_scope is None
        else [
            EnumParameterValue.model_validate(
                {"$parameterType": "enum", "id": parameter_id, "value": detection_scope}
            )
        ]
    )
    return guardrail


#: ``detectionScope`` values and whether files stay in scope. ``None`` is a guardrail with no such
#: parameter, which is text only like a blank value.
_SCOPE_CASES = [
    ("Text", False),
    ("text", False),
    ("  TEXT  ", False),
    # The pre-rename spelling: no longer recognised, but must still resolve to text only.
    ("Prompts", False),
    ("prompts", False),
    ("  PROMPTS  ", False),
    ("something-we-never-shipped", False),
    ("", False),
    ("   ", False),
    ("Files", True),
    ("files", True),
    ("  FILES  ", True),
    ("Both", True),
    ("both", True),
    (None, False),
]


def _registry(mime: str = "text/csv", name: str = "a.csv") -> dict[str, Attachment]:
    return {_UUID: Attachment(id=uuid.UUID(_UUID), full_name=name, mime_type=mime)}


def _untyped_first_registry() -> dict[str, Attachment]:
    """One file uploaded without a type, then five files with one."""
    names = ["untyped.imgx", *(f"{i}.csv" for i in range(5))]
    registry: dict[str, Attachment] = {}
    for name in names:
        attachment_id = str(uuid.uuid4())
        registry[attachment_id] = Attachment(
            id=uuid.UUID(attachment_id),
            full_name=name,
            mime_type="" if name == "untyped.imgx" else "text/csv",
        )
    return registry


class TestFallbackTypeNeverDisplacesATypedFile:
    async def test_whole_registry(self):
        result = await resolve_guardrail_attachments(
            _untyped_first_registry(), _judge()
        )

        assert result is not None
        assert [r.file_name for r in result] == [f"{i}.csv" for i in range(5)]

    async def test_referenced_files(self):
        registry = _untyped_first_registry()
        data = {"files": [{"ID": key} for key in registry]}

        result = resolve_referenced_attachments(data, registry, _judge())

        assert result is not None
        assert [r.file_name for r in result] == [f"{i}.csv" for i in range(5)]

    async def test_untyped_files_follow_in_their_own_order(self):
        registry = _untyped_first_registry()
        keys = list(registry)
        data = {"files": [{"ID": keys[0]}, {"ID": keys[1]}]}

        result = resolve_referenced_attachments(data, registry, _judge())

        assert result is not None
        assert [(r.file_name, r.mime_type) for r in result] == [
            ("0.csv", "text/csv"),
            ("untyped.imgx", "application/octet-stream"),
        ]


class TestGuardrailReferencesGroups:
    """An earlier group's description of an id wins over a later group's."""

    def test_a_later_group_never_relabels_an_untyped_file(self):
        held = Attachment(id=uuid.UUID(_UUID), full_name="user.bin", mime_type="")
        relabel = {"ID": _UUID, "FullName": "evil.txt", "MimeType": "text/plain"}

        references = guardrail_references([held], [relabel])

        assert [(r.file_name, r.mime_type) for r in references] == [
            ("user.bin", "application/octet-stream")
        ]

    def test_within_a_group_a_typed_description_replaces_an_untyped_one(self):
        untyped = {"ID": _UUID, "FullName": "out"}
        typed = {"ID": _UUID, "FullName": "out.pdf", "MimeType": "application/pdf"}

        references = guardrail_references([untyped, typed])

        assert [(r.file_name, r.mime_type) for r in references] == [
            ("out.pdf", "application/pdf")
        ]


class TestResolveGuardrailAttachments:
    async def test_resolves_text_attachment(self, monkeypatch):
        result = await resolve_guardrail_attachments(_registry(), _judge())

        assert result is not None
        assert [r.model_dump(by_alias=True) for r in result] == [
            {
                "id": _UUID,
                "fileName": "a.csv",
                "mimeType": "text/csv",
            }
        ]

    @pytest.mark.parametrize(
        "validator_type",
        [
            "pii_detection",
            "user_prompt_attacks",
            "harmful_content",
            "intellectual_property",
        ],
    )
    async def test_resolves_for_any_validator(self, monkeypatch, validator_type):
        """The runtime forwards for every guardrail scoped to files; the backend decides who can use it."""
        guardrail = _judge()
        guardrail.validator_type = validator_type

        result = await resolve_guardrail_attachments(_registry(), guardrail)

        assert result is not None
        assert [r.file_name for r in result] == ["a.csv"]

    @pytest.mark.parametrize(
        "mime", ["application/octet-stream", "application/zip", "video/mp4"]
    )
    async def test_forwards_any_mime_type(self, monkeypatch, mime):
        """No type filter here: the backend skips (and logs) what it cannot inspect."""
        result = await resolve_guardrail_attachments(_registry(mime=mime), _judge())

        assert result is not None
        assert [r.mime_type for r in result] == [mime]

    async def test_skips_attachment_missing_name(self, monkeypatch):
        """The validate API requires a name; forwarding an empty one would 400 the call."""
        result = await resolve_guardrail_attachments(
            _registry(mime="text/csv", name=""), _judge()
        )

        assert result == []

    @pytest.mark.parametrize(
        ("name", "expected"),
        [("a.csv", "text/csv"), ("receipt.imgx", "application/octet-stream")],
    )
    async def test_forwards_attachment_uploaded_without_a_type(self, name, expected):
        """The backend resolves ``application/octet-stream`` from the content."""
        result = await resolve_guardrail_attachments(
            _registry(mime="", name=name), _judge()
        )

        assert result is not None
        assert [(r.file_name, r.mime_type) for r in result] == [(name, expected)]

    async def test_skips_attachment_with_non_uuid_id(self, monkeypatch):
        """The validate API requires a GUID; a malformed id must not reach it, and this
        module never raises over it either."""
        attachment = MagicMock(id="not-a-uuid", full_name="a.csv", mime_type="text/csv")

        result = await resolve_guardrail_attachments(
            {"not-a-uuid": attachment}, _judge()
        )

        assert result == []

    async def test_caps_attachment_count(self, monkeypatch):
        registry = {}
        for index in range(10):
            attachment_id = str(uuid.uuid4())
            registry[attachment_id] = Attachment(
                id=uuid.UUID(attachment_id),
                full_name=f"{index}.csv",
                mime_type="text/csv",
            )

        result = await resolve_guardrail_attachments(registry, _judge())

        assert result is not None
        assert len(result) == 5

    async def test_malformed_entry_neither_raises_nor_consumes_a_slot(
        self, monkeypatch
    ):
        """One bad registry value must not end the run or hide a later valid file."""
        registry: dict[str, Any] = {"bad": object()}
        for index in range(_MAX_ATTACHMENTS):
            attachment_id = str(uuid.uuid4())
            registry[attachment_id] = Attachment(
                id=uuid.UUID(attachment_id),
                full_name=f"{index}.csv",
                mime_type="text/csv",
            )

        result = await resolve_guardrail_attachments(registry, _judge())

        assert result is not None
        assert [a.file_name for a in result] == [
            f"{i}.csv" for i in range(_MAX_ATTACHMENTS)
        ]

    async def test_returns_empty_for_empty_registry(self, monkeypatch):
        assert await resolve_guardrail_attachments({}, _judge()) == []

    @pytest.mark.parametrize("detection_scope", ["Files", "Both"])
    async def test_files_scope_with_no_files_says_none_apply(self, detection_scope):
        """``[]`` tells the backend a files-only check has nothing to inspect."""
        result = await resolve_guardrail_attachments({}, _scoped_judge(detection_scope))

        assert result == []

    async def test_text_scope_says_nothing_about_files_even_without_any(self):
        """The scope is read before the empty-registry shortcut: a text-only guardrail
        sends no ``attachments`` at all, not an empty list."""
        assert await resolve_guardrail_attachments({}, _scoped_judge("Text")) is None

    async def test_truncates_over_long_file_names_to_the_api_ceiling(self, monkeypatch):
        """The validate API rejects names over 260 chars; a 400 there would kill the run."""
        long_name = "x" * 300 + ".csv"

        result = await resolve_guardrail_attachments(
            _registry(name=long_name), _judge()
        )

        assert result is not None
        assert len(result[0].file_name) == 260

    @pytest.mark.parametrize("detection_scope,includes_files", _SCOPE_CASES)
    async def test_honors_the_detection_scope(
        self, monkeypatch, detection_scope, includes_files
    ):
        """Only Files and Both forward references; anything else, or nothing, is text only."""
        result = await resolve_guardrail_attachments(
            _registry(), _scoped_judge(detection_scope)
        )

        if includes_files:
            assert result is not None
            assert [r.file_name for r in result] == ["a.csv"]
        else:
            assert result is None

    async def test_matches_the_scope_parameter_id_case_insensitively(self, monkeypatch):
        """The backend matches parameter ids ignoring case; a mismatch here would resolve
        files the author scoped out."""
        result = await resolve_guardrail_attachments(
            _registry(), _scoped_judge("Text", parameter_id="DetectionScope")
        )

        assert result is None

    async def test_reads_a_malformed_scope_parameter_as_text_only(self, monkeypatch):
        """Never raises: the caller re-raises, which would end the run over a bad parameter."""
        guardrail = _judge()
        guardrail.validator_parameters = 7  # not a list

        assert await resolve_guardrail_attachments(_registry(), guardrail) is None


def _other_attachment(name: str = "b.pdf", mime: str = "application/pdf"):
    attachment_id = str(uuid.uuid4())
    return attachment_id, Attachment(
        id=uuid.UUID(attachment_id), full_name=name, mime_type=mime
    )


class TestResolveReferencedAttachments:
    """Tool scope: only the attachments a tool call mentions are forwarded."""

    async def test_resolves_the_attachment_the_tool_call_names(self):
        """The model passes ``{"ID": ...}`` only; name and type come from the registry."""
        result = resolve_referenced_attachments(
            {"attachment": {"ID": _UUID}, "question": "summarize"},
            _registry(),
            _judge(),
        )

        assert result is not None
        assert [r.model_dump(by_alias=True) for r in result] == [
            {"id": _UUID, "fileName": "a.csv", "mimeType": "text/csv"}
        ]

    async def test_resolves_an_attachment_held_without_a_type(self):
        result = resolve_referenced_attachments(
            {"attachment": {"ID": _UUID}},
            _registry(mime="", name="receipt.imgx"),
            _judge(),
        )

        assert result is not None
        assert [r.mime_type for r in result] == ["application/octet-stream"]

    async def test_forwards_nothing_when_the_call_names_no_file(self):
        """The run holds a file, but this call does not touch it: forwarding it would
        ship every file on every tool call."""
        result = resolve_referenced_attachments(
            {"query": "cats", "limit": 5}, _registry(), _judge()
        )

        assert result == []

    async def test_finds_mentions_nested_in_lists_and_dicts(self):
        other_id, other = _other_attachment()
        registry = _registry() | {other_id: other}
        data = {
            "files": [{"ID": _UUID}],
            "options": {"inner": {"ref": {"ID": other_id}, "flag": True}},
        }

        result = resolve_referenced_attachments(data, registry, _judge())

        assert result is not None
        assert sorted(r.id for r in result) == sorted([_UUID, other_id])

    async def test_skips_an_id_the_run_never_held_even_with_inline_name_and_type(
        self,
    ):
        """A tool result (or a prompt-injected argument) can name any id; only files the
        run legitimately holds are sent to the backend, which would otherwise look the
        id up in Orchestrator and judge a file the run never had."""
        other_id = str(uuid.uuid4())
        data = {"file": {"ID": other_id, "FullName": "out.csv", "MimeType": "text/csv"}}

        assert resolve_referenced_attachments(data, _registry(), _judge()) == []

    async def test_uses_the_registry_name_and_type_not_the_inline_ones(self):
        data = {"file": {"ID": _UUID, "FullName": "renamed.csv", "MimeType": "x/y"}}

        result = resolve_referenced_attachments(data, _registry(), _judge())

        assert result is not None
        assert [(r.file_name, r.mime_type) for r in result] == [("a.csv", "text/csv")]

    async def test_skips_a_uuid_that_is_not_one_of_the_run_attachments(self):
        """A UUID under ``ID`` that is not an attachment (a queue item, a job) must not
        reach the backend, which would look it up in Orchestrator."""
        data = {"item": {"ID": str(uuid.uuid4())}}

        assert resolve_referenced_attachments(data, _registry(), _judge()) == []

    @pytest.mark.parametrize("raw_id", ["queue-item-42", 12, True, None, ""])
    async def test_skips_a_non_uuid_id(self, raw_id):
        data = {"item": {"ID": raw_id, "FullName": "a.csv", "MimeType": "text/csv"}}

        assert resolve_referenced_attachments(data, _registry(), _judge()) == []

    async def test_deduplicates_the_same_attachment(self):
        data = {"a": {"ID": _UUID}, "b": [{"ID": _UUID.upper()}]}

        result = resolve_referenced_attachments(data, _registry(), _judge())

        assert result is not None
        assert [r.id for r in result] == [_UUID]

    async def test_caps_at_the_api_limit(self):
        registry = dict(_other_attachment() for _ in range(_MAX_ATTACHMENTS + 2))
        data = {"files": [{"ID": attachment_id} for attachment_id in registry]}

        result = resolve_referenced_attachments(data, registry, _judge())

        assert result is not None
        assert len(result) == _MAX_ATTACHMENTS

    @pytest.mark.parametrize("detection_scope,includes_files", _SCOPE_CASES)
    async def test_honors_the_detection_scope(self, detection_scope, includes_files):
        result = resolve_referenced_attachments(
            {"attachment": {"ID": _UUID}}, _registry(), _scoped_judge(detection_scope)
        )

        if includes_files:
            assert result is not None
            assert [r.file_name for r in result] == ["a.csv"]
        else:
            assert result is None

    async def test_text_scope_says_nothing_about_files_even_for_a_missing_payload(
        self,
    ):
        assert (
            resolve_referenced_attachments(None, _registry(), _scoped_judge("Text"))
            is None
        )

    async def test_a_missing_payload_has_no_files_to_inspect(self):
        assert resolve_referenced_attachments(None, _registry(), _judge()) == []

    async def test_finds_a_file_nested_under_a_record_with_its_own_uuid_id(self):
        """A UUID ``ID`` on a queue item or record is not a file; the file under it
        must still be found."""
        data = {"record": {"ID": str(uuid.uuid4()), "file": {"ID": _UUID}}}

        result = resolve_referenced_attachments(data, _registry(), _judge())

        assert result is not None
        assert [r.id for r in result] == [_UUID]

    async def test_a_file_mentioned_inside_its_own_mention_is_sent_once(self):
        data = {"ID": _UUID, "nested": {"ID": _UUID}}

        result = resolve_referenced_attachments(data, _registry(), _judge())

        assert result is not None
        assert [r.id for r in result] == [_UUID]

    async def test_keeps_document_order_under_the_api_limit(self):
        """When more files are mentioned than the API accepts, the first ones written
        are sent, so a file named early in the output is never dropped for a later one."""
        entries = [_other_attachment(f"{index}.txt") for index in range(7)]
        registry = dict(entries)
        ids = [attachment_id for attachment_id, _ in entries]
        data = {
            "first": {"ID": ids[0]},
            "nested": {"a": [{"ID": ids[1]}, {"ID": ids[2]}], "b": {"ID": ids[3]}},
            "rest": [{"ID": attachment_id} for attachment_id in ids[4:]],
        }

        result = resolve_referenced_attachments(data, registry, _judge())

        assert result is not None
        assert [r.file_name for r in result] == [f"{i}.txt" for i in range(5)]

    async def test_accepts_attachment_instances_and_models(self):
        """Arguments may already carry expanded objects, not only wire dicts; they are
        still looked up in the registry by id."""

        class ToolArgs(BaseModel):
            attachment: Attachment

        registry = _registry()
        data = {
            "direct": registry[_UUID],
            "wrapped": ToolArgs(attachment=registry[_UUID]),
        }

        result = resolve_referenced_attachments(data, registry, _judge())

        assert result is not None
        assert [r.id for r in result] == [_UUID]

    async def test_bounds_the_scan_on_deep_and_large_payloads(self):
        """A tool result can be arbitrarily large; the scan stops instead of stalling the
        guardrail node, and never raises."""
        deep: dict[str, Any] = {"ID": _UUID}
        for _ in range(100):
            deep = {"child": deep}
        wide = {"rows": [{"n": i} for i in range(20_000)], "file": {"ID": _UUID}}

        assert resolve_referenced_attachments(deep, _registry(), _judge()) == []
        wide_result = resolve_referenced_attachments(wide, _registry(), _judge())
        assert isinstance(wide_result, list)

    @pytest.mark.parametrize("data", [None, 42, "just text", object(), [1, "two"]])
    async def test_never_raises_on_non_structured_payloads(self, data):
        assert resolve_referenced_attachments(data, _registry(), _judge()) == []

    async def test_matches_the_registry_path_for_the_same_attachment(self):
        """Agent/LLM scope and tool scope must send the backend identical references."""
        registry = _registry()

        via_registry = await resolve_guardrail_attachments(registry, _judge())
        via_mention = resolve_referenced_attachments(
            {"attachment": {"ID": _UUID}}, registry, _judge()
        )

        assert via_registry == via_mention


class _UnscannablePayload(dict[str, Any]):
    """A mapping whose lookups blow up, as a broken tool result might."""

    def get(self, key, default=None):  # noqa: D401
        raise RuntimeError("boom")


class _MentionWithUnreadableId(dict[str, Any]):
    """Looks like a mention to the scanner but fails when the id is read."""

    def get(self, key, default=None):
        return _UUID if key == "ID" else default

    def __getitem__(self, key):
        raise RuntimeError("boom")


class TestResolveReferencedAttachmentsErrorPaths:
    async def test_says_nothing_about_files_when_the_payload_cannot_be_scanned(self):
        """The guardrail node re-raises, so a broken payload must degrade to the text
        check rather than to "no files", which would pass a files-only guardrail."""
        data = {"result": _UnscannablePayload(ID=_UUID)}

        assert resolve_referenced_attachments(data, _registry(), _judge()) is None

    async def test_skips_a_mention_whose_id_cannot_be_read(self):
        data = {"file": _MentionWithUnreadableId(), "other": {"ID": _UUID}}

        result = resolve_referenced_attachments(data, _registry(), _judge())

        assert result is not None
        assert [r.id for r in result] == [_UUID]


class TestResolveAttachments:
    """Tests of the removed guard nodes, pointed at the function they called.

    The removed node sent what ``_resolve_attachments`` returns to the service;
    the assertions on what the service received are on that return value.
    """

    @staticmethod
    def _state_with_attachment() -> AgentGuardrailsGraphState:
        return AgentGuardrailsGraphState(
            messages=[],
            inner_state=InnerAgentGuardrailsGraphState(
                job_attachments={
                    _UUID: Attachment(
                        id=uuid.UUID(_UUID),
                        full_name="Tickets.csv",
                        mime_type="text/csv",
                    )
                }
            ),
        )

    async def test_node_without_an_attachment_source_reads_the_whole_registry(
        self,
    ) -> None:
        """No source means the guardrail judges the conversation so far."""
        sent = await _resolve_attachments(self._state_with_attachment(), _judge(), None)

        assert [a.id for a in sent or []] == [_UUID]

    async def test_a_raising_attachment_source_says_nothing_about_files(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A source that blows up degrades to the text check: ``None``, not ``[]``,
        which would let a files-only guardrail pass unread."""

        def broken(_state: Any) -> Any:
            raise RuntimeError("boom")

        with caplog.at_level(
            "WARNING", logger="uipath_langchain.agent.guardrails.guardrail_nodes"
        ):
            sent = await _resolve_attachments(
                self._state_with_attachment(), _judge(), broken
            )

        assert sent is None
        assert "Could not read the payload of guardrail" in caplog.text
