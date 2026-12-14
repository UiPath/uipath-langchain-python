"""Tests for jsonschema_pydantic_converter — create_model() and create_output_model()."""

import copy
import importlib
import json
import logging
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError
from uipath.core.feature_flags import FeatureFlags

from uipath_langchain.agent.exceptions import AgentStartupError
from uipath_langchain.agent.react._schema_refs import (
    UNRESOLVED_TYPE_TITLE,
    neutralize_dangling_refs,
    ref_resolves,
)
from uipath_langchain.agent.react.jsonschema_pydantic_converter import (
    DATAMODEL_CODE_GENERATOR_CONVERTER_FF,
    create_model,
    create_output_model,
)

# --- Fixtures: reusable schema fragments ---


# Every test in this module runs against both backends. Requested through
# ``pytestmark`` rather than autouse so the parametrization is explicit.
pytestmark = pytest.mark.usefixtures("schema_backend")


@pytest.fixture(params=[False, True], ids=["legacy", "datamodel_code_generator"])
def schema_backend(request: pytest.FixtureRequest) -> Any:
    """Run every test in this module against both conversion backends.

    The two are meant to be interchangeable behind
    ``DATAMODEL_CODE_GENERATOR_CONVERTER_FF``, so the contract is only proven if
    it holds either way.
    """
    FeatureFlags.reset_flags()
    FeatureFlags.configure_flags({DATAMODEL_CODE_GENERATOR_CONVERTER_FF: request.param})
    yield request.param
    FeatureFlags.reset_flags()


@pytest.fixture()
def contact_def() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "fullname": {"type": "string"},
            "email": {"type": "string"},
        },
    }


@pytest.fixture()
def schema_with_defs(contact_def: dict[str, Any]) -> dict[str, Any]:
    """Schema with properly matched $ref and $defs."""
    return {
        "type": "object",
        "properties": {
            "owner": {"$ref": "#/$defs/Contact"},
        },
        "$defs": {
            "Contact": contact_def,
        },
    }


# --- 1. Dangling $ref (unresolvable type references) ---


class TestDanglingRef:
    """Schemas where $ref points to a type not in $defs."""

    def test_ref_to_missing_defs_raises(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "owner": {"$ref": "#/$defs/Contact"},
            },
        }
        with pytest.raises(AgentStartupError, match=r"Contact.*could not be resolved"):
            create_model(schema)

    def test_malformed_ref_path_raises(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "owner": {"$ref": "Contact"},
            },
        }
        with pytest.raises(AgentStartupError, match=r"Contact.*could not be resolved"):
            create_model(schema)

    def test_nested_defs_with_root_relative_ref_raises(self) -> None:
        """$defs inside 'items' with root-relative $ref paths.

        When $defs are placed inside a nested object (e.g. array items)
        but $ref uses root-relative paths (#/$defs/...), the converter
        cannot reach the definitions.
        """
        schema = {
            "type": "object",
            "properties": {
                "records": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "author": {"$ref": "#/$defs/Person"},
                            "title": {"type": "string"},
                        },
                        "$defs": {
                            "Person": {
                                "type": "object",
                                "properties": {
                                    "Name": {"type": "string"},
                                    "Email": {"type": "string"},
                                },
                            },
                            "Timestamp": {
                                "type": "string",
                                "format": "date-time",
                            },
                        },
                    },
                }
            },
        }
        with pytest.raises(AgentStartupError, match=r"Person.*could not be resolved"):
            create_model(schema)

    def test_ref_to_partial_defs_raises_for_missing_type(self) -> None:
        """$defs has some types but not the one referenced."""
        schema = {
            "type": "object",
            "properties": {
                "report": {"$ref": "#/$defs/Report"},
            },
            "$defs": {
                "Report": {
                    "type": "object",
                    "properties": {
                        "reviewer": {"$ref": "#/$defs/Contact"},
                    },
                },
                # Contact is missing
            },
        }
        with pytest.raises(AgentStartupError, match=r"Contact.*could not be resolved"):
            create_model(schema)


# --- 2. Valid $ref/$defs (happy paths) ---


class TestValidDefs:
    """Schemas where $ref and $defs are properly matched."""

    def test_ref_with_matching_defs(self, schema_with_defs: dict[str, Any]) -> None:
        model = create_model(schema_with_defs)
        assert model.__pydantic_complete__
        assert "owner" in model.model_fields

    def test_cross_referencing_defs(self, contact_def: dict[str, Any]) -> None:
        schema = {
            "type": "object",
            "properties": {
                "report": {"$ref": "#/$defs/Report"},
            },
            "$defs": {
                "Report": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "reviewer": {"$ref": "#/$defs/Contact"},
                    },
                },
                "Contact": contact_def,
            },
        }
        model = create_model(schema)
        assert model.__pydantic_complete__
        assert "report" in model.model_fields

    def test_definitions_keyword(self, contact_def: dict[str, Any]) -> None:
        """Old-style 'definitions' keyword (not $defs)."""
        schema = {
            "type": "object",
            "properties": {
                "owner": {"$ref": "#/definitions/Contact"},
            },
            "definitions": {
                "Contact": contact_def,
            },
        }
        model = create_model(schema)
        assert model.__pydantic_complete__
        assert "owner" in model.model_fields


# --- 3. Static args round-trip (model → JSON schema → model) ---


class TestStaticArgsRoundTrip:
    """Simulates static_args.py: model_json_schema() → modify → create_model().

    The round-trip regenerates $defs with Pydantic-chosen keys.
    All $ref entries must still resolve after the round-trip.
    """

    def test_round_trip_preserves_defs(self, schema_with_defs: dict[str, Any]) -> None:
        model = create_model(schema_with_defs)
        round_tripped = model.model_json_schema()
        model2 = create_model(round_tripped)
        assert model2.__pydantic_complete__
        assert "owner" in model2.model_fields

    def test_round_trip_with_cross_refs(self, contact_def: dict[str, Any]) -> None:
        schema = {
            "type": "object",
            "properties": {
                "report": {"$ref": "#/$defs/Report"},
                "reviewer": {"$ref": "#/$defs/Contact"},
            },
            "$defs": {
                "Report": {
                    "type": "object",
                    "properties": {
                        "owner": {"$ref": "#/$defs/Contact"},
                        "items": {
                            "type": "array",
                            "items": {"$ref": "#/$defs/Contact"},
                        },
                    },
                },
                "Contact": contact_def,
            },
        }
        model = create_model(schema)
        round_tripped = model.model_json_schema()
        assert "$defs" in round_tripped or "definitions" in round_tripped
        model2 = create_model(round_tripped)
        assert model2.__pydantic_complete__
        assert "report" in model2.model_fields
        assert "reviewer" in model2.model_fields

    def test_round_trip_after_property_removal(
        self, schema_with_defs: dict[str, Any]
    ) -> None:
        """Simulates static_args removing a property from the schema."""
        model = create_model(schema_with_defs)
        round_tripped = model.model_json_schema()

        # Add a simple field, then remove it (like static_args does)
        round_tripped["properties"]["extra"] = {"type": "string"}
        round_tripped["properties"].pop("extra")

        model2 = create_model(round_tripped)
        assert model2.__pydantic_complete__
        assert "owner" in model2.model_fields


# --- 4. Pseudo-module isolation across multiple create_model calls ---


class TestPseudoModuleIsolation:
    """Multiple create_model calls share one pseudo-module.

    Each call must produce a working model regardless of prior calls.
    """

    def test_sequential_models_with_same_def_name(
        self, contact_def: dict[str, Any]
    ) -> None:
        schema_a = {
            "type": "object",
            "properties": {"owner": {"$ref": "#/$defs/Contact"}},
            "$defs": {"Contact": contact_def},
        }
        schema_b = {
            "type": "object",
            "properties": {"author": {"$ref": "#/$defs/Contact"}},
            "$defs": {
                "Contact": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}},
                }
            },
        }

        model_a = create_model(schema_a)
        model_b = create_model(schema_b)

        assert model_a.__pydantic_complete__
        assert model_b.__pydantic_complete__
        assert "owner" in model_a.model_fields
        assert "author" in model_b.model_fields

    def test_model_from_simple_schema_after_complex(
        self, contact_def: dict[str, Any]
    ) -> None:
        complex_schema = {
            "type": "object",
            "properties": {
                "report": {"$ref": "#/$defs/Report"},
            },
            "$defs": {
                "Report": {
                    "type": "object",
                    "properties": {
                        "owner": {"$ref": "#/$defs/Contact"},
                    },
                },
                "Contact": contact_def,
            },
        }
        simple_schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
        }

        complex_model = create_model(complex_schema)
        model = create_model(simple_schema)

        assert complex_model.__pydantic_complete__
        assert "report" in complex_model.model_fields
        assert model.__pydantic_complete__
        assert "name" in model.model_fields


# --- 5. Output-schema pre-pass: dangling $refs are neutralized, never fatal ---


class TestRefResolves:
    """ref_resolves: only a local pointer with a present target resolves."""

    def test_present_local_ref_resolves(self, schema_with_defs: dict[str, Any]) -> None:
        assert ref_resolves("#/$defs/Contact", schema_with_defs) is True

    def test_missing_local_ref_does_not_resolve(self) -> None:
        assert ref_resolves("#/$defs/Missing", {"$defs": {}}) is False

    def test_definitions_keyword_resolves(self) -> None:
        root = {"definitions": {"Foo": {"type": "object"}}}
        assert ref_resolves("#/definitions/Foo", root) is True

    def test_nested_pointer(self) -> None:
        root = {"$defs": {"A": {"$defs": {"B": {"type": "string"}}}}}
        assert ref_resolves("#/$defs/A/$defs/B", root) is True
        assert ref_resolves("#/$defs/A/$defs/Missing", root) is False

    def test_external_and_bare_refs_do_not_resolve(self) -> None:
        assert ref_resolves("https://example.com/Foo", {}) is False
        assert ref_resolves("#", {}) is False
        assert ref_resolves("Contact", {}) is False


class TestNeutralizeDanglingRefs:
    """neutralize_dangling_refs: surgical, in-place, preserves valid nodes."""

    def test_valid_schema_returned_unchanged(
        self, schema_with_defs: dict[str, Any]
    ) -> None:
        sanitized, dropped = neutralize_dangling_refs(schema_with_defs)
        assert dropped == []
        assert sanitized == schema_with_defs

    def test_dangling_top_level_ref_neutralized(self) -> None:
        schema = {
            "type": "object",
            "properties": {"amount": {"$ref": "#/$defs/Missing"}},
        }
        sanitized, dropped = neutralize_dangling_refs(schema)
        assert dropped == ["#/$defs/Missing"]
        node = sanitized["properties"]["amount"]
        assert "$ref" not in node
        assert node["title"] == UNRESOLVED_TYPE_TITLE
        assert "#/$defs/Missing" in node["description"]

    def test_valid_sibling_and_valid_ref_preserved(
        self, contact_def: dict[str, Any]
    ) -> None:
        schema = {
            "type": "object",
            "properties": {
                "status": {"type": "string"},
                "owner": {"$ref": "#/$defs/Contact"},
                "amount": {"$ref": "#/$defs/Missing"},
            },
            "$defs": {"Contact": contact_def},
        }
        sanitized, dropped = neutralize_dangling_refs(schema)
        assert dropped == ["#/$defs/Missing"]
        assert sanitized["properties"]["status"] == {"type": "string"}
        assert sanitized["properties"]["owner"] == {"$ref": "#/$defs/Contact"}
        assert sanitized["properties"]["amount"]["title"] == UNRESOLVED_TYPE_TITLE

    def test_nested_in_array_items_neutralized(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "rows": {"type": "array", "items": {"$ref": "#/$defs/Missing"}},
            },
        }
        sanitized, dropped = neutralize_dangling_refs(schema)
        assert dropped == ["#/$defs/Missing"]
        items = sanitized["properties"]["rows"]["items"]
        assert items["title"] == UNRESOLVED_TYPE_TITLE

    def test_dangling_ref_inside_valid_def_neutralized(self) -> None:
        schema = {
            "type": "object",
            "properties": {"w": {"$ref": "#/$defs/Wrapper"}},
            "$defs": {
                "Wrapper": {
                    "type": "object",
                    "properties": {"x": {"$ref": "#/$defs/Missing"}},
                },
            },
        }
        sanitized, dropped = neutralize_dangling_refs(schema)
        assert dropped == ["#/$defs/Missing"]
        # outer, resolvable ref kept; inner dangling ref neutralized
        assert sanitized["properties"]["w"] == {"$ref": "#/$defs/Wrapper"}
        inner = sanitized["$defs"]["Wrapper"]["properties"]["x"]
        assert inner["title"] == UNRESOLVED_TYPE_TITLE

    def test_does_not_mutate_input(self) -> None:
        schema = {
            "type": "object",
            "properties": {"a": {"$ref": "#/$defs/Missing"}},
        }
        original = copy.deepcopy(schema)
        neutralize_dangling_refs(schema)
        assert schema == original


class TestCreateOutputModel:
    """create_output_model: never crashes on dangling refs; keeps valid fields."""

    def test_neutralized_field_accepts_any_and_keeps_original_ref(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "status": {"type": "string"},
                "amount": {"$ref": "#/$defs/Nullableofdecimal", "type": "object"},
            },
        }
        model = create_output_model(schema, "my_tool")
        props = model.model_json_schema()["properties"]
        assert "status" in props  # valid sibling preserved
        assert props["amount"]["title"] == UNRESOLVED_TYPE_TITLE
        assert "Nullableofdecimal" in props["amount"]["description"]
        # Permissive: every value kind validates (a typed field would raise here).
        for value in [1.5, "text", {"k": 1}, [1, 2], True, None]:
            model.model_validate({"status": "ok", "amount": value})

    def test_valid_schema_matches_create_model_fields(
        self, schema_with_defs: dict[str, Any]
    ) -> None:
        """A valid schema is passed through untouched: same fields as create_model."""
        via_output = create_output_model(schema_with_defs, "t")
        via_direct = create_model(schema_with_defs)
        assert via_output.model_fields.keys() == via_direct.model_fields.keys()
        assert "owner" in via_output.model_fields

    def test_many_fields_distinct_refs_create_no_named_types(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "f1": {"$ref": "#/$defs/A"},
                "f2": {"$ref": "#/$defs/A"},
                "f3": {"$ref": "#/$defs/B"},
                "f4": {"$ref": "#/$defs/B"},
                "f5": {"$ref": "#/$defs/C"},
            },
        }
        model = create_output_model(schema, "t")
        js = model.model_json_schema()
        # no named types are generated -> nothing to collide / deduplicate
        assert js.get("$defs", {}) == {}
        for field in ["f1", "f2", "f3", "f4", "f5"]:
            assert js["properties"][field]["title"] == UNRESOLVED_TYPE_TITLE
        model.model_validate(
            {"f1": 1, "f2": "x", "f3": None, "f4": [1], "f5": {"a": 1}}
        )

    def test_non_ref_conversion_failure_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A conversion failure that is NOT a dangling ref must propagate (fail
        loud) -- there is deliberately no last-resort fallback that would swallow
        an unexpected malformation into a degraded model."""
        import uipath_langchain.agent.react.jsonschema_pydantic_converter as mod

        # Capture a real AgentStartupError, then make create_model raise it.
        try:
            mod.create_model(
                {"type": "object", "properties": {"x": {"$ref": "#/$defs/Missing"}}}
            )
            raise AssertionError("expected AgentStartupError")
        except AgentStartupError as exc:
            captured = exc

        def always_raise(_schema: dict[str, Any]) -> Any:
            raise captured

        monkeypatch.setattr(mod, "create_model", always_raise)

        with pytest.raises(AgentStartupError):
            mod.create_output_model(
                {"type": "object", "properties": {"y": {"type": "string"}}}, "t"
            )

    def test_neutralized_refs_are_logged_with_tool_and_ref(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Dropped refs must be logged (named) so the degradation is debuggable."""
        schema = {
            "type": "object",
            "properties": {"amount": {"$ref": "#/$defs/Nullableofdecimal"}},
        }
        with caplog.at_level(logging.WARNING):
            create_output_model(schema, "my_tool")
        assert "my_tool" in caplog.text
        assert "#/$defs/Nullableofdecimal" in caplog.text


# --- String patterns the default rust-regex engine rejects ---

# JSON Schema patterns are ECMA-262, where look-around is valid; pydantic-core's
# default rust-regex engine rejects it. The pattern that broke agent startup in
# PC-5814.
LOOKAROUND_PATTERN = r"^(?!.*\bmaterialId\b)(?=.*\b(?:poNumber|prNumber)\b).+$"


class TestLookAroundPattern:
    """A look-around pattern builds a model that still enforces it."""

    def test_top_level_property(self) -> None:
        model = create_model(
            {
                "type": "object",
                "properties": {
                    "queryExpression": {
                        "type": "string",
                        "pattern": LOOKAROUND_PATTERN,
                    }
                },
                "required": ["queryExpression"],
            }
        )
        model.model_validate({"queryExpression": "poNumber eq 42"})
        with pytest.raises(ValidationError, match="string_pattern_mismatch"):
            model.model_validate({"queryExpression": "materialId and poNumber"})
        with pytest.raises(ValidationError, match="string_pattern_mismatch"):
            model.model_validate({"queryExpression": "nothing relevant"})

    def test_array_items_nested_object_and_defs(self) -> None:
        model = create_model(
            {
                "type": "object",
                "properties": {
                    "codes": {
                        "type": "array",
                        "items": {"type": "string", "pattern": r"(?<=a)b"},
                    },
                    "filter": {
                        "type": "object",
                        "properties": {
                            "expr": {"type": "string", "pattern": LOOKAROUND_PATTERN}
                        },
                    },
                    "owner": {"$ref": "#/$defs/Owner"},
                },
                "$defs": {
                    "Owner": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string", "pattern": r"^(?!0)\d+$"}
                        },
                    }
                },
            }
        )
        model.model_validate(
            {"codes": ["ab"], "filter": {"expr": "prNumber 1"}, "owner": {"id": "7"}}
        )
        for invalid in (
            {"codes": ["cb"]},
            {"filter": {"expr": "materialId poNumber"}},
            {"owner": {"id": "07"}},
        ):
            with pytest.raises(ValidationError, match="string_pattern_mismatch"):
                model.model_validate(invalid)

    def test_json_schema_keeps_the_pattern_text(self) -> None:
        """The tool schema shown to the model still carries the pattern string."""
        model = create_model(
            {
                "type": "object",
                "properties": {
                    "q": {"type": "string", "pattern": LOOKAROUND_PATTERN},
                },
                "required": ["q"],
            }
        )
        js = model.model_json_schema()
        assert js["properties"]["q"]["pattern"] == LOOKAROUND_PATTERN
        json.dumps(js)

    def test_input_schema_not_mutated(self) -> None:
        schema = {
            "type": "object",
            "properties": {"q": {"type": "string", "pattern": LOOKAROUND_PATTERN}},
        }
        original = copy.deepcopy(schema)
        create_model(schema)
        assert schema == original

    def test_invalid_pattern_raises_agent_startup_error(self) -> None:
        with pytest.raises(AgentStartupError):
            create_model(
                {
                    "type": "object",
                    "properties": {"q": {"type": "string", "pattern": "(?<=a"}},
                }
            )


# --- Dynamic module registration (checkpoint-deserialization safety) ---


class TestDynamicModuleRegistration:
    """Generated classes must resolve to themselves by (module, class name).

    LangGraph checkpoint deserialization reconstructs pydantic values via
    ``getattr(import_module(cls.__module__), cls.__name__)``; a same-named
    class from another schema conversion must never shadow them.
    """

    @staticmethod
    def _generated_classes(model: type) -> list[type]:
        module = sys.modules[model.__module__]
        return [
            attr
            for attr in vars(module).values()
            if isinstance(attr, type) and issubclass(attr, BaseModel)
        ]

    def test_classes_from_different_schemas_resolve_by_qualified_name(self) -> None:
        first = create_model(
            {
                "type": "object",
                "properties": {"details": {"$ref": "#/$defs/Details"}},
                "$defs": {
                    "Details": {
                        "type": "object",
                        "properties": {"site": {"type": "string"}},
                    }
                },
            }
        )
        second = create_model(
            {
                "type": "object",
                "properties": {"topic": {"$ref": "#/$defs/Topic"}},
                "$defs": {
                    "Topic": {
                        "type": "object",
                        "properties": {"kind": {"type": "number"}},
                    }
                },
            }
        )

        assert first.__module__ != second.__module__

        for cls in [
            *self._generated_classes(first),
            *self._generated_classes(second),
        ]:
            resolved = getattr(importlib.import_module(cls.__module__), cls.__name__)
            assert resolved is cls, (
                f"{cls.__module__}.{cls.__name__} resolved to a different class"
            )

    def test_generated_models_validate_their_own_schema(self) -> None:
        model = create_model(
            {
                "type": "object",
                "properties": {"details": {"$ref": "#/$defs/Details"}},
                "$defs": {
                    "Details": {
                        "type": "object",
                        "properties": {"site": {"type": "string"}},
                    }
                },
            }
        )
        # a later conversion with the same generic type names must not affect it
        create_model(
            {
                "type": "object",
                "properties": {"other": {"$ref": "#/$defs/Other"}},
                "$defs": {
                    "Other": {
                        "type": "object",
                        "properties": {"kind": {"type": "number"}},
                        "required": ["kind"],
                    }
                },
            }
        )

        instance = model.model_validate({"details": {"site": "syd"}})
        assert model.model_validate(instance) is not None

    def test_same_schema_returns_the_same_class(
        self, schema_with_defs: dict[str, Any]
    ) -> None:
        first = create_model(schema_with_defs)
        second = create_model(copy.deepcopy(schema_with_defs))

        assert second is first

    def test_backends_do_not_share_classes(
        self, schema_with_defs: dict[str, Any]
    ) -> None:
        enabled = FeatureFlags.is_flag_enabled(DATAMODEL_CODE_GENERATOR_CONVERTER_FF)
        model = create_model(schema_with_defs)
        FeatureFlags.configure_flags(
            {DATAMODEL_CODE_GENERATOR_CONVERTER_FF: not enabled}
        )
        other = create_model(schema_with_defs)

        assert other is not model
        assert other.__module__ != model.__module__

    def test_checkpoint_resumes_in_a_process_that_converted_the_schema_before(
        self, tmp_path: Path
    ) -> None:
        enabled = FeatureFlags.is_flag_enabled(DATAMODEL_CODE_GENERATOR_CONVERTER_FF)
        script = tmp_path / "resume.py"
        script.write_text(textwrap.dedent(_RESUME_SCRIPT), encoding="utf-8")
        checkpoint = tmp_path / "checkpoint.bin"

        def run(step: str) -> None:
            proc = subprocess.run(
                [sys.executable, str(script), step, str(enabled), str(checkpoint)],
                capture_output=True,
                text=True,
                timeout=120,
                env={**os.environ, "PYTHONWARNINGS": "ignore"},
            )
            assert proc.returncode == 0, f"{step} failed:\n{proc.stderr[-2000:]}"

        run("suspend")
        run("resume")


_RESUME_SCRIPT = """
    import sys
    from pathlib import Path

    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    from uipath.core.feature_flags import FeatureFlags

    from uipath_langchain.agent.react.jsonschema_pydantic_converter import (
        DATAMODEL_CODE_GENERATOR_CONVERTER_FF,
        create_model,
    )

    SCHEMA = {
        "type": "object",
        "properties": {"invoice_file": {"$ref": "#/definitions/job-attachment"}},
        "required": ["invoice_file"],
        "definitions": {
            "job-attachment": {
                "type": "object",
                "properties": {"ID": {"type": "string"}},
                "required": ["ID"],
            }
        },
    }

    step, enabled, checkpoint = sys.argv[1], sys.argv[2] == "True", Path(sys.argv[3])
    FeatureFlags.configure_flags({DATAMODEL_CODE_GENERATOR_CONVERTER_FF: enabled})
    serde = JsonPlusSerializer()

    if step == "suspend":
        model = create_model(SCHEMA)
        value = model.model_validate({"invoice_file": {"ID": "a"}})
        checkpoint.write_bytes(serde.dumps_typed(value)[1])
    else:
        create_model(SCHEMA)  # another job of the same agent ran here first
        model = create_model(SCHEMA)
        restored = serde.loads_typed(("msgpack", checkpoint.read_bytes()))
        model.model_validate(restored)
"""
