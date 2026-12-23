from collections.abc import Iterator
from typing import Annotated, Any, Optional

import pytest
from pydantic import BaseModel, Field, RootModel
from uipath.core.feature_flags import FeatureFlags

from uipath_langchain.agent.attachments.job_attachments import get_job_attachments
from uipath_langchain.agent.attachments.pydantic_json import (
    coerce_json_strings,
    extract_values_by_paths,
    get_json_paths_by_type,
)
from uipath_langchain.agent.react.jsonschema_pydantic_converter import (
    DATAMODEL_CODE_GENERATOR_CONVERTER_FF,
    create_model,
)


class Target(BaseModel):
    id: str


class Nested(BaseModel):
    target: Target
    name: str


class WithList(BaseModel):
    items: list[Target]


class WithOptional(BaseModel):
    target: Optional[Target] = None


class WithPipeUnion(BaseModel):
    target: Target | None = None


class WithNestedList(BaseModel):
    matrix: list[list[Target]]


class Mixed(BaseModel):
    direct: Target
    items: list[Target]
    nested: Nested
    plain: str


# -- get_json_paths_by_type: regular BaseModel ---------------------------------


class TestGetJsonPathsByType:
    def test_direct_field(self):
        paths = get_json_paths_by_type(Nested, "Target")
        assert paths == ["$.target"]

    def test_list_field(self):
        paths = get_json_paths_by_type(WithList, "Target")
        assert paths == ["$.items[*]"]

    def test_optional_field(self):
        paths = get_json_paths_by_type(WithOptional, "Target")
        assert paths == ["$.target"]

    def test_pipe_union_field(self):
        paths = get_json_paths_by_type(WithPipeUnion, "Target")
        assert paths == ["$.target"]

    def test_nested_list_of_lists(self):
        paths = get_json_paths_by_type(WithNestedList, "Target")
        assert paths == ["$.matrix[*][*]"]

    def test_mixed_fields(self):
        paths = get_json_paths_by_type(Mixed, "Target")
        assert set(paths) == {"$.direct", "$.items[*]", "$.nested.target"}

    def test_no_match(self):
        class Unrelated(BaseModel):
            name: str
            value: int

        paths = get_json_paths_by_type(Unrelated, "Target")
        assert paths == []

    def test_nested_model_in_list(self):
        class Outer(BaseModel):
            groups: list[Nested]

        paths = get_json_paths_by_type(Outer, "Target")
        assert paths == ["$.groups[*].target"]


# -- get_json_paths_by_type: RootModel -----------------------------------------


class TestGetJsonPathsByTypeRootModel:
    def test_root_model_single_object(self):
        Model = RootModel[Target]
        paths = get_json_paths_by_type(Model, "Target")
        assert paths == []

    def test_root_model_list_of_target(self):
        """Target is the leaf type itself — no nested fields of type Target within it."""
        Model = RootModel[list[Target]]
        paths = get_json_paths_by_type(Model, "Target")
        assert paths == []

    def test_root_model_list_of_nested(self):
        Model = RootModel[list[Nested]]
        paths = get_json_paths_by_type(Model, "Target")
        assert paths == ["$[*].target"]

    def test_root_model_list_of_list(self):
        Model = RootModel[list[list[Nested]]]
        paths = get_json_paths_by_type(Model, "Target")
        assert paths == ["$[*][*].target"]

    def test_root_model_primitive(self):
        Model = RootModel[str]
        paths = get_json_paths_by_type(Model, "Target")
        assert paths == []

    def test_root_model_list_of_primitives(self):
        Model = RootModel[list[str]]
        paths = get_json_paths_by_type(Model, "Target")
        assert paths == []

    def test_root_model_optional_list(self):
        Model = RootModel[Optional[list[Nested]]]
        paths = get_json_paths_by_type(Model, "Target")
        assert paths == ["$[*].target"]

    def test_root_model_optional_list_with_item_limits(self) -> None:
        Model = RootModel[Optional[Annotated[list[Nested], Field(min_length=1)]]]
        paths = get_json_paths_by_type(Model, "Target")
        assert paths == ["$[*].target"]


# -- extract_values_by_paths ---------------------------------------------------


class TestExtractValuesByPaths:
    def test_extract_from_dict(self):
        data = {"target": {"id": "1"}, "name": "test"}
        values = extract_values_by_paths(data, ["$.target"])
        assert values == [{"id": "1"}]

    def test_extract_from_list(self):
        data = {"items": [{"id": "1"}, {"id": "2"}]}
        values = extract_values_by_paths(data, ["$.items[*]"])
        assert values == [{"id": "1"}, {"id": "2"}]

    def test_extract_from_pydantic_model(self):
        obj = Nested(target=Target(id="1"), name="test")
        values = extract_values_by_paths(obj, ["$.target"])
        assert values == [{"id": "1"}]

    def test_extract_multiple_paths(self):
        data = {
            "direct": {"id": "1"},
            "items": [{"id": "2"}, {"id": "3"}],
        }
        values = extract_values_by_paths(data, ["$.direct", "$.items[*]"])
        assert values == [{"id": "1"}, {"id": "2"}, {"id": "3"}]

    def test_extract_no_paths(self):
        values = extract_values_by_paths({"a": 1}, [])
        assert values == []

    def test_extract_path_not_found(self):
        values = extract_values_by_paths({"a": 1}, ["$.missing"])
        assert values == []


# -- get_json_paths_by_type: dynamic models from create_model ------------------


class TestGetJsonPathsByTypeDynamic:
    """Exercise _get_target_type pseudo-module lookup with dynamic models."""

    def test_direct_ref(self) -> None:
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "attachment": {"$ref": "#/definitions/job-attachment"},
                "name": {"type": "string"},
            },
            "definitions": {
                "job-attachment": {
                    "type": "object",
                    "properties": {
                        "ID": {"type": "string"},
                        "FullName": {"type": "string"},
                    },
                }
            },
        }
        model = create_model(schema)
        paths = get_json_paths_by_type(model, "__Job_attachment")
        assert paths == ["$.attachment"]

    def test_array_ref(self) -> None:
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {"$ref": "#/definitions/job-attachment"},
                }
            },
            "definitions": {
                "job-attachment": {
                    "type": "object",
                    "properties": {"ID": {"type": "string"}},
                }
            },
        }
        model = create_model(schema)
        paths = get_json_paths_by_type(model, "__Job_attachment")
        assert paths == ["$.items[*]"]

    def test_nested_ref_only_in_defs(self) -> None:
        """Type referenced only by another $def, not directly by root."""
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "order": {"$ref": "#/$defs/Order"},
            },
            "$defs": {
                "Order": {
                    "type": "object",
                    "properties": {
                        "item": {"$ref": "#/$defs/Item"},
                        "quantity": {"type": "integer"},
                    },
                },
                "Item": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                    },
                },
            },
        }
        model = create_model(schema)
        paths = get_json_paths_by_type(model, "__Item")
        assert paths == ["$.order.item"]


class TestJsonPathsWithAliasedFields:
    """Verify JSONPath extraction works with renamed fields from create_model."""

    def test_underscore_field_jsonpath(self) -> None:
        """JSONPath must use original '_file' name, not Python 'file'."""
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "_file": {"$ref": "#/definitions/job-attachment"},
                "name": {"type": "string"},
            },
            "definitions": {
                "job-attachment": {
                    "type": "object",
                    "properties": {
                        "ID": {"type": "string"},
                        "full_name": {"type": "string"},
                    },
                }
            },
        }
        model = create_model(schema)
        paths = get_json_paths_by_type(model, "__Job_attachment")
        assert paths == ["$._file"]

    def test_reserved_field_jsonpath(self) -> None:
        """JSONPath must use original 'copy' name."""
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "copy": {"$ref": "#/definitions/job-attachment"},
            },
            "definitions": {
                "job-attachment": {
                    "type": "object",
                    "properties": {
                        "ID": {"type": "string"},
                        "full_name": {"type": "string"},
                    },
                }
            },
        }
        model = create_model(schema)
        paths = get_json_paths_by_type(model, "__Job_attachment")
        assert paths == ["$.copy"]

    def test_underscore_field_extract_from_dict(self) -> None:
        """extract_values_by_paths must find values using alias-keyed dicts."""
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "_file": {"$ref": "#/definitions/job-attachment"},
                "name": {"type": "string"},
            },
            "definitions": {
                "job-attachment": {
                    "type": "object",
                    "properties": {
                        "ID": {"type": "string"},
                        "full_name": {"type": "string"},
                    },
                }
            },
        }
        model = create_model(schema)
        paths = get_json_paths_by_type(model, "__Job_attachment")
        data = {"_file": {"ID": "uuid-1", "full_name": "report.pdf"}, "name": "test"}
        values = extract_values_by_paths(data, paths)
        assert len(values) == 1
        assert values[0]["ID"] == "uuid-1"

    def test_underscore_field_list_jsonpath(self) -> None:
        """Underscore attachment field inside a list."""
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "_files": {
                    "type": "array",
                    "items": {"$ref": "#/definitions/job-attachment"},
                },
            },
            "definitions": {
                "job-attachment": {
                    "type": "object",
                    "properties": {
                        "ID": {"type": "string"},
                        "full_name": {"type": "string"},
                    },
                }
            },
        }
        model = create_model(schema)
        paths = get_json_paths_by_type(model, "__Job_attachment")
        assert paths == ["$._files[*]"]


# -- coerce_json_strings: no schema (blind coercion) --------------------------


class TestCoerceJsonStringsNoSchema:
    """Without a schema, all parseable strings are coerced."""

    def test_no_coercion_needed(self) -> None:
        data = {"name": "test", "count": 42}
        assert coerce_json_strings(data) == data

    def test_json_object_string(self) -> None:
        data = {"metadata": '{"size": "99353"}'}
        assert coerce_json_strings(data) == {"metadata": {"size": "99353"}}

    def test_python_repr_string(self) -> None:
        data = {"metadata": "{'size': '99353'}"}
        assert coerce_json_strings(data) == {"metadata": {"size": "99353"}}

    def test_nested_in_dict(self) -> None:
        data = {"attachment": {"metadata": '{"size": 1024}', "name": "file.pdf"}}
        assert coerce_json_strings(data) == {
            "attachment": {"metadata": {"size": 1024}, "name": "file.pdf"}
        }

    def test_in_list_items(self) -> None:
        data = {
            "items": [
                {"metadata": '{"size": 100}', "name": "a.pdf"},
                {"metadata": {"size": 200}, "name": "b.pdf"},
            ]
        }
        assert coerce_json_strings(data) == {
            "items": [
                {"metadata": {"size": 100}, "name": "a.pdf"},
                {"metadata": {"size": 200}, "name": "b.pdf"},
            ]
        }

    def test_invalid_string_unchanged(self) -> None:
        data = {"metadata": "not valid json"}
        assert coerce_json_strings(data) == data

    def test_json_array_string(self) -> None:
        data = {"tags": "[1, 2, 3]"}
        assert coerce_json_strings(data) == {"tags": [1, 2, 3]}

    def test_plain_string_unchanged(self) -> None:
        data = {"name": "hello world"}
        assert coerce_json_strings(data) == data

    def test_empty_dict(self) -> None:
        assert coerce_json_strings({}) == {}

    def test_dict_value_unchanged(self) -> None:
        data = {"metadata": {"already": "a dict"}}
        assert coerce_json_strings(data) == data

    def test_json_primitives_unchanged(self) -> None:
        """JSON primitives (numbers, booleans) stay as strings."""
        data = {"value": "42", "flag": "true"}
        assert coerce_json_strings(data) == data

    def test_non_dict_passthrough(self) -> None:
        assert coerce_json_strings(42) == 42
        assert coerce_json_strings(None) is None
        assert coerce_json_strings(True) is True


# -- coerce_json_strings: with schema -----------------------------------------


class TestCoerceJsonStringsWithSchema:
    """With a schema, str-typed fields are protected from coercion."""

    def test_str_field_preserved_dict_field_coerced(self) -> None:
        """The real-world Analyze_Files scenario."""

        class AttachmentInput(BaseModel):
            ID: str
            FullName: str
            MimeType: str
            Metadata: dict[str, Any] | None = None

        class AnalyzeFilesInput(BaseModel):
            analysisTask: str
            attachments: list[AttachmentInput]

        data = {
            "analysisTask": '{"instruction": "summarize the document"}',
            "attachments": [
                {
                    "ID": "550e8400-e29b-41d4-a716-446655440000",
                    "FullName": "report.pdf",
                    "MimeType": "application/pdf",
                    "Metadata": '{"size": "99353"}',
                }
            ],
        }
        result = coerce_json_strings(data, AnalyzeFilesInput)

        assert result["attachments"][0]["Metadata"] == {"size": "99353"}
        assert isinstance(result["analysisTask"], str)
        assert result["analysisTask"] == '{"instruction": "summarize the document"}'

    def test_python_repr_with_schema(self) -> None:
        """Single-quoted Python repr is coerced for dict fields."""

        class Inner(BaseModel):
            Metadata: dict[str, Any] | None = None

        class Outer(BaseModel):
            item: Inner

        data = {"item": {"Metadata": "{'size': '99353'}"}}
        result = coerce_json_strings(data, Outer)
        assert result["item"]["Metadata"] == {"size": "99353"}

    def test_unknown_field_coerced(self) -> None:
        """Fields not in the schema fall back to blind coercion."""

        class Schema(BaseModel):
            name: str

        data = {"name": "test", "extra": '{"a": 1}'}
        result = coerce_json_strings(data, Schema)
        assert result["name"] == "test"
        assert result["extra"] == {"a": 1}

    def test_nested_model_field_recurses(self) -> None:
        """BaseModel-typed fields recurse with child schema."""

        class Child(BaseModel):
            value: str
            data: dict[str, Any] | None = None

        class Parent(BaseModel):
            child: Child

        result = coerce_json_strings(
            {"child": {"value": '{"x": 1}', "data": '{"y": 2}'}}, Parent
        )
        assert result["child"]["value"] == '{"x": 1}'
        assert result["child"]["data"] == {"y": 2}


class TestBuildOrderIndependence:
    """Detection must not depend on which dynamic model was built last."""

    _SCHEMA = {
        "type": "object",
        "properties": {"doc": {"$ref": "#/$defs/Job_attachment"}},
        "$defs": {
            "Job_attachment": {
                "type": "object",
                "properties": {
                    "ID": {"type": "string"},
                    "FullName": {"type": "string"},
                    "MimeType": {"type": "string"},
                },
            }
        },
    }

    _ATTACHMENT_ID = "123e4567-e89b-12d3-a456-426614174000"

    def _data(self) -> dict[str, Any]:
        return {
            "doc": {
                "ID": self._ATTACHMENT_ID,
                "FullName": "file.pdf",
                "MimeType": "application/pdf",
            }
        }

    def test_first_model_still_detected_after_second_build(self) -> None:
        """Building a second attachment model must not blank out the first."""
        first = create_model(self._SCHEMA)
        assert get_json_paths_by_type(first, "__Job_attachment") == ["$.doc"]

        # The second build overwrites the shared module's marker; the first
        # model's per-class marker keeps its detection working.
        create_model(self._SCHEMA)
        assert get_json_paths_by_type(first, "__Job_attachment") == ["$.doc"]

    def test_get_job_attachments_after_second_build(self) -> None:
        """User-facing attachment extraction must survive a later dynamic build."""
        first = create_model(self._SCHEMA)

        attachments = get_job_attachments(first, self._data())
        assert [str(att.id) for att in attachments] == [self._ATTACHMENT_ID]

        # Building a second model with the same JobAttachment definition must
        # not blank out extraction on the first model.
        create_model(self._SCHEMA)

        attachments = get_job_attachments(first, self._data())
        assert [str(att.id) for att in attachments] == [self._ATTACHMENT_ID]


# -- wrapped annotations: arrays with item limits ------------------------------


_JOB_ATTACHMENT_DEFINITION: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ID": {"type": "string"},
        "FullName": {"type": "string"},
        "MimeType": {"type": "string"},
    },
}

_FILE_ARRAY: dict[str, Any] = {
    "type": "array",
    "items": {"$ref": "#/definitions/job-attachment"},
}

_FILE_IDS = [
    "123e4567-e89b-12d3-a456-426614174000",
    "223e4567-e89b-12d3-a456-426614174001",
]


def _file(file_id: str) -> dict[str, str]:
    return {"ID": file_id, "FullName": "file.pdf", "MimeType": "application/pdf"}


def _attachment_schema(
    properties: dict[str, Any], required: list[str] | None = None
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "definitions": {"job-attachment": _JOB_ATTACHMENT_DEFINITION},
    }


@pytest.fixture(params=[False, True], ids=["legacy", "code-generator"])
def converter_backend(request: pytest.FixtureRequest) -> Iterator[None]:
    FeatureFlags.reset_flags()
    FeatureFlags.configure_flags({DATAMODEL_CODE_GENERATOR_CONVERTER_FF: request.param})
    yield
    FeatureFlags.reset_flags()


@pytest.mark.usefixtures("converter_backend")
class TestArraysWithItemLimits:
    @pytest.mark.parametrize("required", [[], ["files"]], ids=["optional", "required"])
    @pytest.mark.parametrize(
        "limits",
        [
            {},
            {"minItems": 0},
            {"minItems": 1},
            {"maxItems": 5},
            {"minItems": 1, "maxItems": 5},
        ],
        ids=["none", "min0", "min1", "max5", "min1-max5"],
    )
    def test_file_array(self, required: list[str], limits: dict[str, int]) -> None:
        model = create_model(
            _attachment_schema({"files": {**_FILE_ARRAY, **limits}}, required)
        )
        data = {"files": [_file(file_id) for file_id in _FILE_IDS]}

        assert get_json_paths_by_type(model, "__Job_attachment") == ["$.files[*]"]
        attachments = get_job_attachments(model, data)
        assert [str(att.id) for att in attachments] == _FILE_IDS

    def test_optional_array_in_nested_object(self) -> None:
        payload = {
            "type": "object",
            "properties": {"files": {**_FILE_ARRAY, "maxItems": 5}},
        }
        model = create_model(_attachment_schema({"payload": payload}))
        data = {"payload": {"files": [_file(file_id) for file_id in _FILE_IDS]}}

        assert get_json_paths_by_type(model, "__Job_attachment") == [
            "$.payload.files[*]"
        ]
        attachments = get_job_attachments(model, data)
        assert [str(att.id) for att in attachments] == _FILE_IDS

    @pytest.mark.parametrize(
        "items",
        [
            {"$ref": "#/definitions/Entry"},
            {"anyOf": [{"$ref": "#/definitions/Entry"}, {"type": "null"}]},
        ],
        ids=["model", "nullable-model"],
    )
    def test_str_field_of_array_item_stays_a_string(
        self, items: dict[str, Any]
    ) -> None:
        model = create_model(
            {
                "type": "object",
                "properties": {
                    "entries": {"type": "array", "minItems": 1, "items": items}
                },
                "definitions": {
                    "Entry": {
                        "type": "object",
                        "properties": {"note": {"type": "string"}},
                        "required": ["note"],
                    }
                },
            }
        )
        data = {"entries": [{"note": '{"a": 1}'}]}

        assert coerce_json_strings(data, model) == data


@pytest.mark.usefixtures("converter_backend")
class TestNestedArraysWithItemLimits:
    @pytest.mark.parametrize("required", [[], ["groups"]], ids=["optional", "required"])
    def test_inner_array_with_limits(self, required: list[str]) -> None:
        groups = {"type": "array", "items": {**_FILE_ARRAY, "minItems": 1}}
        model = create_model(_attachment_schema({"groups": groups}, required))
        data = {"groups": [[_file(file_id)] for file_id in _FILE_IDS]}

        assert get_json_paths_by_type(model, "__Job_attachment") == ["$.groups[*][*]"]
        attachments = get_job_attachments(model, data)
        assert [str(att.id) for att in attachments] == _FILE_IDS


@pytest.mark.usefixtures("converter_backend")
class TestOptionalAndUnionFieldsWithLimits:
    @pytest.mark.parametrize(
        "limits", [{"minItems": 1}, {"maxItems": 5}], ids=["min1", "max5"]
    )
    def test_nullable_file_array(self, limits: dict[str, int]) -> None:
        files = {"anyOf": [{**_FILE_ARRAY, **limits}, {"type": "null"}]}
        model = create_model(_attachment_schema({"files": files}))
        data = {"files": [_file(file_id) for file_id in _FILE_IDS]}

        assert get_json_paths_by_type(model, "__Job_attachment") == ["$.files[*]"]
        attachments = get_job_attachments(model, data)
        assert [str(att.id) for att in attachments] == _FILE_IDS

    @pytest.mark.parametrize(
        "converter_backend", [False], indirect=True, ids=["legacy"]
    )
    def test_file_array_or_string_accepts_a_string(self) -> None:
        files = {"anyOf": [{**_FILE_ARRAY, "maxItems": 5}, {"type": "string"}]}
        model = create_model(_attachment_schema({"files": files}))

        assert get_job_attachments(model, {"files": "hello"}) == []

    def test_array_of_nullable_union_definition_accepts_a_string(self) -> None:
        schema = _attachment_schema(
            {"files": {"type": "array", "items": {"$ref": "#/definitions/T"}}}
        )
        schema["definitions"]["T"] = {
            "anyOf": [
                {"$ref": "#/definitions/job-attachment"},
                {"type": "string"},
                {"type": "null"},
            ]
        }

        assert get_job_attachments(create_model(schema), {"files": ["hello"]}) == []

    def test_optional_limited_string_stays_a_string(self) -> None:
        note = {"type": "string", "maxLength": 50}
        model = create_model(_attachment_schema({"note": note}))
        data = {"note": '{"a": 1}'}

        assert coerce_json_strings(data, model) == data

    @pytest.mark.parametrize(
        "converter_backend", [True], indirect=True, ids=["code-generator"]
    )
    def test_self_referencing_array(self) -> None:
        array = {"type": "array", "items": {"$ref": "#/definitions/T"}, "minItems": 1}
        schema = _attachment_schema({"t": {"$ref": "#/definitions/T"}})
        schema["definitions"]["T"] = {"anyOf": [array, {"type": "null"}]}

        model = create_model(schema)

        assert get_job_attachments(model, {"t": [[]]}) == []


class TestRecursiveModels:
    def test_file_in_recursive_model(self) -> None:
        node = {
            "type": "object",
            "properties": {
                "file": {"$ref": "#/definitions/job-attachment"},
                "children": {
                    "type": "array",
                    "items": {"$ref": "#/definitions/Node"},
                    "maxItems": 10,
                },
            },
        }
        schema = _attachment_schema({"root": {"$ref": "#/definitions/Node"}})
        schema["definitions"]["Node"] = node

        model = create_model(schema)

        assert get_json_paths_by_type(model, "__Job_attachment") == ["$.root.file"]

    def test_same_model_in_sibling_fields(self) -> None:
        holder = {
            "type": "object",
            "properties": {"file": {"$ref": "#/definitions/job-attachment"}},
        }
        ref = {"$ref": "#/definitions/Holder"}
        schema = _attachment_schema({"first": ref, "second": ref})
        schema["definitions"]["Holder"] = holder

        model = create_model(schema)

        assert get_json_paths_by_type(model, "__Job_attachment") == [
            "$.first.file",
            "$.second.file",
        ]


class TestArraysOfUnions:
    def test_union_with_string_is_not_a_file_array(self) -> None:
        items = {
            "anyOf": [{"$ref": "#/definitions/job-attachment"}, {"type": "string"}]
        }
        model = create_model(_attachment_schema({"x": {**_FILE_ARRAY, "items": items}}))

        assert get_json_paths_by_type(model, "__Job_attachment") == []
        assert get_job_attachments(model, {"x": ["hello"]}) == []

    def test_nullable_file_items(self) -> None:
        items = {"anyOf": [{"$ref": "#/definitions/job-attachment"}, {"type": "null"}]}
        model = create_model(_attachment_schema({"x": {**_FILE_ARRAY, "items": items}}))

        assert get_json_paths_by_type(model, "__Job_attachment") == ["$.x[*]"]

    def test_union_of_models_coerces_stringified_values(self) -> None:
        items = {"anyOf": [{"$ref": "#/definitions/A"}, {"$ref": "#/definitions/B"}]}
        model = create_model(
            {
                "type": "object",
                "properties": {"x": {"type": "array", "items": items}},
                "definitions": {
                    "A": {"type": "object", "properties": {"v": {"type": "string"}}},
                    "B": {"type": "object", "properties": {"v": {"type": "object"}}},
                },
            }
        )

        coerced = coerce_json_strings({"x": [{"v": '{"z":1}'}]}, model)

        assert coerced == {"x": [{"v": {"z": 1}}]}
