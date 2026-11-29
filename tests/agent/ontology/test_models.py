"""The SDK reads and writes uipath-platform's ontology models; what it relies on is held here."""

from uipath.platform.ontology import FilterOperator, RecordsQuery, RecordsResult


def test_the_validator_knows_every_operator_the_service_takes():
    assert {"eq", "in", "contains", "isNull", "isEmpty"} <= FilterOperator.names()


def test_a_read_and_its_answer_round_trip():
    assert RecordsQuery(select=["placedBy.customerName"]).body() == {
        "select": ["placedBy.customerName"]
    }
    answer = RecordsResult.model_validate(
        {"data": [{"$id": "SalesOrder/1", "placedBy": {"$id": "Customer/9"}}]}
    )
    assert (answer.data[0].key, answer.data[0].fields()["placedBy"]["$id"]) == (
        "1",
        "Customer/9",
    )
