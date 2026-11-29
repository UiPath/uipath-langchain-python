import json

from uipath_langchain.agent.ontology.graph.terms import ContextBuilder, TermIndex
from uipath_langchain.agent.ontology.tools import OntologyToolkit


def toolkit(ontology, client):
    return OntologyToolkit(
        client, ontology, ContextBuilder(ontology, TermIndex(ontology))
    )


async def test_wrong_field_is_not_sent(ontology, client_for):
    client, transport = client_for()
    text = await toolkit(ontology, client).read_records(
        object_name="Shipment", select=["deliveryDate"]
    )
    assert text.startswith("Not sent") and transport.sent == []


async def test_empty_read_retries_by_the_distinctive_word(ontology, client_for):
    client, transport = client_for(
        ("records/Customer", 200, {"data": []}),
        (
            "records/Customer",
            200,
            {"data": [{"$id": "Customer/1", "customerName": "Miller Plumbing Ltd"}]},
        ),
    )
    text = await toolkit(ontology, client).read_records(
        object_name="Customer",
        select=["customerName"],
        filter={"customerName": {"eq": "Miller Plumbing"}},
    )
    assert "Miller" in text
    assert transport.sent[1][2]["filter"] == {"customerName": {"contains": "Plumbing"}}


async def test_summed_amounts_are_grouped_by_currency(ontology, client_for):
    client, transport = client_for(
        ("aggregate", 200, {"columns": [], "rows": [], "rowCount": 0})
    )
    await toolkit(ontology, client).aggregate_records(
        object_name="SalesOrder", measures={"total": {"sum": "netAmount"}}
    )
    assert transport.sent[0][2]["groupBy"] == ["currency"]


async def test_planned_read_sends_one_joined_request(ontology, client_for):
    client, transport = client_for(("records/SalesOrder", 200, {"data": []}))
    await toolkit(ontology, client).plan_read(
        object_name="SalesOrder", fields=["Customer.customerName"]
    )
    assert transport.sent[0][2]["select"] == ["placedBy.customerName"]


async def test_refusal_is_returned_for_the_model_to_correct(ontology, client_for):
    refusal = {
        "code": "UNKNOWN_FIELD",
        "detail": "No field x",
        "errors": [{"pointer": "/select/0", "didYouMean": ["eta"]}],
    }
    client, _ = client_for(("records/Shipment", 400, refusal))
    text = await toolkit(ontology, client).read_records(
        object_name="Shipment", select=["eta"]
    )
    assert (
        text.startswith("Refused")
        and json.loads(text[len("Refused: ") :])["code"] == "UNKNOWN_FIELD"
    )


async def test_tools_are_typed_langchain_tools(ontology, client_for):
    client, _ = client_for()
    names = {t.name for t in toolkit(ontology, client).tools()}
    assert {
        "plan_read",
        "read_records",
        "aggregate_records",
        "describe_object",
    } <= names


async def test_a_request_the_check_stops_is_reported_as_caught(ontology, client_for):
    seen: list[tuple[str, bool, str]] = []
    client, _ = client_for()
    observed = client.observed(
        lambda label, body, ok, detail: seen.append((label, ok, detail))
    )
    await toolkit(ontology, observed).read_records(
        object_name="Shipment", select=["deliveryDate"]
    )
    assert (
        seen and seen[0][0] == "checked/POST records/Shipment" and seen[0][1] is False
    )
    assert "deliveryDate" in seen[0][2]


async def test_a_refused_request_keeps_the_whole_problem(ontology, client_for):
    refusal = {
        "code": "SOURCE_REJECTED",
        "detail": "Data Fabric answered HTTP 400",
        "errors": [{"pointer": "/filter", "fix": "Filter on the order"}],
    }
    seen: list[tuple[str, dict, bool, str]] = []
    client, _ = client_for(("records/Shipment", 400, refusal))
    observed = client.observed(lambda *step: seen.append(step))
    await toolkit(ontology, observed).read_records(
        object_name="Shipment", select=["eta"], filter={"carrier": {"eq": "DHL"}}
    )
    line, body, accepted, detail = seen[0]
    assert line == "POST records/Shipment" and not accepted
    assert body["filter"] == {"carrier": {"eq": "DHL"}}
    assert json.loads(detail)["errors"][0]["fix"] == "Filter on the order"
