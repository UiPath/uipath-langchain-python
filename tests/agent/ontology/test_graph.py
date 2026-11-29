import pytest
from uipath.platform.ontology import RecordsQuery

from uipath_langchain.agent.ontology.graph.join import JoinError, JoinPlanner
from uipath_langchain.agent.ontology.graph.terms import ContextBuilder, TermIndex
from uipath_langchain.agent.ontology.graph.validate import RequestValidator
from uipath_langchain.agent.ontology.graph.walk import Neighbourhood


def test_validator_names_what_exists_for_a_field_that_does_not(ontology):
    problems = RequestValidator(ontology).check(
        "Shipment", RecordsQuery(select=["deliveryDate"])
    )
    assert len(problems) == 1 and "eta" in problems[0].message


def test_validator_refuses_an_unknown_operator(ontology):
    problems = RequestValidator(ontology).check(
        "SalesOrder", RecordsQuery(filter={"currency": {"equals": "EUR"}})
    )
    assert "not an operator" in problems[0].message


def test_validator_accepts_paths_through_relationships(ontology):
    request = RecordsQuery(
        select=["placedBy.customerName", "shippedBy.carrier"],
        filter={"shippedBy": {"isEmpty": True}},
    )
    assert RequestValidator(ontology).check("SalesOrder", request) == []


def test_planner_writes_object_fields_as_paths(ontology):
    request = JoinPlanner(ontology).read(
        "SalesOrder",
        ["SalesOrder.orderNumber", "Customer.customerName"],
        {"Shipment.shipmentStatus": {"eq": "40"}},
        ["-Customer.country"],
    )
    assert request.select == ["orderNumber", "placedBy.customerName"]
    assert request.filter == {"shippedBy.shipmentStatus": {"eq": "40"}}
    assert request.sort == ["-placedBy.country"]


def test_planner_refuses_sorting_through_a_to_many_relationship(ontology):
    with pytest.raises(JoinError):
        JoinPlanner(ontology).read("SalesOrder", ["orderNumber"], sort=["Shipment.eta"])


def test_context_finds_a_code_the_question_names(ontology):
    context = ContextBuilder(ontology, TermIndex(ontology)).context(
        "orders with a shipment in transit"
    )
    assert {"SalesOrder", "Shipment"} <= {o.name for o in context.objects}
    assert ("Shipment.shipmentStatus", "40", "in transit") in context.codes()


def test_neighbourhood_reads_to_one_as_paths_and_to_many_as_lists(ontology):
    plan = Neighbourhood(ontology).plan("SalesOrder")
    assert any(s.startswith("placedBy.") for s in plan.read.select)
    assert not plan.read.expand
    assert any(f.startswith("shippedBy.") for f in plan.read.select)
