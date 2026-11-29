from uipath_langchain.agent.ontology.framing import (
    DecisionChain,
    Frame,
    Handling,
    Option,
)
from uipath_langchain.agent.ontology.graph.terms import ContextBuilder, TermIndex


def context(ontology, question):
    return ContextBuilder(ontology, TermIndex(ontology)).context(question)


def test_a_qualifier_a_code_means_is_assumed(ontology):
    found = context(ontology, "orders whose shipment is in transit")
    decision = DecisionChain().decide(Frame(qualifier="in transit"), found)
    assert decision.handling is Handling.ASSUME and "'40'" in (decision.meaning or "")


def test_two_held_meanings_are_asked_in_conversation_and_assumed_alone(ontology):
    found = context(
        ontology, "show the open orders by order status and shipment status"
    )
    frame = Frame(
        qualifier="open",
        options=[
            Option(meaning="order not completed", ontology="SalesOrder.orderStatus"),
            Option(
                meaning="shipment not delivered", ontology="Shipment.shipmentStatus"
            ),
        ],
        assumption="order not completed",
    )
    assert DecisionChain().decide(frame, found).handling is Handling.ASK
    alone = DecisionChain().decide(frame, found, autonomous=True)
    assert (alone.handling, alone.meaning) == (Handling.ASSUME, "order not completed")


def test_a_named_record_is_answered(ontology):
    found = context(ontology, "status of order 4711")
    assert (
        DecisionChain().decide(Frame(named_record="4711"), found).handling
        is Handling.ANSWER
    )


def test_a_qualifier_that_is_the_named_record_is_not_asked_about(ontology):
    found = context(
        ontology, "show the open orders by order status and shipment status"
    )
    frame = Frame(
        named_record="the knee replacement claim for Medicare",
        qualifier="Medicare",
        options=[
            Option(meaning="order not completed", ontology="SalesOrder.orderStatus"),
            Option(
                meaning="shipment not delivered", ontology="Shipment.shipmentStatus"
            ),
        ],
        clarifying_question="Which Medicare?",
    )
    assert DecisionChain().decide(frame, found).handling is Handling.ANSWER


def test_a_listed_code_whose_meaning_is_not_the_qualifier_is_not_assumed(ontology):
    found = context(ontology, "open orders by order status")
    frame = Frame(qualifier="open", qualifier_meaning="SalesOrder.orderStatus = 'A'")
    assert DecisionChain().decide(frame, found).rule != "ListedMeaningRule"


def test_a_listed_code_that_says_the_qualifier_is_assumed(ontology):
    found = context(ontology, "completed orders by order status")
    frame = Frame(
        qualifier="completed", qualifier_meaning="SalesOrder.orderStatus = 'C'"
    )
    decision = DecisionChain().decide(frame, found)
    assert decision.handling is Handling.ASSUME


def test_a_superlative_is_never_asked_about(ontology):
    found = context(ontology, "which is the largest order by net amount or order date")
    frame = Frame(
        qualifier="largest",
        options=[
            Option(meaning="highest amount", ontology="SalesOrder.netAmount"),
            Option(meaning="latest", ontology="SalesOrder.orderDate"),
        ],
    )
    assert DecisionChain().decide(frame, found).handling is not Handling.ASK
