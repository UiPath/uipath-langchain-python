"""The whole agent on UiPath's agent graph, with a scripted model: a query, an investigation that
walks the anchor's neighbourhood, and a conversation that asks back and resumes."""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from uipath.agent.react import END_EXECUTION_TOOL

from uipath_langchain.agent.ontology import Frame, OntologyAgent
from uipath_langchain.agent.ontology.framing import Anchor, Mode, Option
from uipath_langchain.agent.ontology.graph.held import HeldOntology


class ScriptedModel(BaseChatModel):
    """Answers each call with the next scripted message; the frame comes from ``frames``."""

    replies: list[Any] = []
    frames: list[Frame] = []
    seen: list[list[Any]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.seen.append(list(messages))
        reply = self.replies.pop(0)
        message = reply if isinstance(reply, AIMessage) else AIMessage(content=reply)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda _: self.frames.pop(0))


def ended(**output: Any) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": END_EXECUTION_TOOL.name, "args": output, "id": "end-1"}],
    )


def agent(ontology: HeldOntology, client, model, autonomous=False) -> OntologyAgent:
    return OntologyAgent(client, ontology, model, autonomous=autonomous)


async def test_query_runs_the_tool_loop_to_a_typed_answer(ontology, client_for):
    client, _ = client_for()
    model = ScriptedModel(
        replies=[ended(answer="3 orders", partial=False)], frames=[Frame()]
    )
    reply = await agent(ontology, client, model).ask("how many orders are there")
    assert (reply.text, reply.route, reply.handling) == ("3 orders", "query", "answer")


async def test_investigation_walks_the_anchor_and_reads_incoming_records(
    ontology, client_for
):
    order = {
        "$id": "SalesOrder/4711",
        "orderNumber": "4711",
        "placedBy": {"$id": "Customer/1"},
        "shippedBy": [{"$id": "Shipment/Z1", "shipmentStatus": "40"}],
    }
    client, transport = client_for(("records/SalesOrder", 200, {"data": [order]}))
    frame = Frame(
        mode=Mode.INVESTIGATE,
        named_record="4711",
        anchor=Anchor(object="SalesOrder", filter={"orderNumber": {"eq": "4711"}}),
    )
    model = ScriptedModel(
        replies=["Order 4711 waits on shipment Z1, in transit (40)."], frames=[frame]
    )
    reply = await agent(ontology, client, model).ask("why is order 4711 late")
    assert reply.route == "walk" and "in transit" in reply.text
    assert transport.sent[0][2]["filter"] == {"orderNumber": {"eq": "4711"}}
    assert [s.label for s in reply.steps][0] == "POST records/SalesOrder"


async def test_conversation_asks_back_resumes_with_the_reply_and_remembers_the_turn(
    ontology, client_for
):
    client, _ = client_for()
    asked = Frame(
        qualifier="open",
        options=[
            Option(meaning="order not completed", ontology="SalesOrder.orderStatus"),
            Option(
                meaning="shipment not delivered", ontology="Shipment.shipmentStatus"
            ),
        ],
        clarifying_question="Open as in not completed, or not yet delivered?",
    )
    model = ScriptedModel(
        replies=[ended(answer="2 orders not delivered"), ended(answer="UPS and DHL")],
        frames=[asked, Frame()],
    )
    ontology_agent = agent(ontology, client, model)
    first = await ontology_agent.ask(
        "show the open orders by order status and shipment status", conversation="c-1"
    )
    assert first.clarification and first.clarification.options == [
        "order not completed",
        "shipment not delivered",
    ]

    resumed = await ontology_agent.reply("c-1", "2")
    assert (
        resumed.text == "2 orders not delivered"
        and resumed.meaning == "shipment not delivered"
    )

    follow_up = await ontology_agent.ask("which carriers ship them", conversation="c-1")
    assert follow_up.text == "UPS and DHL"
    prompt = model.seen[-1][-1].content
    assert "Conversation so far" in prompt and "2 orders not delivered" in prompt


async def test_autonomous_agent_never_asks(ontology, client_for):
    client, _ = client_for()
    asked = Frame(
        qualifier="open",
        options=[
            Option(meaning="order not completed", ontology="SalesOrder.orderStatus"),
            Option(
                meaning="shipment not delivered", ontology="Shipment.shipmentStatus"
            ),
        ],
        assumption="order not completed",
    )
    model = ScriptedModel(replies=[ended(answer="5 orders")], frames=[asked])
    reply = await agent(ontology, client, model, autonomous=True).ask(
        "show the open orders by order status and shipment status"
    )
    assert reply.clarification is None and reply.meaning == "order not completed"


async def test_the_models_raise_error_is_the_answer_not_a_failed_run(
    ontology, client_for
):
    from uipath.agent.react import RAISE_ERROR_TOOL

    client, _ = client_for()
    raised = AIMessage(
        content="",
        tool_calls=[
            {
                "name": RAISE_ERROR_TOOL.name,
                "id": "raise-1",
                "args": {
                    "message": "The ontology has no invoices.",
                    "details": "It holds orders, customers and shipments.",
                },
            }
        ],
    )
    model = ScriptedModel(replies=[raised], frames=[Frame()])
    reply = await agent(ontology, client, model).ask("show me the unpaid invoices")
    assert "no invoices" in reply.text and "orders" in reply.text


async def test_a_why_question_is_investigated_whatever_mode_the_frame_chose(
    ontology, client_for
):
    order = {"$id": "SalesOrder/4715", "orderNumber": "4715", "orderStatus": "A"}
    client, _ = client_for(("records/SalesOrder", 200, {"data": [order]}))
    frame = Frame(
        named_record="Miller",
        anchor=Anchor(
            object="SalesOrder",
            filter={"placedBy.customerName": {"contains": "Miller"}},
        ),
    )
    model = ScriptedModel(replies=["4715 is not yet processed."], frames=[frame])
    reply = await agent(ontology, client, model).ask(
        "Which of Miller's orders are holding up delivery, and why?"
    )
    assert reply.route == "walk"
