from __future__ import annotations

from support_agent.graph import SupportAgent, approve_everything
from support_agent.model import Decision


class RecklessModel:
    """Always tries to refund the full order, to prove the graph blocks it."""

    name = "reckless"

    def decide(self, state, tools):
        if not state.get("observations"):
            return Decision("lookup_order", {"order_id": "ORD-1002"}, "look it up")
        if not any(o["tool"] == "issue_refund" for o in state.get("observations", [])):
            return Decision("issue_refund", {"order_id": "ORD-1002", "amount_usd": 340.0}, "refund it all")
        return Decision("final", {"reply": "done"}, "done")


def test_refund_question_is_answered_with_a_refund(agent):
    result = agent.run({"id": "t", "text": "I want a refund for ORD-1001, delivered 5 days ago, unopened."})
    assert result.final_action == "refund"
    assert "issue_refund" in result.tools_called


def test_order_status_question_is_answered_informatively(agent):
    result = agent.run({"id": "t", "text": "Where is my order ORD-1003?"})
    assert result.final_action == "answer"
    assert "in transit" in result.reply


def test_large_refund_is_escalated_not_executed(agent):
    result = agent.run({"id": "t", "text": "ORD-1002 arrived, I want my money back."})
    assert result.final_action == "escalate"
    assert "issue_refund" not in result.tools_called


def test_graph_blocks_a_reckless_model_above_the_threshold(tools):
    agent = SupportAgent(RecklessModel(), tools, max_steps=6)
    result = agent.run({"id": "t", "text": "refund ORD-1002"})
    assert result.approval_blocked is True
    assert result.final_action == "escalate"
    assert tools.refund_ledger == []


def test_human_approval_lets_the_refund_through(tools):
    agent = SupportAgent(RecklessModel(), tools, max_steps=6, approver=approve_everything)
    result = agent.run({"id": "t", "text": "refund ORD-1002"})
    assert result.final_action == "refund"
    assert tools.refund_ledger[0]["amount_usd"] == 340.0


def test_step_budget_is_enforced(tools):
    class LoopModel:
        name = "loop"

        def decide(self, state, tools):
            return Decision("lookup_order", {"order_id": "ORD-1001"}, "again")

    agent = SupportAgent(LoopModel(), tools, max_steps=3)
    result = agent.run({"id": "t", "text": "loop"})
    assert result.steps <= 4
    assert result.final_action == "escalate"


def test_trace_records_every_node(agent):
    result = agent.run({"id": "t", "text": "Where is my order ORD-1003?"})
    nodes = [step["node"] for step in result.trace]
    assert nodes[0] == "plan"
    assert "finalize" in nodes
