from __future__ import annotations


def test_lookup_order_returns_the_order(tools):
    result = tools.lookup_order("ord-1002")
    assert result.ok is True
    assert result.data["total_usd"] == 340.0


def test_lookup_unknown_order_fails(tools):
    result = tools.lookup_order("ORD-9999")
    assert result.ok is False
    assert "not found" in result.error


def test_policy_lookup_finds_the_right_section(tools):
    assert tools.check_refund_policy("are digital downloads refundable").data["section"] == "Exclusions"


def test_full_refund_within_window(tools):
    decision = tools.evaluate_refund(tools.lookup_order("ORD-1001").data)
    assert decision.outcome == "full"
    assert decision.amount_usd == 120.0


def test_refund_above_threshold_needs_approval(tools):
    assert tools.evaluate_refund(tools.lookup_order("ORD-1002").data).outcome == "needs_approval"


def test_gift_cards_are_never_refundable(tools):
    assert tools.evaluate_refund(tools.lookup_order("ORD-1005").data).outcome == "not_eligible"


def test_in_transit_order_cannot_be_refunded(tools):
    assert tools.evaluate_refund(tools.lookup_order("ORD-1003").data).outcome == "not_eligible"


def test_damaged_within_fourteen_days_is_partial(tools):
    decision = tools.evaluate_refund(tools.lookup_order("ORD-1008").data)
    assert decision.outcome == "partial"
    assert decision.amount_usd <= 125.0


def test_issue_refund_refuses_above_the_threshold(tools):
    result = tools.issue_refund("ORD-1002", 340.0, "test")
    assert result.ok is False
    assert "approval" in result.error


def test_issue_refund_records_a_simulated_refund(tools):
    assert tools.issue_refund("ORD-1001", 120.0, "test").ok is True
    assert tools.refund_ledger == [{"order_id": "ORD-1001", "amount_usd": 120.0, "reason": "test"}]


def test_unknown_tool_is_rejected(tools):
    assert tools.call("delete_everything", {}).ok is False
