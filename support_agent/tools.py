"""Tools the agent can call, plus the refund policy engine they sit on.

The tools read fixtures (orders, policies) so the whole agent runs offline and a
test can assert an exact decision. ``issue_refund`` never moves money: it records
a simulated refund in an in-memory ledger, and the graph refuses to call it above
the approval threshold without a human decision.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

APPROVAL_THRESHOLD_USD = 200.0


@dataclass
class ToolResult:
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    error: str = ""


@dataclass
class RefundDecision:
    outcome: str  # full | partial | not_eligible | needs_approval
    amount_usd: float
    reason: str


class SupportTools:
    def __init__(self, orders_path: Path, policies_path: Path) -> None:
        self.orders = {row["order_id"]: row for row in json.loads(Path(orders_path).read_text(encoding="utf-8"))}
        self.policy_text = Path(policies_path).read_text(encoding="utf-8")
        self.policy_sections = self._split_policy(self.policy_text)
        self.refund_ledger: list[dict[str, Any]] = []
        self.escalations: list[dict[str, Any]] = []

    @staticmethod
    def _split_policy(text: str) -> dict[str, str]:
        sections: dict[str, str] = {}
        current = "intro"
        buffer: list[str] = []
        for line in text.splitlines():
            if line.startswith("## "):
                if buffer:
                    sections[current] = "\n".join(buffer).strip()
                current = line[3:].strip()
                buffer = []
                continue
            if line.startswith("# "):
                continue
            buffer.append(line)
        if buffer:
            sections[current] = "\n".join(buffer).strip()
        return sections

    # --- tools -----------------------------------------------------------
    def lookup_order(self, order_id: str) -> ToolResult:
        order = self.orders.get(order_id.strip().upper())
        if not order:
            return ToolResult(ok=False, error=f"order {order_id} not found")
        return ToolResult(ok=True, data=order)

    def check_refund_policy(self, query: str) -> ToolResult:
        terms = [t for t in re.findall(r"[a-z]+", query.lower()) if len(t) > 3]
        best_name, best_score = "", 0
        for name, body in self.policy_sections.items():
            score = sum(1 for term in terms if term in (name + " " + body).lower())
            if score > best_score:
                best_name, best_score = name, score
        if not best_name:
            best_name = next(iter(self.policy_sections), "intro")
        return ToolResult(ok=True, data={"section": best_name, "text": self.policy_sections[best_name]})

    def evaluate_refund(self, order: dict[str, Any], requested_amount: float | None = None) -> RefundDecision:
        total = float(order["total_usd"])
        items = str(order.get("items", "")).lower()
        if any(word in items for word in ("gift card", "digital", "custom")):
            return RefundDecision(
                "not_eligible", 0.0, "gift cards, digital downloads and custom items are not refundable"
            )
        if order["status"] == "in_transit":
            return RefundDecision("not_eligible", 0.0, "the order has not been delivered, it can only be cancelled")
        days = order.get("days_since_delivery")
        damaged = bool(order.get("damaged"))
        if damaged and days is not None and days <= 14:
            amount = min(requested_amount or total / 2, total / 2)
            if amount > APPROVAL_THRESHOLD_USD:
                return RefundDecision("needs_approval", amount, "partial refund above the 200 USD approval threshold")
            return RefundDecision("partial", amount, "damaged within 14 days: up to 50% refund")
        if days is not None and days <= 30 and not damaged:
            if total > APPROVAL_THRESHOLD_USD:
                return RefundDecision("needs_approval", total, "full refund above the 200 USD approval threshold")
            return RefundDecision("full", total, "unused and delivered within 30 days")
        if days is not None and days > 30:
            return RefundDecision("not_eligible", 0.0, "the 30 day refund window has passed")
        return RefundDecision("needs_approval", total, "no policy path matched; a human must decide")

    def issue_refund(
        self, order_id: str, amount_usd: float, reason: str = "", approved_by_human: bool = False
    ) -> ToolResult:
        order = self.orders.get(order_id.strip().upper())
        if not order:
            return ToolResult(ok=False, error=f"order {order_id} not found")
        if amount_usd <= 0:
            return ToolResult(ok=False, error="amount must be positive")
        if amount_usd > APPROVAL_THRESHOLD_USD and not approved_by_human:
            return ToolResult(ok=False, error="refund above 200 USD requires human approval")
        entry = {"order_id": order["order_id"], "amount_usd": round(amount_usd, 2), "reason": reason}
        self.refund_ledger.append(entry)
        return ToolResult(ok=True, data=entry)

    def escalate(self, reason: str, priority: str = "normal") -> ToolResult:
        entry = {"reason": reason[:300], "priority": priority}
        self.escalations.append(entry)
        return ToolResult(ok=True, data=entry)

    # --- schema exposed to a model ---------------------------------------
    def specs(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "lookup_order",
                "description": "Look up an order by id and return its status, total, items and delivery age.",
                "parameters": {"order_id": "string"},
            },
            {
                "name": "check_refund_policy",
                "description": "Return the refund policy section that best matches a question.",
                "parameters": {"query": "string"},
            },
            {
                "name": "issue_refund",
                "description": "Issue a refund up to 200 USD. Refunds above 200 USD need human approval.",
                "parameters": {"order_id": "string", "amount_usd": "number", "reason": "string"},
            },
            {
                "name": "escalate",
                "description": "Hand the ticket to a human with a reason and a priority.",
                "parameters": {"reason": "string", "priority": "string"},
            },
        ]

    def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        if name == "lookup_order":
            return self.lookup_order(str(arguments.get("order_id", "")))
        if name == "check_refund_policy":
            return self.check_refund_policy(str(arguments.get("query", "")))
        if name == "issue_refund":
            return self.issue_refund(
                str(arguments.get("order_id", "")),
                float(arguments.get("amount_usd", 0) or 0),
                str(arguments.get("reason", "")),
                bool(arguments.get("approved_by_human", False)),
            )
        if name == "escalate":
            return self.escalate(str(arguments.get("reason", "")), str(arguments.get("priority", "normal")))
        return ToolResult(ok=False, error=f"unknown tool {name}")
