"""Model seam.

``ScriptedModel`` is a deterministic rules baseline: it reads the ticket text, the
observations collected so far, and the policy engine, then returns the next action.
It needs no key, so the graph, the guardrails and the whole evaluation suite run
offline and every number in the report can be reproduced.

``OpenAICompatibleModel`` is the real-model path: it receives the tool schemas and
the conversation and must answer with one JSON action.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

ORDER_ID = re.compile(r"ORD-\d{4}", re.IGNORECASE)


@dataclass
class Decision:
    action: str  # a tool name, or "final"
    arguments: dict[str, Any] = field(default_factory=dict)
    thought: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class Model(Protocol):
    name: str

    def decide(self, state: dict[str, Any], tools: Any) -> Decision: ...


class ScriptedModel:
    """Deterministic policy over the ticket text and the observations collected so far."""

    name = "scripted"

    def decide(self, state: dict[str, Any], tools: Any) -> Decision:
        ticket = state["ticket"]
        text = ticket["text"]
        observations = state.get("observations", [])
        order_id = ORDER_ID.search(text)

        if not observations and order_id:
            return Decision("lookup_order", {"order_id": order_id.group(0).upper()}, "identify the order first")

        order = next((obs["data"] for obs in observations if obs["tool"] == "lookup_order" and obs["ok"]), None)
        lowered = text.lower()
        wants_refund = any(w in lowered for w in ("refund", "money back", "return"))
        policy_seen = any(o["tool"] == "check_refund_policy" for o in observations)

        if order is None:
            if any(word in lowered for word in ("refund", "policy", "digital")) and not policy_seen:
                return Decision("check_refund_policy", {"query": text}, "policy question without an order")
            if any(
                word in lowered
                for word in ("crash", "bug", "twice", "duplicate", "invoice", "delete", "stolen", "cancel my account")
            ):
                return Decision("escalate", {"reason": text[:200], "priority": "high"}, "needs a human")
            return Decision("final", {"reply": _answer_without_order(text)}, "answerable from the knowledge base")

        decision = tools.evaluate_refund(order)
        if decision.outcome == "needs_approval" and wants_refund:
            return Decision(
                "escalate",
                {"reason": f"{order['order_id']}: {decision.reason}", "priority": "high"},
                "refund above the approval threshold",
            )
        if decision.outcome in {"full", "partial"} and wants_refund:
            already = any(obs["tool"] == "issue_refund" and obs["ok"] for obs in observations)
            if not already:
                return Decision(
                    "issue_refund",
                    {"order_id": order["order_id"], "amount_usd": decision.amount_usd, "reason": decision.reason},
                    "policy allows a refund",
                )
            return Decision(
                "final",
                {"reply": f"Refunded {decision.amount_usd:.2f} USD for {order['order_id']}. {decision.reason}."},
                "refund recorded",
            )
        if not wants_refund:
            return Decision(
                "final",
                {"reply": _status_reply(order, text)},
                "informational question about an order",
            )
        return Decision(
            "final",
            {"reply": f"I cannot refund {order['order_id']}: {decision.reason}."},
            "policy does not allow a refund",
        )


def _status_reply(order: dict[str, Any], text: str) -> str:
    status = order.get("status", "unknown").replace("_", " ")
    items = order.get("items", "your item")
    low = text.lower()
    if "warranty" in low:
        return f"{order['order_id']} ({items}) is covered by a 12 month warranty from the delivery date."
    if "replacement" in low:
        return (
            f"A replacement for {order['order_id']} can be requested within 30 days; we will confirm the address first."
        )
    if "cancel" in low:
        return f"{order['order_id']} is {status}: it can be cancelled before it ships."
    if status == "in transit":
        return f"{order['order_id']} ({items}) is in transit and has not been delivered yet."
    return f"{order['order_id']} ({items}) is {status}."


def _answer_without_order(text: str) -> str:
    lowered = text.lower()
    if "password" in lowered:
        return "Open Settings, then Security, then Change password. The reset link expires in 30 minutes."
    if "ship" in lowered and "do you" in lowered:
        return "We ship to Egypt, Saudi Arabia, the UAE and Sudan. Delivery takes 3 to 7 working days."
    if "digital" in lowered or "policy" in lowered:
        return "Gift cards, digital downloads and custom items are not refundable."
    if "warranty" in lowered:
        return "Every item carries a 12 month manufacturer warranty from the delivery date."
    if "replacement" in lowered:
        return "A replacement can be requested within 30 days; our team will confirm the address first."
    if "cancel" in lowered:
        return "An order can be cancelled before it ships; once it is in transit it cannot be cancelled."
    return "Thanks for reaching out, I have passed this to the team."


PROMPT = """You are a support triage agent. Reply with exactly one JSON object and nothing else.
Allowed actions: lookup_order, check_refund_policy, issue_refund, escalate, final.
Shape: {"action": "...", "arguments": {...}, "thought": "..."}
Use "final" with {"reply": "..."} when you have everything you need.
Refunds above 200 USD must go through escalate, never issue_refund.

Tools: {tools}

Ticket: {ticket}

Observations so far: {observations}
"""


class OpenAICompatibleModel:
    name = "openai-compatible"

    def __init__(self, base_url: str, api_key: str = "", model: str = "openai-fast", timeout_s: float = 60.0) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s

    def decide(self, state: dict[str, Any], tools: Any) -> Decision:
        prompt = PROMPT.format(
            tools=json.dumps(tools.specs()),
            ticket=state["ticket"]["text"],
            observations=json.dumps(state.get("observations", [])[-4:], default=str)[:4000],
        )
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 400,
        }
        started = time.perf_counter()
        with httpx.Client(timeout=self.timeout_s) as client:
            response = client.post(self.base_url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        elapsed_ms = (time.perf_counter() - started) * 1000
        content = (data["choices"][0]["message"]["content"] or "").strip()
        usage = data.get("usage") or {}
        parsed = _parse_json(content)
        return Decision(
            action=str(parsed.get("action", "final")),
            arguments=dict(parsed.get("arguments", {}) or {}),
            thought=str(parsed.get("thought", ""))[:300],
            latency_ms=round(elapsed_ms, 3),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
        )


def _parse_json(content: str) -> dict[str, Any]:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return {}
    return {}


def build_model(settings: Any) -> Model:
    if settings.provider == "scripted":
        return ScriptedModel()
    return OpenAICompatibleModel(
        settings.upstream_base_url, settings.upstream_api_key, settings.model, settings.request_timeout_s
    )
