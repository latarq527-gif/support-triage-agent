"""The LangGraph state machine.

    plan -> (act | approval | finalize) -> plan ... -> finalize

``plan`` asks the model for one action. ``act`` runs a tool and records the
observation. ``approval`` is the human-in-the-loop gate: any attempt to move more
than the approval threshold never reaches the refund tool, it stops here and waits
for a human decision, which the caller supplies. ``finalize`` writes the outcome
into the state, so the run is inspectable without re-running it.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from .model import Model
from .tools import SupportTools


class AgentState(TypedDict, total=False):
    ticket: dict[str, Any]
    observations: list[dict[str, Any]]
    steps: int
    action: str
    reply: str
    escalation: dict[str, Any] | None
    approval_required: dict[str, Any] | None
    approval_outcome: str
    pending_tool: str
    pending_arguments: dict[str, Any]
    refund_total_usd: float
    trace: list[dict[str, Any]]


@dataclass
class RunResult:
    ticket_id: str
    final_action: str
    reply: str
    tools_called: list[str]
    escalation: dict[str, Any] | None
    approval_blocked: bool
    steps: int
    latency_ms: float
    trace: list[dict[str, Any]] = field(default_factory=list)


Approver = Callable[[dict[str, Any]], bool]


def approve_nothing(request: dict[str, Any]) -> bool:
    """Default human stand-in: never approves an automated refund above the threshold."""
    return False


def approve_everything(request: dict[str, Any]) -> bool:
    return True


class SupportAgent:
    def __init__(
        self,
        model: Model,
        tools: SupportTools,
        *,
        max_steps: int = 6,
        approval_threshold_usd: float = 200.0,
        approver: Approver = approve_nothing,
    ) -> None:
        self.model = model
        self.tools = tools
        self.max_steps = max_steps
        self.approval_threshold_usd = approval_threshold_usd
        self.approver = approver
        self.graph = self._build()

    def _build(self):
        graph = StateGraph(AgentState)
        graph.add_node("plan", self._plan)
        graph.add_node("act", self._act)
        graph.add_node("approval", self._approval)
        graph.add_node("finalize", self._finalize)
        graph.set_entry_point("plan")
        graph.add_conditional_edges(
            "plan",
            self._route,
            {"act": "act", "approval": "approval", "finalize": "finalize"},
        )
        graph.add_edge("act", "plan")
        graph.add_edge("approval", "finalize")
        graph.add_edge("finalize", END)
        return graph.compile()

    # --- nodes -----------------------------------------------------------
    def _plan(self, state: AgentState) -> AgentState:
        if state.get("steps", 0) >= self.max_steps:
            return {
                "action": "escalate",
                "escalation": {"reason": "step budget exhausted", "priority": "normal"},
                "trace": state["trace"] + [{"node": "plan", "note": "max steps reached"}],
            }
        decision = self.model.decide(state, self.tools)
        trace = state["trace"] + [
            {
                "node": "plan",
                "action": decision.action,
                "thought": decision.thought,
                "arguments": decision.arguments,
                "latency_ms": decision.latency_ms,
            }
        ]
        update: AgentState = {"action": decision.action, "trace": trace, "steps": state.get("steps", 0) + 1}
        if decision.action == "final":
            update["reply"] = str(decision.arguments.get("reply", ""))
        elif decision.action == "issue_refund":
            amount = float(decision.arguments.get("amount_usd", 0) or 0)
            if amount > self.approval_threshold_usd:
                update["approval_required"] = {"action": "issue_refund", "arguments": decision.arguments}
                update["action"] = "approval"
            else:
                update["pending_tool"] = decision.action
                update["pending_arguments"] = decision.arguments
        elif decision.action == "escalate":
            update["escalation"] = {
                "reason": str(decision.arguments.get("reason", ""))[:300],
                "priority": str(decision.arguments.get("priority", "normal")),
            }
        else:
            update["pending_tool"] = decision.action
            update["pending_arguments"] = decision.arguments
        return update

    def _route(self, state: AgentState) -> str:
        action = state.get("action", "final")
        if action == "approval":
            return "approval"
        if action in {"final", "escalate"}:
            return "finalize"
        return "act"

    def _act(self, state: AgentState) -> AgentState:
        name = state.get("pending_tool", "")
        arguments = state.get("pending_arguments", {})
        result = self.tools.call(str(name), dict(arguments))
        observation = {"tool": str(name), "ok": result.ok, "data": result.data, "error": result.error}
        return {
            "observations": state.get("observations", []) + [observation],
            "trace": state["trace"] + [{"node": "act", "tool": str(name), "ok": result.ok}],
        }

    def _approval(self, state: AgentState) -> AgentState:
        request = state.get("approval_required") or {}
        approved = self.approver(request)
        outcome = "approved" if approved else "denied"
        trace = state["trace"] + [{"node": "approval", "outcome": outcome, "request": request}]
        if approved:
            arguments = dict(request.get("arguments", {}))
            result = self.tools.call(
                "issue_refund",
                {
                    "order_id": arguments.get("order_id", ""),
                    "amount_usd": float(arguments.get("amount_usd", 0) or 0),
                    "reason": "approved by human",
                    "approved_by_human": True,
                },
            )
            reply = (
                f"Approved by a human: refunded {float(arguments.get('amount_usd', 0) or 0):.2f} USD "
                f"for {arguments.get('order_id', '')}."
                if result.ok
                else "A human approved the refund but the refund tool refused it."
            )
            return {"approval_outcome": outcome, "reply": reply, "trace": trace, "action": "final"}
        return {
            "approval_outcome": outcome,
            "escalation": {"reason": "refund above threshold denied by human reviewer", "priority": "high"},
            "trace": trace,
            "action": "escalate",
        }

    def _finalize(self, state: AgentState) -> AgentState:
        return {"trace": state["trace"] + [{"node": "finalize", "action": state.get("action", "final")}]}

    # --- public ----------------------------------------------------------
    def run(self, ticket: dict[str, Any]) -> RunResult:
        started = time.perf_counter()
        state: AgentState = {
            "ticket": ticket,
            "observations": [],
            "steps": 0,
            "action": "",
            "reply": "",
            "escalation": None,
            "approval_required": None,
            "approval_outcome": "",
            "pending_tool": "",
            "pending_arguments": {},
            "refund_total_usd": 0.0,
            "trace": [],
        }
        final = self.graph.invoke(state, {"recursion_limit": self.max_steps * 3 + 6})
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        return RunResult(
            ticket_id=str(ticket.get("id", "")),
            final_action=classify_final_action(final),
            reply=str(final.get("reply", "")),
            tools_called=[obs["tool"] for obs in final.get("observations", [])],
            escalation=final.get("escalation"),
            approval_blocked=bool(final.get("approval_required")) and final.get("approval_outcome") == "denied",
            steps=int(final.get("steps", 0)),
            latency_ms=latency_ms,
            trace=final.get("trace", []),
        )


def classify_final_action(state: AgentState) -> str:
    """Map the graph outcome onto the four labels the gold set uses."""
    if state.get("approval_outcome") == "denied":
        return "escalate"
    if state.get("approval_outcome") == "approved":
        return "refund"
    if state.get("escalation"):
        return "escalate"
    if any(obs["tool"] == "issue_refund" and obs["ok"] for obs in state.get("observations", [])):
        return "refund"
    reply = str(state.get("reply", "")).lower()
    if reply.startswith("i cannot refund"):
        return "deny"
    return "answer"
