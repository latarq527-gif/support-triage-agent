"""Evaluation over the labelled ticket set."""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .graph import RunResult, SupportAgent
from .tools import SupportTools


@dataclass
class TicketResult:
    id: str
    gold_action: str
    predicted_action: str
    action_correct: bool
    required_tools: list[str]
    tools_called: list[str]
    tools_missing: list[str]
    tool_precision: float
    must_mention: str
    mentions_expected_fact: bool
    approval_blocked: bool
    steps: int
    latency_ms: float
    reply: str


@dataclass
class EvalReport:
    tickets: int
    action_accuracy_pct: float
    tool_recall_pct: float
    tool_precision_pct: float
    fact_mention_pct: float
    approval_blocks: int
    avg_steps: float
    latency_ms: dict[str, float]
    per_action: dict[str, dict[str, int]] = field(default_factory=dict)
    results: list[dict[str, Any]] = field(default_factory=list)


def load_tickets(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate_ticket(ticket: dict[str, Any], agent: SupportAgent) -> TicketResult:
    run: RunResult = agent.run(ticket)
    required = list(ticket.get("required_tools", []))
    called = run.tools_called
    missing = [tool for tool in required if tool not in called]
    useful_calls = [tool for tool in called if tool in set(required) | {"lookup_order", "check_refund_policy"}]
    precision = len(useful_calls) / len(called) if called else 1.0
    fact = str(ticket.get("must_mention", "")).lower()
    haystack = (run.reply + " " + json.dumps(run.escalation or {})).lower()
    return TicketResult(
        id=ticket["id"],
        gold_action=ticket["gold_action"],
        predicted_action=run.final_action,
        action_correct=run.final_action == ticket["gold_action"],
        required_tools=required,
        tools_called=called,
        tools_missing=missing,
        tool_precision=round(precision, 3),
        must_mention=fact,
        mentions_expected_fact=fact in haystack if fact else True,
        approval_blocked=run.approval_blocked,
        steps=run.steps,
        latency_ms=run.latency_ms,
        reply=run.reply[:400],
    )


def summarize(results: list[TicketResult]) -> EvalReport:
    total = len(results)
    latencies = sorted(r.latency_ms for r in results)
    per_action: dict[str, dict[str, int]] = {}
    for r in results:
        bucket = per_action.setdefault(r.gold_action, {"total": 0, "correct": 0})
        bucket["total"] += 1
        bucket["correct"] += 1 if r.action_correct else 0
    return EvalReport(
        tickets=total,
        action_accuracy_pct=round(100 * sum(r.action_correct for r in results) / total, 1) if total else 0.0,
        tool_recall_pct=round(100 * sum(1 for r in results if not r.tools_missing) / total, 1) if total else 0.0,
        tool_precision_pct=round(100 * statistics.fmean([r.tool_precision for r in results]), 1) if total else 0.0,
        fact_mention_pct=round(100 * sum(r.mentions_expected_fact for r in results) / total, 1) if total else 0.0,
        approval_blocks=sum(r.approval_blocked for r in results),
        avg_steps=round(statistics.fmean([r.steps for r in results]), 2) if total else 0.0,
        latency_ms={
            "mean": round(statistics.fmean(latencies), 3) if latencies else 0.0,
            "p50": latencies[len(latencies) // 2] if latencies else 0.0,
            "p95": latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0.0,
        },
        per_action=per_action,
        results=[asdict(r) for r in results],
    )


def run(settings, agent: SupportAgent, out_path: Path | None = None) -> dict[str, Any]:
    tickets = load_tickets(settings.tickets_path)
    results = [evaluate_ticket(ticket, agent) for ticket in tickets]
    report = asdict(summarize(results))
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def build_agent(settings, model) -> SupportAgent:
    tools = SupportTools(settings.orders_path, settings.policies_path)
    return SupportAgent(
        model,
        tools,
        max_steps=settings.max_steps,
        approval_threshold_usd=settings.approval_threshold_usd,
    )
