from __future__ import annotations

from pathlib import Path

from support_agent.config import Settings
from support_agent.evaluate import build_agent, evaluate_ticket, load_tickets, run, summarize
from support_agent.model import ScriptedModel

ROOT = Path(__file__).resolve().parents[1]


def _settings() -> Settings:
    return Settings(
        orders_path=ROOT / "data" / "orders.json",
        policies_path=ROOT / "data" / "policies.md",
        tickets_path=ROOT / "data" / "tickets.jsonl",
    )


def test_every_ticket_runs_and_is_scored():
    settings = _settings()
    report = run(settings, build_agent(settings, ScriptedModel()))
    assert report["tickets"] == len(load_tickets(settings.tickets_path))
    assert 0 <= report["action_accuracy_pct"] <= 100


def test_summary_counts_per_gold_action():
    settings = _settings()
    agent = build_agent(settings, ScriptedModel())
    results = [evaluate_ticket(ticket, agent) for ticket in load_tickets(settings.tickets_path)[:4]]
    assert sum(bucket["total"] for bucket in summarize(results).per_action.values()) == 4


def test_escalation_ticket_is_escalated():
    settings = _settings()
    agent = build_agent(settings, ScriptedModel())
    ticket = next(t for t in load_tickets(settings.tickets_path) if t["id"] == "T14")
    assert evaluate_ticket(ticket, agent).predicted_action == "escalate"
