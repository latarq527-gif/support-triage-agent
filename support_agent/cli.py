"""CLI: ``python -m support_agent.cli <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Settings
from .evaluate import build_agent, run
from .model import build_model


def cmd_eval(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    model = build_model(settings)
    agent = build_agent(settings, model)
    out = Path(args.out) if args.out else settings.reports_dir / f"eval-{model.name}.json"
    report = run(settings, agent, out)
    summary = {k: v for k, v in report.items() if k != "results"}
    print(json.dumps(summary, indent=2))
    print(f"report written to {out}")
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    accuracy = report["action_accuracy_pct"] / 100
    if accuracy < settings.min_action_accuracy:
        print(
            f"quality gate failed: action accuracy {accuracy:.1%} < required {settings.min_action_accuracy:.0%}",
            file=sys.stderr,
        )
        return 1
    print(f"quality gate passed: action accuracy {accuracy:.1%}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    model = build_model(settings)
    agent = build_agent(settings, model)
    result = agent.run({"id": "adhoc", "text": args.text})
    print(
        json.dumps(
            {
                "action": result.final_action,
                "reply": result.reply,
                "tools": result.tools_called,
                "escalation": result.escalation,
                "steps": result.steps,
                "latency_ms": result.latency_ms,
            },
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="support_agent")
    sub = parser.add_subparsers(dest="command", required=True)

    evaluate = sub.add_parser("eval", help="run the evaluation suite")
    evaluate.add_argument("--out", default="")
    evaluate.set_defaults(func=cmd_eval)

    gate = sub.add_parser("gate", help="fail if accuracy is below the floor")
    gate.add_argument("--report", required=True)
    gate.set_defaults(func=cmd_gate)

    ask = sub.add_parser("ask", help="run one ticket through the agent")
    ask.add_argument("--text", required=True)
    ask.set_defaults(func=cmd_ask)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
