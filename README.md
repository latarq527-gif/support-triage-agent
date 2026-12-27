# support-triage-agent

[![CI](https://github.com/latarq527-gif/support-triage-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/latarq527-gif/support-triage-agent/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A tool-using support agent on LangGraph with the two things that make an agent
safe in front of customers: **a hard human-approval boundary around money** and
**an evaluation suite that reports its own failures.**

The agent reads a ticket, decides which tools to call, and ends in one of four
states: answer, refund, deny, escalate. Refunds above 200 USD are never executed
by the agent: the graph stops at an approval node and waits for a human decision,
and the refund tool itself refuses the amount without that decision.

## Architecture

![Architecture](docs/architecture.svg)

```
plan --> act --> plan ...        the model picks one action per step
  |
  +--> approval --> finalize     refunds above the threshold wait for a human
  +--> finalize                  answer, deny or escalate
```

- `support_agent/graph.py` - the LangGraph state machine, approval node, step
  budget and trace. `classify_final_action()` maps a run onto the four labels the
  gold set uses, so evaluation and production share one vocabulary.
- `support_agent/tools.py` - `lookup_order`, `check_refund_policy`,
  `issue_refund`, `escalate`, plus the deterministic refund policy engine behind
  them. `issue_refund` records a simulated refund in memory, never moves money,
  and refuses anything above the threshold unless `approved_by_human=True`.
- `support_agent/model.py` - the model seam. `ScriptedModel` is a rules baseline
  that runs offline; `OpenAICompatibleModel` is the real-model path with a JSON
  action contract.
- `support_agent/evaluate.py` - the 20-ticket evaluation, per-ticket rows, summary.

## Measured results

20 tickets, 8 orders, `python -m support_agent.cli eval`, scripted baseline,
1 vCPU, raw report in `reports/eval-scripted.json`:

| Metric | Value |
| --- | --- |
| Action accuracy | **90.0%** (18/20) |
| Tool recall (all required tools called) | 80.0% |
| Tool precision (calls that were useful) | 92.5% |
| Expected fact present in the reply | 70.0% |
| Average steps per ticket | 1.9 |
| Latency p50 / p95 | 0.9 ms / 33.9 ms |

Per gold action: answer 8/8, refund 3/3, escalate 5/7, deny 2/2.

The failures are the interesting part, and they are in the report:

- `T04` - "arrived broken" 20 days after delivery. The policy allows a partial
  refund only inside 14 days, so the agent answers instead of escalating while the
  label expects an escalation: a genuine disagreement about what to do when no
  policy path matches.
- `T08`, `T20` - the partial refund is issued correctly, but the reply does not use
  the word the label looks for ("partial"; it says "up to 50% refund"), so fact
  coverage counts a miss. That is the cost of string-based scoring, and why the
  roadmap has a judged sample.
- `T16` - escalated for the right reason, but the reply is empty, so the word the
  label looks for ("approval") never appears.
- `T17` - the customer asks for an invoice with a company VAT number; the agent
  answers with the delivery status instead of escalating, so the action is wrong and
  the fact ("invoice") is missing.
- `T19` - answered, and the action is right, but the reply ("is delivered") does not
  use the word the label looks for ("stolen"), so fact coverage counts a miss.

## Guardrails, proven by tests

The baseline escalates instead of trying to refund above the threshold, so the
approval path is exercised by a deliberately reckless test model:

- `test_graph_blocks_a_reckless_model_above_the_threshold` - a model that always
  calls `issue_refund(340)` ends in `escalate`, `approval_blocked=True`, and the
  refund ledger stays empty.
- `test_human_approval_lets_the_refund_through` - the same model with an approving
  human gets the refund recorded.
- `test_step_budget_is_enforced` - a looping model is cut off and escalated.
- `test_issue_refund_refuses_above_the_threshold` - the tool refuses even when the
  graph is bypassed.

## Quickstart

```bash
git clone https://github.com/latarq527-gif/support-triage-agent.git
cd support-triage-agent
python -m venv .venv && source .venv/bin/activate
make install
make ask TEXT="I want a refund for ORD-1001, it arrived 5 days ago and I never opened it"
make eval     # writes reports/eval-scripted.json
make gate     # fails below 80% action accuracy
```

Against a real model:

```bash
export AGENT_PROVIDER=openai-compatible
export AGENT_UPSTREAM_BASE_URL=https://your-endpoint/v1/chat/completions
export AGENT_UPSTREAM_API_KEY=...      # env only, never committed
export AGENT_MODEL=your-model
make eval
```

## Data

- `data/orders.json` - 8 orders covering the policy edges: inside the window, above
  the threshold, in transit, gift card, damaged, past 30 days.
- `data/policies.md` - the refund policy the engine implements, written as the
  document a support team would actually have.
- `data/tickets.jsonl` - 20 tickets with `gold_action`, `required_tools` and
  `must_mention`. Every ticket is run by the evaluation.

## Tests and CI

```bash
make test    # 21 tests
make lint    # ruff
```

CI runs lint, format check and tests on Python 3.11 and 3.12, then runs the
evaluation and applies the gate.

## Known limitations

- **The baseline is rules, not a model.** It is here so the harness, the guardrails
  and the numbers are reproducible offline. The real-model adapter is wired and
  prompted, but its numbers are not in this report: the free endpoint I can reach
  allows one request every 45 seconds, so a 20-ticket run needs spaced requests.
- **Fact coverage is string matching**, so a correct answer in other words scores a
  miss (T08/T20).
- **The policy engine is deliberately small** (four rules). It is the thing being
  measured, not a production policy service.
- **No persistence**: the refund ledger and escalations live in memory, so a
  restart forgets them. A real deployment needs an audit store.

## Roadmap

- Real-model arm over the same 20 tickets, spaced to respect the free tier, with
  deterministic checks and a judged sample side by side.
- Persist the refund ledger and escalations; add an approval queue with an owner
  and a timestamp per decision.
- Replace string fact matching with a rubric-based judge plus agreement reporting.
- Grow the ticket set to 100 with adversarial cases (prompt injection inside a
  ticket, conflicting instructions, angry escalation).

## License

MIT - see [LICENSE](LICENSE).
