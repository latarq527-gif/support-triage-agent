"""Configuration from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    orders_path: Path = Path("data/orders.json")
    policies_path: Path = Path("data/policies.md")
    tickets_path: Path = Path("data/tickets.jsonl")
    reports_dir: Path = Path("reports")
    provider: str = "scripted"
    upstream_base_url: str = "https://text.pollinations.ai/openai"
    upstream_api_key: str = ""
    model: str = "openai-fast"
    request_timeout_s: float = 60.0
    max_steps: int = 6
    approval_threshold_usd: float = 200.0
    min_action_accuracy: float = 0.80

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Settings:
        e = os.environ if env is None else env
        return cls(
            orders_path=Path(e.get("AGENT_ORDERS", "data/orders.json")),
            policies_path=Path(e.get("AGENT_POLICIES", "data/policies.md")),
            tickets_path=Path(e.get("AGENT_TICKETS", "data/tickets.jsonl")),
            reports_dir=Path(e.get("AGENT_REPORTS", "reports")),
            provider=e.get("AGENT_PROVIDER", "scripted"),
            upstream_base_url=e.get("AGENT_UPSTREAM_BASE_URL", "https://text.pollinations.ai/openai"),
            upstream_api_key=e.get("AGENT_UPSTREAM_API_KEY", ""),
            model=e.get("AGENT_MODEL", "openai-fast"),
            request_timeout_s=float(e.get("AGENT_REQUEST_TIMEOUT_S", 60)),
            max_steps=int(e.get("AGENT_MAX_STEPS", 6)),
            approval_threshold_usd=float(e.get("AGENT_APPROVAL_THRESHOLD_USD", 200)),
            min_action_accuracy=float(e.get("AGENT_MIN_ACTION_ACCURACY", 0.80)),
        )
