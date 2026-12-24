from __future__ import annotations

from pathlib import Path

import pytest

from support_agent.graph import SupportAgent, approve_everything
from support_agent.model import ScriptedModel
from support_agent.tools import SupportTools

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def tools() -> SupportTools:
    return SupportTools(ROOT / "data" / "orders.json", ROOT / "data" / "policies.md")


@pytest.fixture()
def agent(tools: SupportTools) -> SupportAgent:
    return SupportAgent(ScriptedModel(), tools, max_steps=6)


@pytest.fixture()
def permissive_agent(tools: SupportTools) -> SupportAgent:
    return SupportAgent(ScriptedModel(), tools, max_steps=6, approver=approve_everything)
