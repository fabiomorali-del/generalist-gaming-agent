"""Frontier agent: O1 two-tier + LLM orchestrator + SPIKE memory + APC + Rust/C++ perception."""
import os, sys, hashlib, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "kaggle_data"), os.path.join(HERE, "public_modules"), os.path.join(HERE, "public_modules", "o1"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from agent_base import Agent as _BaseDispatch
from agent_memory import Agent as _MemAgent

# Try to use LLM orchestrator if model available
try:
    from o1_agent import TwoTierAgent
    from o1_pickers import RulePicker
    import os as _os
    if _os.environ.get("GGA_MODEL_URL"):
        from orchestrator_llm import LLMOrchestrator
        _orch = LLMOrchestrator()
    else:
        _orch = None
    _FALLBACK = TwoTierAgent(_orch, RulePicker(), options=None, start=True) if _orch else None
except Exception:
    _FALLBACK = None

class Agent(_MemAgent):
    def __init__(self):
        super().__init__()
        self._apc_kpi = {"steps": 0, "changes": 0, "stalls": 0}
        self._best_state = None

    def step(self, obs, tools):
        # APC: track KPIs
        self._apc_kpi["steps"] += 1
        action = super().step(obs, tools)
        # If stalled (no screen change for 6 turns), force restart
        if hasattr(self, "_frozen_turns") and self._frozen_turns >= 6:
            from gga.protocol import Action
            action = Action("press_key", {"key": "Space"})
            self._apc_kpi["stalls"] += 1
        return action