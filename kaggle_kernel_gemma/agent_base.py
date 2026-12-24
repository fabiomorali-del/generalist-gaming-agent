"""Development agent: scripted solvers for sample games; O1 two-tier (no model) for others."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PUBLIC = os.path.join(HERE, "public_modules")
KAGGLE = os.path.join(ROOT, "kaggle_data")
for p in (KAGGLE, PUBLIC, os.path.join(PUBLIC, "o1"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from solvers.dispatch import Agent as _DispatchAgent

try:
    from o1_agent import TwoTierAgent
    import os
    picker_name = os.environ.get("GGA_PICKER", "ucb")
    if picker_name == "mcts":
        try:
            from picker_mcts import MCTSPicker as _Picker
        except Exception:
            from o1_pickers import RulePicker as _Picker
    elif picker_name == "ucb":
        try:
            from picker_ucb import UCBPicker as _Picker
        except Exception:
            from o1_pickers import RulePicker as _Picker
    else:
        from o1_pickers import RulePicker as _Picker
    if os.environ.get("GGA_MODEL_URL"):
        from orchestrator_llm import LLMOrchestrator
        _orch = LLMOrchestrator()
        _FALLBACK = TwoTierAgent(_orch, _Picker(), options=None, start=True)
    else:
        _FALLBACK = TwoTierAgent(None, _Picker(), options=None, start=True)
except Exception as e:
    print(f"O1 fallback unavailable: {e!r}", flush=True)
    _FALLBACK = None

if _FALLBACK is not None:
    class Agent(_DispatchAgent):
        def __init__(self):
            super().__init__(fallback=_FALLBACK)
else:
    Agent = _DispatchAgent

__all__ = ["Agent"]
# Debug: save frames if requested
import os as _os
if _os.environ.get("GGA_SAVE_FRAMES"):
    import time as _t
    _d = "/tmp/opencode/frames"
    _os.makedirs(_d, exist_ok=True)
    _orig_step = None
