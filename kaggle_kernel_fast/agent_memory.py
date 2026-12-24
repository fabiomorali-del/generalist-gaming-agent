"""Memory-enhanced agent: caches the last action per frame_hash to avoid redundant model calls."""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "kaggle_data"), os.path.join(HERE, "public_modules"), os.path.join(HERE, "public_modules", "o1"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from perception_fast import frame_hash as _fh
from agent_base import Agent as _Base

class Agent(_Base):
    def __init__(self):
        super().__init__()
        self._cache = {}   # frame_hash -> action
        self._last_elapsed = float("inf")

    def step(self, obs, tools):
        if obs.elapsed_s < self._last_elapsed:
            self._cache.clear()
        self._last_elapsed = obs.elapsed_s
        try:
            h = hash(obs.image)
        except Exception:
            h = None
        if h is not None and h in self._cache:
            return self._cache[h]
        action = super().step(obs, tools)
        # Sequences: convert single move/hold into a 5-step sequence for continuous movement
        try:
            controls = obs.info.get("controls", "").lower()
            if action.tool in ("move", "hold_keys") and ("arrow" in controls or "wasd" in controls):
                keys = action.params.get("keys", [])
                if not keys and "key" in action.params:
                    keys = [action.params["key"]]
                if keys:
                    from gga.protocol import Action
                    action = Action("sequence", {"steps": [{"keys": keys, "duration_ms": 0} for _ in range(20)]})
        except Exception:
            pass
        # Aiming disabled for performance (Scene computation too slow)
        pass
        if h is not None:
            self._cache[h] = action
            if len(self._cache) > 256:
                self._cache.pop(next(iter(self._cache)))
        return action