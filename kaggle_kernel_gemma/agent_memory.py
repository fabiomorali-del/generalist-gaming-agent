"""Memory-enhanced agent: SPIKE-style case memory + simple cache."""
import os, sys, hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "kaggle_data"), os.path.join(HERE, "public_modules"), os.path.join(HERE, "public_modules", "o1"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from agent_base import Agent as _Base

class Agent(_Base):
    def __init__(self):
        super().__init__()
        self._cache = {}        # frame_hash -> action (last tried)
        self._good = {}         # frame_hash -> action (led to screen change)
        self._last_hash = None
        self._last_action = None
        self._last_image = None
        self._last_elapsed = float("inf")

    def step(self, obs, tools):
        if obs.elapsed_s < self._last_elapsed:
            self._cache.clear()
            self._good.clear()
        self._last_elapsed = obs.elapsed_s
        try:
            h = hashlib.md5(obs.image).hexdigest()
        except Exception:
            h = None

        # SPIKE memory: if this screen appeared before and a good action exists, reuse it
        if h is not None and h in self._good:
            self._last_hash = h
            self._last_action = self._good[h]
            self._last_image = obs.image
            return self._good[h]

        action = super().step(obs, tools)

        # Sequences: convert single move/hold into a 20-step sequence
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

        # update good memory: if previous action changed the screen, mark it good
        if self._last_hash is not None and self._last_image is not None and self._last_action is not None:
            try:
                prev_h = hashlib.md5(self._last_image).hexdigest()
                if prev_h != h:
                    self._good[prev_h] = self._last_action
            except Exception:
                pass

        if h is not None:
            self._cache[h] = action
            if len(self._cache) > 256:
                self._cache.pop(next(iter(self._cache)))
            if len(self._good) > 256:
                self._good.pop(next(iter(self._good)))
        self._last_hash = h
        self._last_action = action
        self._last_image = obs.image
        return action