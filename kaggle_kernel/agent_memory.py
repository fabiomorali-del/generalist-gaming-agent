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
            h = _fh(obs.image)
        except Exception:
            h = None
        if h is not None and h in self._cache:
            return self._cache[h]
        action = super().step(obs, tools)
        # Aiming: if click/move/aim and salient-near exists, override coordinates
        try:
            if action.tool in ("click", "move", "aim", "fire") and "x" in action.params:
                if not hasattr(self, "_sal_cache"):
                    self._sal_cache = {}
                if h not in self._sal_cache:
                    from o1_perception import Scene
                    scene = Scene(obs.image)
                    self._sal_cache[h] = scene.salient().get("salient-near")
                    if len(self._sal_cache) > 256:
                        self._sal_cache.pop(next(iter(self._sal_cache)))
                sn = self._sal_cache.get(h)
                if sn is not None:
                    x_frac, y_frac = sn
                    action.params["x"] = int(x_frac * (obs.info["width"] - 1))
                    action.params["y"] = int(y_frac * (obs.info["height"] - 1))
        except Exception:
            pass
        if h is not None:
            self._cache[h] = action
            if len(self._cache) > 256:
                self._cache.pop(next(iter(self._cache)))
        return action