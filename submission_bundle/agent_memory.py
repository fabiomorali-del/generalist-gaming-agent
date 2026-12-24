"""Memory-enhanced agent: simple cache by frame hash."""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "kaggle_data"), os.path.join(HERE, "public_modules"), os.path.join(HERE, "public_modules", "o1"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from agent_base import Agent as _Base

class Agent(_Base):
    def __init__(self):
        super().__init__()
        self._cache = {}
        self._last_elapsed = float("inf")

    def step(self, obs, tools):
        if obs.elapsed_s < self._last_elapsed:
            self._cache.clear()
        self._last_elapsed = obs.elapsed_s
        h = hash(obs.image)
        if h in self._cache:
            return self._cache[h]
        action = super().step(obs, tools)
        self._cache[h] = action
        if len(self._cache) > 256:
            self._cache.pop(next(iter(self._cache)))
        return action