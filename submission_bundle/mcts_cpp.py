"""C++ MCTS via ctypes (compiled shared library). Falls back to Python if unavailable."""
import os, ctypes, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SO_PATHS = [
    os.path.join(HERE, "libmcts.so"),
    os.path.join(ROOT, "cpp", "libmcts.so"),
    "/kaggle/working/libmcts.so",
]

_lib = None
for p in SO_PATHS:
    if os.path.isfile(p):
        try:
            _lib = ctypes.CDLL(p)
            _lib.mcts_select.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double]
            _lib.mcts_select.restype = ctypes.c_int
            break
        except Exception:
            _lib = None

def available() -> bool:
    return _lib is not None

def mcts_select(n_options: int, iterations: int = 1000, exploration: float = 1.4) -> int:
    if _lib is not None:
        return int(_lib.mcts_select(n_options, iterations, exploration))
    # pure Python fallback
    import random, math
    visits = [0]*n_options
    rewards = [0.0]*n_options
    rng = random.Random(42)
    total = 0
    for _ in range(iterations):
        best = 0; best_val = -1e18
        for i in range(n_options):
            if visits[i] == 0:
                best = i; best_val = 1e18; break
            ucb = rewards[i]/visits[i] + exploration*math.sqrt(math.log(total+1)/visits[i])
            if ucb > best_val:
                best_val = ucb; best = i
        r = rng.random()
        visits[best] += 1
        rewards[best] += r
        total += 1
    return max(range(n_options), key=lambda i: visits[i])