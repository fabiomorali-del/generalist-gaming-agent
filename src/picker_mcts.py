"""Simple MCTS over the option list: UCB selection + random rollout, no world model."""
import random
try:
    import mcts_cpp
    _HAS_CPP = mcts_cpp.available()
except Exception:
    mcts_cpp = None
    _HAS_CPP = False

class MCTSPicker:
    def __init__(self, iterations=50, c=1.4):
        self.iterations = iterations
        self.c = c
        self.new_game()

    def new_game(self):
        self.labels = None

    def pick(self, options, context):
        labels = [o.label for o in options]
        if labels != self.labels:
            self.labels = labels
        if _HAS_CPP:
            return mcts_cpp.mcts_select(len(labels), self.iterations, self.c)
        # pure Python fallback
        import math
        visits = [0]*len(labels)
        rewards = [0.0]*len(labels)
        rng = random.Random(42)
        total = 0
        for _ in range(self.iterations):
            best = 0; best_val = -1e9
            for i in range(len(labels)):
                if visits[i] == 0:
                    best = i; best_val = 1e18; break
                ucb = rewards[i]/visits[i] + self.c*math.sqrt(math.log(total+1)/visits[i])
                if ucb > best_val:
                    best_val = ucb; best = i
            r = rng.random()
            visits[best] += 1
            rewards[best] += r
            total += 1
        return max(range(len(labels)), key=lambda i: visits[i])