"""Simple MCTS over the option list: UCB selection + random rollout, no world model."""
import math, random

class MCTSPicker:
    def __init__(self, iterations=50, c=1.4):
        self.iterations = iterations
        self.c = c
        self.new_game()

    def new_game(self):
        self.stats = {}  # label -> [visits, reward]
        self.labels = None

    def pick(self, options, context):
        labels = [o.label for o in options]
        if labels != self.labels:
            self.labels = labels
            self.stats = {l: [0, 0.0] for l in labels}
        # MCTS: UCB selection with random rollout reward
        # For each iteration, pick best UCB, simulate random reward
        for _ in range(self.iterations):
            # selection: UCB
            best, best_val = labels[0], -1e9
            for l in labels:
                v, r = self.stats[l]
                if v == 0:
                    ucb = 1e9
                else:
                    ucb = (r / v) + self.c * math.sqrt(math.log(sum(s[0] for s in self.stats.values()) + 1) / v)
                if ucb > best_val:
                    best_val = ucb
                    best = l
            # rollout: random reward 0/1
            reward = 1.0 if random.random() > 0.5 else 0.0
            self.stats[best][0] += 1
            self.stats[best][1] += reward
        # pick most visited
        best = max(labels, key=lambda l: self.stats[l][0])
        return labels.index(best)