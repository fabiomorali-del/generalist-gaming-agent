"""UCB picker: tracks per-option rewards (screen change) and picks the option with highest UCB."""
import math, random

class UCBPicker:
    def __init__(self, c=1.4):
        self.c = c
        self.new_game()

    def new_game(self):
        self.counts = {}   # option label -> int
        self.rewards = {}  # option label -> float
        self.total = 0
        self.labels = None

    def pick(self, options, context):
        labels = [o.label for o in options]
        if labels != self.labels:
            self.labels = labels
            self.counts = {l: 0 for l in labels}
            self.rewards = {l: 0.0 for l in labels}
            self.total = 0
        # ensure all present
        for l in labels:
            if l not in self.counts:
                self.counts[l] = 0
                self.rewards[l] = 0.0
        # UCB: try unvisited first
        for l in labels:
            if self.counts[l] == 0:
                self.counts[l] += 1
                self.total += 1
                return labels.index(l)
        # compute UCB
        best, best_val = 0, -1e9
        for i, l in enumerate(labels):
            ucb = (self.rewards[l] / self.counts[l]) + self.c * math.sqrt(math.log(self.total) / self.counts[l])
            if ucb > best_val:
                best_val = ucb
                best = i
        self.counts[labels[best]] += 1
        self.total += 1
        return best

    def update(self, label, reward):
        if label in self.rewards:
            self.rewards[label] += reward
