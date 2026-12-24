#include <vector>
#include <cmath>
#include <random>
#include <algorithm>

extern "C" {
    // Simple UCB1-based MCTS over a list of options.
    // Returns the index of the best option after `iterations` simulations.
    int mcts_select(int n_options, int iterations, double exploration) {
        std::vector<int> visits(n_options, 0);
        std::vector<double> rewards(n_options, 0.0);
        std::mt19937 rng(42);
        int total = 0;
        for (int it = 0; it < iterations; it++) {
            // UCB selection
            int best = 0;
            double best_val = -1e18;
            for (int i = 0; i < n_options; i++) {
                if (visits[i] == 0) { best = i; best_val = 1e18; break; }
                double ucb = (rewards[i] / visits[i]) + exploration * std::sqrt(std::log(total + 1) / visits[i]);
                if (ucb > best_val) { best_val = ucb; best = i; }
            }
            // rollout: random reward
            std::uniform_real_distribution<double> dist(0.0, 1.0);
            double r = dist(rng);
            visits[best]++;
            rewards[best] += r;
            total++;
        }
        // pick most visited
        int idx = 0;
        for (int i = 1; i < n_options; i++) {
            if (visits[i] > visits[idx]) idx = i;
        }
        return idx;
    }
}
