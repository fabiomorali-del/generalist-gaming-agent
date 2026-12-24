# Objectives

## Primary
Maximize private leaderboard mean score over 16 hidden games (final rank).

## Secondary
- Robust generalization to unseen games (no per-game code).
- Real-time: decisions within 200 ms grid when possible; never exceed 90 s.
- Deterministic replies for reproducible runs (avoid run-to-run variance).

## Phases
1. Baseline: run starter agent, establish local pipeline.
2. Perception: VLM/OCR + state tracking from frames/history.
3. Planning: fast reflex policy + deeper search via `sequence`.
4. Memory: per-game learning across the 10-min episode.
5. Optimization: latency, determinism, submission packaging.

## Success metrics
- Local mean score on 4 sample games trending up.
- Decision latency p95 < 200 ms for reflex path.
- Zero exceptions in step().