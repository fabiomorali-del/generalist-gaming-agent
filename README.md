# Generalist Gaming Agent (Kaggle Competition)

**Competition:** https://www.kaggle.com/competitions/generalist-gaming-agent
**Deadline:** March 1, 2027
**Prize pool:** $50,000 (1st $16k, 2nd $12k, 3rd $9k, 4th $7k, 5th $6k)
**Category:** Research

## Goal

Build a single offline agent that plays 32 unseen browser games across 10 genres in real time,
using only raw screen frames and mouse/keyboard input. The game never pauses while the agent thinks.

## Local data

Everything pulled from Kaggle is under `kaggle_data/`:
- `gga/` harness (protocol, game runner, browser)
- `kaggle_evaluation/` inference server
- `assets/` four sample games
- `kit/` offline wheels/debs for notebooks
- `submission/agent.py` starter template
- `games.json` game registry

## Project layout

- `src/agent.py` — working agent (submission target)
- `docs/` — competition notes, objectives, rules summary
- `tests/` — local tests
- `experiments/` — experiment logs and variants
- `notebooks/` — Kaggle notebooks (to be added)

## Quick start (local)

```bash
cd kaggle_data
GGA_HEADLESS=1 python3 -m gga.game --game off_line --agent ../src/agent.py --minutes 1
```

## Submission

Write `/kaggle/working/agent.py` defining `class Agent`, then run the inference server.
See `docs/competition.md`.