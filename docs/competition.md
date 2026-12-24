# Competition notes — Generalist Gaming Agent

## Observation contract (API 1.3)

- `obs.image`: JPEG frame at viewport size (pixels are action coordinates).
- `obs.frames`: frames since previous decision point.
- `obs.history`: up to 8 earlier frames, evenly spread.
- `obs.info`: brief (`description`, `controls`), `remaining_s`, `width`, `height`, clock/limits; `game_id`, `title`, `genre` only for the 4 sample games.
- `obs.last_action`: how previous reply went (refusal reason, timing, dropped programs).
- `obs.held`, `obs.program`, `obs.program_left_s`.

## Actions

11 tools: `click`, `move`, `drag`, `scroll`, `press_key`, `hold_keys`, `key_down`, `key_up`,
`wait`, `sequence` (up to 200 steps), `skip`. Keys printable or named (NAMED_KEYS).

## Timing

- 20 fps, decision point every 4 frames (200 ms).
- Reply takes effect at first decision point after arrival; slow replies land later, never dropped.
- Every reply except `skip` replaces remaining running inputs.
- 90 s per decision limit (evaluation ends game); 15 min startup.

## Scoring

Per-game score in [0,1] between floor (doing nothing = 0) and human baseline (=1).
Public leaderboard = mean over 16 games (incl. 4 samples). Private = mean over other 16 (final rank).
Run-to-run variation 0.001–0.01 if model samples or reply time varies.

## Agent contract

```python
class Agent:
    def __init__(self): ...  # load model once
    def step(self, obs, tools) -> Action: ...
```

One instance plays all 32 games; reset per-game state when `obs.elapsed_s` drops near 0.

## Submission

1. Attach competition dataset + weights/wheels (no internet).
2. Start model server in background if used.
3. `%%writefile /kaggle/working/agent.py`
4. Serve with `GGAInferenceServer().run()` in last cell.
5. Save & Run All, then Submit.

## Local testing

```bash
GGA_HEADLESS=1 python3 -m gga.game --game off_line --agent path/to/agent.py --minutes 1
```