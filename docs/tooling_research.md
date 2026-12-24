# Tooling research: 3 tools for the Generalist Gaming Agent

Forge — ML Engineer, 2026-12-23. Companion to `docs/orchestrator_model_selection.md`.

Scope: survey arXiv / GitHub / web for tools the GGA submission does not use yet, on the
four focus axes — (1) fast perception (Rust/ONNX), (2) planning (MCTS / world model),
(3) per-episode memory, (4) determinism — and deliver **exactly 3 tools**, each with source
URL, validation cost and expected gain.

Discipline (global `AGENTS.md`): every number is tagged **[VERIFIED]** (with the command or
source that produced it) or **[INFERRED]** (with premises). There is **no local score** for
the 16 hidden games; every "expected gain" names its proxy.

---

## 0. The three tools (one line each)

| # | Tool | Axis | Source | Validation cost | Expected gain (proxy named) |
|---|------|------|--------|-----------------|------------------------------|
| 1 | **vLLM batch invariance** (`VLLM_BATCH_INVARIANT=1`) | determinism | vLLM docs / `docs/features/batch_invariance.md`; tracking issue #27433; PRs #60074, #75082, #75862 | 1 GPU kernel run on the 96 GB card to prove bit-identity on our checkpoint (~0.5–1 h) + 1 public-LB submission | 0 mean LB gain; variance cut on identical prompts → A/B and submission runs become attributable. Proxy: rule-stated run-to-run band 0.001–0.01 + public-ladder re-runs |
| 2 | **ocrs + rten** (Rust OCR on ONNX, CPU-only) | fast perception | github.com/robertknight/ocrs (crate 0.14.0); github.com/robertknight/rten (0.28.0); models huggingface.co/robertknight/ocrs | 0 GPU-h locally (build + bench already done here); paired A/B on the 4 sample games (~80 min CPU); 1 LB submission | **[INFERRED]** start-screen text names the start key → cut time-to-first-move (≤ `START_PATIENCE_S` = 10 s → ~0.4 s); HUD digits give the memory layer its success signal. Proxy: 4 sample games + recordings in `/tmp/opencode/vid_test/` |
| 3 | **SPIKE** (event-triggered dual controller + hierarchical memory) | per-episode memory | arXiv:2605.18636; github.com/wencanjiang/SPIKE (MIT) | 0 GPU-h for the picker/memory unit tests (replay recorded steps); ~80 min CPU paired A/B on 4 sample games; 1 GPU kernel run + 1 LB submission | **[VERIFIED paper]** StarDojo Lite-100 SR +5.0 pp (38.5 % rel.), budgeted SR +9.3 pp (75.6 % rel.), tokens −54.9 %, latency −40.8 %. **[INFERRED on GGA]** only the memory + override parts are ported; token/latency saving is smaller here because the orchestrator is already rate-limited |

Not selected: **planning / world models** — Tycho (arXiv:2607.28287, MIT, commit Nov 2026)
builds executable world models per game, but the paper itself reports 0–759 builder calls per
run, USD 26–460 per condition, and that on its own public set all 16 conditions reach
98.68–100.00 mean RHAE (scores no longer separate policies; only actions and cost do). A
4–25 s orchestrator refresh and a 10-minute GGA episode cannot pay that bill, and the
marginal gain is not demonstrated even by the authors. Full exclusion table in §5.

---

## 1. Tool 1 — vLLM batch invariance (`VLLM_BATCH_INVARIANT=1`)

**Source:** https://docs.vllm.ai/en/latest/features/batch_invariance.html (source
`vllm-project/vllm/docs/features/batch_invariance.md`, read 2026-12-23). Tracking issue
vllm#27433. Ancestor library: github.com/thinking-machines-lab/batch_invariant_ops
(18 unique samples per 1000 before → 1 after, per its README).

### What it does [VERIFIED docs]

"The output of a model is deterministic and independent of the batch size or the order of
requests in a batch." Enabled with one env var: `VLLM_BATCH_INVARIANT=1`. Status: **beta**.

- Hardware: NVIDIA compute capability **≥ 8.0**; AMD Instinct gfx90a/gfx942/gfx950; Intel
  XPU with `TRITON_ATTN`.
- **Tested models** include the Qwen3.5/3.6 hybrid family: `Qwen/Qwen3.5-0.8B`,
  `Qwen/Qwen3.5-4B` (text, single image, video), **`Qwen/Qwen3.6-35B-A3B-FP8` (CUDA only)**,
  plus `Qwen/Qwen3-30B-A3B`, Qwen3-VL-4B/8B, and others. **Our chosen checkpoint
  `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` is not on the list** — that is the whole reason the
  validation below exists.
- Implementation (selected items relevant to our serve): deterministic attention/other
  kernels; disables optimisations that may introduce non-determinism; under TP keeps custom
  all-reduce with fixed ascending-rank fp32 order and disables FlashInfer/AITER/QuickReduce
  all-reduce (we run TP=1); bf16 forward linears use tuned matmul table entries where
  available (Ada/Hopper/Blackwell) and a generic M-bucket config otherwise; *"On CUDA,
  prefers a batch-invariant mixed-precision linear kernel (Humming) for weight-only
  quantized layers; when none is available, compressed-tensors WNA16 layers unpack the
  weight and use the batch-invariant matmul"*; logprobs (sampler, **speculative decoding**,
  prompt) computed from contiguous FP32 logits.
- Cost, stated by the authors: *"Enabling batch invariance may impact performance compared
  to the default non-deterministic mode. This trade-off is intentional."* No number given.
- Third-party anchor for that cost: **Detent** (arXiv:2611.10611, Nov 2026) reports that
  engines' deterministic modes cost **1.67–10.3× latency per output token** vs stock on its
  workloads, while Detent's own kernel-selection pinning costs 1.04–1.17×. No public code
  for Detent was found (GitHub search empty; paper cites only DeepGEMM) → watch-list, not
  adoptable today. SamePath (arXiv:2612.11575) is the cross-vendor variant; also no code.

### The catch that the flag alone does not fix [VERIFIED: vllm PR #60074 (merged) + issue #58899 (open)]

The env var gives **batch invariance**, not **run-to-run determinism**. PR #60074
("[Bugfix][Compile] Pin Inductor kernel configs under VLLM_BATCH_INVARIANT", merged) and its
issue #58899 document that *with* `VLLM_BATCH_INVARIANT=1`, greedy output can still change
between restarts because Inductor autotunes reduction kernels at first launch (e.g. the
fused q/k RMSNorm + RoPE combo kernel in Qwen3) and different configs reduce in different
order. The PR pins `inductor_compile_config` (`batch_invariant=True`,
`combo_kernels=True`, `benchmark_combo_kernel=False`) and reports, forcing first vs last
candidate on 1×A40, torch 2.13+cu132, 8 prompts greedy 64 tok:

| model | main (tokens differ / logprobs differ) | with PR |
|---|---|---|
| Qwen3-0.6B | 5/8, 8/8 | 0/8, 0/8 |
| Qwen3-8B | 2/8, 8/8 | 0/8, 0/8 |
| Qwen3-14B | 1/8, 8/8 | 0/8, 0/8 |
| Qwen2.5-7B-Instruct | 0/8, 8/8 | 0/8, 0/8 |
| **Qwen3-30B-A3B-FP8 (MoE)** | **7/8, 8/8** | 0/8, 0/8 |

An independent check on a released build (v0.31.0, RTX 4090, Qwen3-4B, 48 concurrent
requests, producer + separate checker process, fresh compile cache; comment on #60074,
13 Oct 2026) reported default config **0/48 bit-identical requests, 1 710/7 680
bit-identical tokens, max |logprob diff| 0.29**; with the PR's inductor config passed via
`--compilation-config '{"inductor_compile_config":{"batch_invariant":true,"combo_kernels":true,"benchmark_combo_kernel":false}}'`
**48/48 requests and 7 680/7 680 tokens bit-identical, diff 0** (bf16 and FP8). Throughput
was unchanged in the PR's own bench (0.6B 18.89→18.90 req/s, 8B 3.23→3.23 req/s).

Consequence for us: **use a vLLM build that contains #60074** (or pass the compilation
config explicitly) and verify **restart-to-restart** identity too, not just batch-1 vs
batch-2 — otherwise automated retries of the same submission can still diverge. Both the
flag and the compile config go through the same `BATCH_INV=1` switch described next.

### Why it matters to us — the variance we already see [VERIFIED]

1. Competition notes: *"Run-to-run variation 0.001–0.01 if model samples or reply time
   varies"* (`docs/competition.md`).
2. Public ladder, same notebook re-run by us or by the author: **0.316 vs 0.320**
   (ozertuu tuned), **author 0.388 → own 0.361**, **ozertuu 0.429 → own 0.361**
   (`/tmp/opencode/vg.zip`, `public_agents_board.csv` / `our_submissions.csv`, cached
   2026-12-23). Those differences also include code and harness differences — they are an
   upper bound on what sampling/timing noise alone does.
3. Our own stack has **three** variance vectors, only one of which vLLM fixes:
   - **vLLM batching** (this tool): with `temperature=0.0` the plan text can still change
     with the batch the request lands in (the orchestrator is asynchronous, `MIN_GAP_S=4`,
     `ThreadPoolExecutor(1)`, so batch membership depends on timing).
   - **Python `hash()` of frames**: `perception_fast.py::frame_hash` falls back to
     `hash(jpeg)` and `kaggle_kernel_fast/agent_memory.py` uses `hash(obs.image)`; Python
     salts `hash()` per process (`python3 -c "print(hash(b'frame'))"` → different values on
     each run). Harmless inside one process (cache is per-process) but it means the cache key
     is not reproducible across runs; the Rust `gga_fast.frame_hash` (FNV-1a) exists and is
     stable — use it or `blake2b`.
   - **Reply timing**: `latency_budget.csv` maps reply seconds → grid points late
     (0.1 s → 1; 1.0 s → 6; 2.0 s → 11; 4.0 s → 21; action age 0.2–4.2 s). A
     batch-invariant orchestrator that answers 1.5 s instead of 0.6 s shifts the frame a
     plan lands on even with identical text. So batch invariance must be *measured on
     latency* too, not assumed free.

### How to enable / what to add

`tools/serve_orchestrator.sh` now has an opt-in toggle `BATCH_INV=1` (default off, so no
existing run changes): it exports `VLLM_BATCH_INVARIANT=1`, adds the PR #60074 Inductor
pinning through `--compilation-config` (set `COMPILE_CFG=''` to drop it if the installed
vLLM rejects unknown keys) and prints `batch_inv=1` in the banner. Verified with a stub
`vllm` that the default run passes neither and `BATCH_INV=1` passes both; `bash -n` clean.
The open compatibility questions on **our** config, in the order the test should answer them:

1. `--quantization moe_wna16` (GPTQ-Int4 MoE) — docs item 8 says WNA16 unpacks and uses the
   batch-invariant matmul when the Humming kernel is unavailable; this path is not in the
   tested list → bit-identity unknown. (The 23 Oct independent check in #60074 only covers
   bf16 and FP8 W8A8.)
2. `--speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":2}'` — docs
   item 10 covers speculative-decoding logprobs, but the tested-models list is FP8/unquantised;
   if the flag errors or outputs are not bit-identical, test with `NO_SPEC=1` first.
3. `--attention-backend FLASHINFER` / `--moe-backend triton` — docs disable
   FlashInfer/AITER/QuickReduce *all-reduce* under TP (we are TP=1); if the server refuses
   to start, fall back to the deterministic backends the docs use (`FLASH_ATTN` /
   `TRITON_ATTN`) and note the change.

### Validation cost (exact)

| step | where | cost | pass criterion |
|---|---|---|---|
| T1.1 boot with `BATCH_INV=1` on the 96 GB card | 1 Kaggle GPU kernel (or local 96 GB box) | ~10 min of a 9 h budget | server answers `/v1/models` inside the 15 min startup budget; if `--compilation-config` is rejected, boot without it and note the vLLM version |
| T1.2 batch identity: one fixed prompt (the orchestrator payload of §9 of the other doc, greedy), sent 10× alone (batch 1) and 10× as 2 concurrent requests (batch 2), same `seed`; hash the JSON text; repeat with `BATCH_INV=0` | same kernel | ~5 min | `BATCH_INV=1`: 1 unique hash across both batches. `BATCH_INV=0`: report the number of unique hashes |
| T1.2b restart identity (the #58899 mode): 4 separate server restarts with fresh caches, same fixed prompt, greedy | same kernel | ~4 × (boot + 1 request) ≈ 20 min if the boot is ~5 min | `BATCH_INV=1` + compile config: 1 unique hash over the 4 restarts |
| T1.3 latency: p50/p95 seconds per plan, `BATCH_INV=0` vs `1`, 20 prompts each | same kernel | ~5 min | ≤ 3 s p95 (else the 2 s budget decision in §7 of the model doc flips to the 27B) [INFERRED threshold] |
| T1.4 score sanity | 1 public-LB submission, same code, only the env var | 1 submission (daily quota) + ~1 h kernel | LB delta within the noise band, report both |

If bit-identity fails on the GPTQ checkpoint and passes with `NO_SPEC=1`, the trade is
"determinism vs MTP speed": pick determinism for the A/B harness and for submissions where
the plan budget is not binding. If it fails on the GPTQ path even without MTP, the honest
conclusion is "batch invariance is not available for our checkpoint in this vLLM release"
— record the number of unique hashes in `BATCH_INV=0` as the size of the problem and fall
back to determinism at the agent layer (fixed seeds, FNV/`blake2b` frame keys).

### Expected gain, explicit

- **[VERIFIED]** The feature exists, is a one-variable opt-in, is documented for the
  Qwen3.5/3.6 hybrid family (FP8), and its authors state a latency cost.
- **[INFERRED]** Expected LB change on average: **0** — determinism removes noise, it does
  not add skill. What it buys is *attribution*. Arithmetic on the rules' own band
  (0.001–0.01 per run): to resolve a mean-LB difference δ at ~95 % you need roughly
  n ≈ (2.8·σ/δ)² repeats of each configuration. With the band's top σ=0.01 and δ=0.006
  (the size of the public-notebook re-run gap), n ≈ 22 — more than the daily submission
  quota allows. If batch invariance is the dominant term and σ falls to ≈0.002 (the bottom
  of the band), n ≈ 1–2. Premise: the two terms (batch-dependent sampling, reply timing)
  behave like independent noise, and the timing term is *not* what this tool fixes — T1.3
  measures the latency side before trusting the second half.
- **[INFERRED]** Second-order: a sampled plan that is *worse* than the greedy plan costs
  score on that refresh; removing the sampling component removes that tail. Unquantified on
  GGA; the 4-sample-game A/B is where it would show.

---

## 2. Tool 2 — ocrs + rten: OCR as a fast Rust perception channel (CPU-only, ONNX)

**Sources:**
- https://github.com/robertknight/ocrs — crate `ocrs` **0.14.0** (crates.io: 970 997 downloads,
  updated 2026-11-08; licence **MIT OR Apache-2.0**; deps: rten 0.28, rten-imageproc,
  rten-sequence, rten-tensor, rayon). Engine + CLI, pure Rust.
- https://github.com/robertknight/rten — crate `rten` **0.28.0** (crates.io: 3 103 510
  downloads, updated 2026-11-08), CPU-only inference runtime with SIMD; ONNX support via
  feature `onnx_format` (default); Python wheel `rten` on PyPI is **0.29.0a1** (pre-release,
  `cp312-abi3` manylinux x86_64) — alpha, so prefer the repo's existing maturin/pyo3 path
  (`rust/gga_fast`) over depending on the alpha wheel.
- Models: https://huggingface.co/robertknight/ocrs — `text-detection-ssfbcj81.onnx`
  (2 518 158 B, input shape `[batch, 1, 800, 600]`) and
  `text-rec-checkpoint-s52qdbqt.onnx` (9 713 787 B, input `[batch, 1, 64, seq]`), licence
  **CC-BY-SA-4.0** (trained on HierText CC-BY-SA 4.0 + synthetic). Attribution + share-alike
  must be carried in the notebook's licence notes.

### What we measured locally [VERIFIED — this machine]

Environment: Intel Xeon E5-2697 v4 @ 2.30 GHz, 36 logical CPUs; Rust release build of a bench
crate (`/tmp/opencode/ocrs_bench`) against `ocrs 0.14.0`, `rten 0.28.0`, `rten-imageproc
0.28.0`, `image 0.25`; the two ONNX models above. Frames are 0.5 fps stills from recordings
of the official harness (`gga.game`, headless, `GGA_SEED` default, system Chrome 159 +
Playwright 1.60.0 in `/tmp/opencode`; recordings in `/tmp/opencode/vid_test/<game>/*.webm`).
"recognize-only" = we pass the crop box directly as one text-line rect, skipping the
detector; "full" = `detect_words` → `find_text_lines` → `recognize_text`.

| measurement | median | output |
|---|---|---|
| load both models | 14–18 ms | — |
| recognize-only, off_line score crop 64×20 | **16.0–17.8 ms** | `"349"` |
| recognize-only, off_line HUD 100×35 | 14.0–15.5 ms | `"177"` |
| recognize-only, blarglike HUD strip 1060×36 | **78.5–94.4 ms** | `"Battery: 47 50 Nutrients: 2 Floor: 1 Scor: 2 High Score: o Daily Run: 20260101"` |
| recognize-only, cavebots HUD 400×40 | 29.9–32.7 ms | `"-"` (miss — crop had no text, or the HUD is elsewhere) |
| recognize-only, asteroid HUD 340×60 | 23.2–24.7 ms | `""` (miss) |
| recognize-only, full 640×640 frame | 20.0 ms | `"?"` |
| full pipeline, 640×640 (off_line last frame) | detect 225–253 ms + recognize 289–316 ms | `"?"` — the whole 640×640 frame as a text line does not work |
| full pipeline, 1600×1000 (blarglike frame) | detect 235–267 ms + recognize 45–48 ms | full HUD line + credits |
| `ocrs` CLI 0.14.0, cold process on `final.jpg` | 0.24–0.29 s | `"349"` |
| reference: `o1_perception.Scene(jpeg)` (Python, 96×60 grid) 640×640 / 1600×1000 | 6.4–8.0 ms / 5.0–5.7 ms | — |

Notes from the same runs:
- **The detector is the expensive part and it has a fixed 800×600 input** → it resizes the
  whole frame and costs ~230 ms regardless of the crop. **Never run detection every step**
  (the grid is 200 ms). Either run recognition-only on a crop someone else chose
  (`Scene.salient()` / a fixed HUD strip), or run the full pipeline at 1 Hz in a background
  thread, cache by frame hash.
- Recognition-only scales with crop width (15 ms at 64–140 px, 80–95 ms at 1060 px), and is
  stable with 1 thread vs 36 (`RAYON_NUM_THREADS=1` moved numbers by <10 %).
- `allowed_chars = "0123456789.,:+-/%"` produced identical text on the three digit crops
  (`"349"`, `"177"`, `"34 "`) — restricting the alphabet is free and removes letter
  confusions on score HUDs (`o` vs `0` above).
- **Quality is uneven** — record this honestly: off_line title screen read correctly
  (`"press space to start | Score: 0 | Highscore: 0 | LINE | Move around with Arrow Keys |
  Your score is the amount of time you spend on the line"`); cavebots menu read
  (`"CaveBots | PLAY | SETTINGS | CREDITS"`); blarglike HUD readable with small errors
  (`Scor:`, `o` for `0`, `50` for `50`); asteroid intro paragraph read with `U`/`V`
  substitutions (`UALUEABLE`, `HAUE`), and asteroid *gameplay* HUD was not transcribed at
  all. A tight 64×20 score crop gave `349` while a loose 140×55 crop gave `34 ` → crop
  tightly around the digit box.
- We sampled ~30 frames total; that is enough to prove the latency and the feasibility, not
  enough to quote an accuracy rate. Label 50–100 HUD frames per sample game before quoting
  one.

### How it maps to the repo

- `rust/gga_fast/` already builds a pyo3 `cdylib` wheel with maturin (0.1.0 wheel in
  `kaggle_kernel_fast/`, 543 KB) and is imported through `perception_fast.py`
  (`has_rust()`). Add a second crate `rust/gga_ocr/` (crate-type `cdylib`, deps `ocrs 0.14`,
  `rten 0.28` with `onnx_format`, `image 0.25`) exposing
  `recognize_lines(jpeg: &[u8], boxes: Vec<(f32,f32,f32,f32)>, allowed_chars: Option<String>) -> Vec<String>`
  plus `detect_text(jpeg) -> Vec<(f32,f32,f32,f32)>` for the 1 Hz path, mirror `gga_fast`
  (`#[pyfunction]`, `#[pymodule]`), ship the `.whl` and the two `.onnx` files (12.2 MB) in
  `kaggle_kernel_fast/`. `perception_fast.py` gains `ocr_boxes(...)` / `ocr_screen(...)` with
  `has_ocr()` and a `None` fallback so the notebook never hard-depends on it.
- `kaggle_kernel/o1/o1_agent.py`:
  - the **start step** (`_start_candidate`) currently cycles candidates every
    `START_EVERY=2` steps up to `START_PATIENCE_S=10 s`; an OCR line containing "press",
    "space", "click", "play", "start" names the input directly → feed it as the first start
    candidate;
  - the orchestrator prompt's `notes` (600 chars, `NOTES_CHARS`) gains the HUD line
    (`"Score: 12"`, `"Floor: 2"`, `"Energy: 20"`) so the "goal" is grounded in the game's own
    numbers;
  - the memory key in Tool 3 becomes `(Scene.signature(), hud_digits)`.
- Run OCR on a worker thread and key its result by `frame_hash` (same pattern as the
  orchestrator's `ThreadPoolExecutor(1)`), or only re-run when `Scene.distance` says the HUD
  strip changed.

### Validation cost

- Build + bench: **already spent, 0 GPU-h** (Rust release build ≈ 2 s incremental; the crate
  graph compiled once here).
- Accuracy + effect: paired A/B on the 4 sample games via `experiments/ab_harness.py`
  (headless, CPU only; ~10 min per game per arm ≈ 80 min), proxy metrics:
  time-to-first-move (menu → game), start-candidate attempts, HUD digit accuracy vs manual
  labels, added p95 step latency.
- Score: **1 public-LB submission** (proxy = 16 public games; no hidden-game readout before
  final). Label budget may be needed for the submit; plan it as one of the daily
  submissions.

### Expected gain, explicit

- **[VERIFIED local]** Latency: 14–18 ms to load, 15–95 ms per HUD crop recognition-only;
  the detector is ~230 ms and must stay off the hot path. The 200 ms grid budget is not
  threatened if recognition runs on a crop, and is threatened if detection runs every step.
- **[INFERRED]** Start-step effect: on the 4 sample recordings, **2 of 4** opening/menu screens
  were read with literal text naming the input — off_line (`"press space to start"`, `"LINE"`,
  `"Move around with Arrow Keys"`) and cavebots (`"CaveBots | PLAY | SETTINGS | CREDITS"`);
  blarglike's opening frames were credits/music text and asteroid's intro was a paragraph,
  i.e. not every game puts the start key in DOM text (premise). When it does, the start step
  drops from up to `START_PATIENCE_S` = 10 s of candidate cycling (`START_EVERY=2`) to ~1
  step. On games whose score accumulates with time (off_line: "score is the amount of time
  you spend on the line") 10 s of a 600 s episode is **≤1.7 % of the episode's maximum raw
  score** — an upper bound on the start-step gain, not a prediction.
- **[INFERRED]** Second-order: HUD digits make the "did the last option help?" signal in
  Tool 3 a real number (score delta) instead of a screen-change proxy; and an unchanged score
  over N seconds is a cheaper trigger for the orchestrator's **failure** event than
  `STALL_STEPS` (which fires on a still screen, not on a stuck score).
- No numeric LB prediction is defensible from a 30-frame sample; that is exactly what the
  A/B in "Validation cost" is for.

---

## 3. Tool 3 — SPIKE: event-triggered dual controller + hierarchical memory

**Sources:** arXiv:2605.18636 (v1, 18 May 2026) — *"SPIKE: An Adaptive Dual Controller
Framework for Cost-Efficient Long-Horizon Game Agents"* (Zhejiang Univ. / NUS / NTU);
code https://github.com/wencanjiang/SPIKE (MIT, 20 stars, pushed 2026-05-20). Not mentioned
in any of the five public GGA repositories inspected (cyber-winner, phucthaiv02, phylipgenty,
shawny1b0609, alvaschul: README grep for SPIKE/Tycho/ocrs/Detent → none).

### What it is [VERIFIED paper + repo tree]

- **Event-triggered amortized deliberation**: strategic reasoning is reused across stable
  segments and re-invoked at **visual, progress, repetition, or failure** boundaries.
- **Adaptive dual controller**: a Strategic Controller (plan + recovery) plus a bounded
  Reactive Controller that executes fast locally and may **override** a stale proposal.
- **Controller-specific hierarchical memory**: a State-Action Memory Bank (SA-MB, routine
  reuse) separate from a State-Action Knowledge Graph (SA-KG, evidence for replanning);
  `agent/cradle/memory/sa_kg.py` stores `StateNode` / `ActionEdge` with `success` and
  `reward`, uses a vector store (chromadb) for similarity, writes only after
  self-reflection validates success, has time decay and success-rate stats.
- Results on **StarDojo Lite-100**: SR +5.0 pp (38.5 % relative) over the strongest
  Lite-100 baseline; Budgeted SR +9.3 pp (75.6 % relative); **tokens −54.9 %, latency
  −40.8 %**; ablations: event triggering, reactive override, heterogeneous memory each
  contribute; transfer check on RDR2 (13 tasks × 3 runs = 39 rollouts).

Caveat on the code: it is a full `cradle` long-horizon runner for StarDojo/Stardew (DualBrain
with big/little LLM brains, LangGraph workflow, vector DB). We port the **ideas**, ~150 lines,
not the dependency tree (chromadb, embeddings, LangGraph are not available offline in the
Kaggle image at acceptable cost).

### Mapping to the repo — what is already there and what is missing [VERIFIED local grep]

| SPIKE component | today in `kaggle_kernel/o1/` | gap |
|---|---|---|
| Event-triggered deliberation | `o1_agent.py`: `REFRESH_S=25`, `MIN_GAP_S=4`, `CHANGE_DISTANCE=0.30`, `STALL_STEPS=15` — the refresh *is* event-triggered | **already our prior art** — do not re-sell it; SPIKE's addition is the *progress/repetition* triggers, not the visual one |
| Reactive override of a stale plan | picker only chooses an index into the orchestrator's list; start/freeze heuristics live in `TwoTierAgent` | picker cannot override with its own option; add a confidence/override path |
| SA-MB: success-gated state→action memory | `agent_memory.py` caches `frame_hash → action` (256 entries, cleared per game); `kaggle_kernel/picker_ucb.py::UCBPicker` has `counts`/`rewards`/`update()`… | …**`update()` is never called anywhere** (grep: no call site in `src/`, `kaggle_kernel/`, `experiments/`) and `picker_mcts.py` rolls out *random* rewards; no semantic key, no outcome, no similarity |
| SA-KG: structured evidence for replanning | orchestrator prompt gets `notes` (600 chars, screen labels only) | no (state, action, outcome) evidence passed to the next `propose()` call |

### Proposed port (small, testable without a GPU)

`kaggle_kernel/picker_memory.py`, wrapping any picker:

```python
# key: (Scene.signature() quantised to a few buckets, ocr HUD digits if Tool 2 is on)
# value: {option_label: [tries, success, last_success_t]}
# reward for the last picked option, computed in o1_agent from the NEXT observation:
#   changed = scene.distance(prev_scene) > STATIC_DISTANCE
#   success = changed or (ocr_score is not None and ocr_score > prev_score)
# pick(): if a known-successful label is in the current options and the scene key matches,
#         return it (SA-MB hit, no orchestrator call); otherwise delegate to the wrapped picker.
# Also call self.picker.update(last_label, reward) here — the 5-line wiring UCBPicker lacks today.
```

and in `o1_agent.py` after `scene` is built: compute the reward from the previous option,
record it in the picker, and add the top-3 `(scene key, label, success)` records to the
orchestrator prompt (`notes`) — the SA-KG-lite evidence, as a text table (no vector DB).

### Validation cost

| step | how | cost |
|---|---|---|
| T3.1 unit replay on recorded episodes | `kaggle_data/runs/20261221_220248_src_agent/off_line/steps.jsonl` (297 steps) + the 4 recordings in `/tmp/opencode/vid_test/`; assert the reward function fires, the memory hits on a repeated screen, and the picker falls back when the key is new | 0 GPU-h, minutes |
| T3.2 paired A/B on the 4 sample games | `experiments/ab_harness.py --agent-a src/agent.py --agent-b src/agent_memory.py --minutes 10 --repeats 3` with `GGA_PICKER=memory` | ~4 games × 10 min × 2 arms × 3 repeats ≈ 4 h CPU (can run 2 in parallel) |
| T3.3 orchestrator-call saving | 1 GPU kernel run with the 35B (or 9B) server up; count `propose()` calls per episode, tokens, p95 latency | ~1 h of a 9 h kernel run |
| T3.4 score | 1 public-LB submission | 1 submission + ~1 h kernel |

Proxy disclosure: the **only** score proxy outside the hidden games is the public LB (16
games including the 4 samples). On the 4 samples the local harness scores nothing
(`READERS` is empty locally, `score: null` in every `episode.json`), so the local A/B must be
read through process metrics: screen-change rate per step, orchestrator calls per episode,
time-to-first-progress, repeated-screen hit rate.

### Expected gain, explicit

- **[VERIFIED paper]** StarDojo Lite-100: SR +5.0 pp / budgeted SR +9.3 pp; tokens −54.9 %;
  latency −40.8 %. Those are not GGA numbers.
- **[INFERRED on GGA]** tokens/latency: the paper's saving comes from not calling the
  strategic model at every step. Our orchestrator is already only called on trigger
  (`REFRESH_S=25`, `MIN_GAP_S=4`, change/stall) — one in-flight call at a time — so the
  token/latency portion is mostly already banked; what remains is the **progress/repetition**
  trigger (score unchanged / same option repeated N times → ask earlier than 25 s), which is
  worth at most the difference between the current trigger and "one refresh earlier" on the
  ~2–6 screen changes per 10-min episode. Premise: the orchestrator call is the expensive
  resource, and an earlier refresh is worth more than a late one.
- **[INFERRED on GGA]** success: memory reuse can only pay on a *repeated* screen within
  the same episode. In the one recorded episode we have (off_line, 60 s, 297 replies, 294
  replaced, 36-core CPU `src/agent.py`), the play field is continuous, so repeats are
  partial; the hidden 16 include turn-based and menu-heavy games (ladder: "turns mode"
  appears in two of the top public notebooks), where repeats are the norm. Unquantified
  until T3.2. Do **not** quote +5 pp from StarDojo as a GGA expectation.

---

## 4. Incidental findings (not one of the 3 tools, worth a line)

- `kaggle_kernel/agent_code.py::_gen_code` still sends `"reasoning_effort": "none"`,
  `max_tokens: 256`, no image and no JSON schema — the same pattern that was silently
  falling back in `orchestrator_llm.py` before its §9 fixes. With Qwen3.5 thinking on by
  default, 256 tokens go to the hidden reasoning and the content comes back empty → the
  code branch always falls through to `self._base`. One-line class of fix already applied
  in `orchestrator_llm.py`: `chat_template_kwargs: {"enable_thinking": False}` + schema +
  a frame.
- `kaggle_kernel_fast/agent_memory.py` uses `hash(obs.image)` (see §1) and is the only
  fast-kernel file that abandoned the Rust hash; `kaggle_kernel/agent_memory.py` uses
  `perception_fast.frame_hash`, which falls back to `hash(jpeg)` when the wheel is not
  importable.
- `UCBPicker.update()` and the UCB arm logic exist but nothing ever calls `update()`
  (verified by grep over `src/`, `kaggle_kernel/`, `experiments/`), so UCB is currently a
  round-robin with extra steps: with the reward always left at 0 the pick order is
  `[0,1,2,3,4,0,1,2,3,4,...]` (15 picks verified); when we fed reward=1 on option 2 over 60
  pulls it converged on option 2 (`counts: opt2 44, others 4 each`; next pick 2). Tool 3
  wires this as a side effect.
- `picker_mcts.py` is honest about itself: "UCB selection + random rollout, no world model"
  — do not cite it as a planner; there is no MCTS in the tree that uses an environment
  model.
- Attribute note: the Tycho numbers quoted in §0/§5 are from the repo README's
  November-2026 study (v2 paper, 4 models, 48 runs of 25 games), not from the v1 arXiv
  abstract (which reports Claude Opus 4.8, RHAE 88.49 via delegation / 100.00 with GPT-5.6
  Sol). Both readings agree on the qualitative point: the builder is expensive and the
  score stops separating policies on the public set.

---

## 5. Candidates checked and not selected

| candidate | source | why not |
|---|---|---|
| AutoPILOT (closed-loop `def run(api)` controllers, wake events, 120 s cap) | arXiv:2611.28202; autopilot-harness.github.io ("code coming soon") | controllers at 5 Hz are already in cyber-winner (`def control(s)`, CtlTracker, `ACT_SECONDS=0.0`), phucthaiv02 (`gga_harness/controller.py` quotes the ARC-AGI-3 REPL lineage) and in the 0.429 notebook; our `agent_code.py` is a primitive version. Prior art. The genuinely new bit — wake-on-event handoff — is a smaller change to `o1_agent` than the three above and can be folded into Tool 3's triggers |
| SIGame (code-as-policy, write–test–revise between attempts) | arXiv:2611.24590; github.com/TabibitoQZP/SIGame | 47.80 % vs 30.90 % over ≤8 one-minute *executions per run*; GGA hands each game **one** 10-minute episode (a restart throws away progress), so the inter-attempt loop does not map; the within-episode revision loop is prior art (cyber-winner v82 / ozertuu 0.429) |
| AutoHarness (synthesise a harness to prevent illegal moves) | arXiv:2603.03329 | the harness problem (illegal moves) is the TextArena/chess one; our protocol already refuses bad actions and returns `last_action.error`, and `o1_actions.parse_option` sanitises the option grammar — no marginal gain |
| Tycho (programmatic world models, State/transition/render/outcome, repair) | arXiv:2607.28287; github.com/NIMI-research/Tycho (Apache-2.0, 66★) | **the planning axis we did not pick**: the repo's November-2026 updated study (v2 paper; 48 runs × 25 public games, 4 models) reports 0–759 builder calls per run, USD 26–460 per condition, 3 500-call limit, and all 16 conditions between 98.68 and 100.00 mean RHAE — "the score no longer separates the policies on the public games; the comparison rests on actions and cost" (README). A world-model builder does not fit a 10-min real-time episode on one GPU. Revisit only if the team wants a "world model" story and accepts a 96 GB offline 20–30B model taking the builder role |
| MFM multimodal filesystem memory | arXiv:2610.22686 | no public code found in a GitHub search (2026-12-23); Minecraft/computer-use; the useful idea (episodic + spatial + semantic + procedural + working with evidence pointers) needs a filesystem and long horizons, not a 10-minute episode |
| EpicStar (episodic replay + dynamic gating) | arXiv:2608.12626; github.com/ethanyiwu/EpicStar (MIT, 4★, Aug 2026) | SC2-specific implementation, 4 stars, older; the gating idea ("execute retrieved action directly or reason") **is** the SA-MB hit path of Tool 3, so no separate slot |
| Activity Frames (deterministic screen-activity compilation) | arXiv:2608.05784; github.com/nossa-y/activity-frames (MIT, 525★, PyPI 0.2.2) | deterministic, zero-model, 68 ms for a day, 86× smaller, 98.4 % QA — but it compiles a *nocta-recorder SQLite capture DB* (`frames`, `ui_events`, `elements` tables) with dwell/session/flicker rules for human desktop use. Adaptable as the deterministic `notes` format (a typed digest of the episode instead of a 600-char string); noted as a follow-up, not in the three |
| Detent / SamePath (batch-invariant serving at near-stock speed) | arXiv:2611.10611; arXiv:2612.11575 | no public code found (2026-12-23). Watch-list: if Detent's implementation lands, it replaces Tool 1's flag and removes the 1.67–10.3× penalty |
| MindStudio / Game2Player / VISTA / Realtime-Bench / "The World Won't Wait" TORSI | arXiv:2606.16070, 2611.24154, 2610.02200, 2610.22155, 2610.20665 | benchmarks, training pipelines or harnesses that need weights/training time or human data; TORSI (two-timescale self-improvement with a slow teacher writing instructions for a fast student) is conceptually the AutoPILOT/SIGame loop — prior art |

---

## 6. Execution order and what is still unknown

1. **Tool 1 first** (cheapest to test, gates every A/B that follows). T1.1–T1.3 in one GPU
   kernel run. Unknowns: GPTQ-Int4 MoE + MTP compatibility; latency penalty on Blackwell.
2. **Tool 3** next (pure Python, no GPU): wire `picker.update`, add `picker_memory.py`, run
   T3.1 on the recorded episode, then T3.2 A/B.
3. **Tool 2** last (Rust build + wheel, then T2 A/B). Unknowns: OCR accuracy rate on labelled
   HUDs; whether the 1 Hz detector path is worth its 230 ms in a background thread;
   CC-BY-SA-4.0 attribution in the notebook.
4. **One public-LB submission per tool** at the end of its A/B, never two tools at once — the
   ladder's re-run records move a notebook by up to 0.068 (ozertuu 0.429 → our re-run 0.361;
   author 0.388 → 0.361; ozertuu tuned 0.316 vs 0.320), and Tool 1 is the only way to make
   that attribution honest.

What remains out of scope and why: **no hidden-game score exists before the final
submission** — every "expected gain" in this document is a proxy (paper number,
public LB, or a process metric on the 4 sample games) and is labelled as such; **no local
score on the 4 sample games** either — the local `gga/readers/__init__.py` ships an empty
`READERS` dict, so `episode.json` always has `"score": null`; the only verified GGA score
signals are public-LB submissions and the public ladder dataset. Building a *per-game*
score reader from the DOM would be a fifth tool (and is not a general-purpose one), so it
is not proposed.

---

## 7. Sources (accessed 2026-12-23)

- vLLM batch invariance: https://docs.vllm.ai/en/latest/features/batch_invariance.html ;
  source https://raw.githubusercontent.com/vllm-project/vllm/main/docs/features/batch_invariance.md ;
  env var in `vllm/envs.py`; tracking issue https://github.com/vllm-project/vllm/issues/27433 ;
  PR #60074 https://github.com/vllm-project/vllm/pull/60074 (merged; pin Inductor configs under
  VLLM_BATCH_INVARIANT) and its issue #58899 https://github.com/vllm-project/vllm/issues/58899
  (greedy output changes between restarts); related PRs #75082, #75862, #74065 (closed)
- Detent: arXiv:2611.10611 — https://arxiv.org/abs/2611.10611 ; SamePath: arXiv:2612.11575
- ocrs: https://github.com/robertknight/ocrs (crate 0.14.0, MIT OR Apache-2.0) ;
  rten: https://github.com/robertknight/rten (0.28.0) ; models: https://huggingface.co/robertknight/ocrs
  (CC-BY-SA-4.0); bench crate: `/tmp/opencode/ocrs_bench` (this machine, not in the repo)
- SPIKE: arXiv:2605.18636 ; https://github.com/wencanjiang/SPIKE (MIT, 20★, 2026-05-20) ;
  files read: `agent/cradle/runner/dual_brain.py`, `agent/cradle/memory/sa_kg.py`,
  `agent/cradle/memory/short_term_memory.py`, README
- Tycho: arXiv:2607.28287 ; https://github.com/NIMI-research/Tycho (Apache-2.0, 66★, 2026-11-27)
- EpicStar: arXiv:2608.12626 ; https://github.com/ethanyiwu/EpicStar (MIT)
- Activity Frames: arXiv:2608.05784 ; https://github.com/nossa-y/activity-frames (MIT)
- SIGame: arXiv:2611.24590 ; https://github.com/TabibitoQZP/SIGame
- AutoPILOT: arXiv:2611.28202 ; https://autopilot-harness.github.io
- AutoHarness: arXiv:2603.03329 ; MFM: arXiv:2610.22686 ; VISTA: arXiv:2610.02200 ;
  Realtime-Bench: arXiv:2610.22155 ; TORSI: arXiv:2610.20665 ; Game2Player: arXiv:2611.24154 ;
  MindStudio: arXiv:2606.16070
- Public GGA prior art inspected for novelty: github.com/cyber-winner/generalist-gaming-agent,
  github.com/phucthaiv02/generalist-gaming-agent, github.com/phylipgenty/gga-agent,
  github.com/shawny1b0609/generalist-gaming-agent, github.com/alvaschul/generalist-gaming-agent,
  `notebooks/public/ozertuu_0429/gga-agent-0-429.ipynb`, `notebooks/public/huikang_public_solver/`
- Public ladder and profile data: `/tmp/opencode/vg.zip`
  (`public_agents_board.csv`, `our_submissions.csv`, `sample_games_profile.csv`,
  `latency_budget.csv`), cached from `asteriospanoras/gga-visual-guide-tables`
- Repo files: `docs/competition.md`, `tools/serve_orchestrator.sh`, `kaggle_kernel/agent_code.py`,
  `kaggle_kernel/agent_memory.py`, `kaggle_kernel_fast/agent_memory.py`,
  `kaggle_kernel/perception_fast.py`, `kaggle_kernel/picker_ucb.py`,
  `kaggle_kernel/picker_mcts.py`, `kaggle_kernel/o1/o1_agent.py`, `kaggle_kernel/o1/o1_pickers.py`,
  `rust/gga_fast/`, `experiments/ab_harness.py`, `kaggle_data/gga/scoring.py`,
  `kaggle_data/gga/protocol.py`
