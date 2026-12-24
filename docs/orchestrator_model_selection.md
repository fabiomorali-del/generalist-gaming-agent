# Orchestrator model selection — Qwen3.5 9B vs 27B vs 35B-A3B on 96 GB

Decision record for the O1 slow tier (`kaggle_kernel/o1/orchestrator_llm.py`).
Hardware assumed: **1× NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB** (the
competition GPU, `docs/rules_summary.md`). Served with **vLLM ≥ 0.17** (first
release with Qwen3.5 hybrid-attention support).

Tags used below: **[M]** measured on this exact GPU model by a public benchmark;
**[D]** derived from a published model config; **[I]** inferred by me from [M]+[D]
with the arithmetic shown, so it can be checked.

---

## 1. Recommendation

**Serve `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` (4-bit, official Qwen checkpoint) with vLLM,
MTP speculative decoding on, thinking off, JSON-schema constrained output.**

It is the only one of the three that is simultaneously:

- **fast enough at batch 1** — 117 tok/s decode measured on this GPU *without*
  speculative decoding, so a 150-token plan lands in ~1.4 s and meets the 2 s
  target with margin;
- **within noise of the 27B on the agentic axes** that matter here (MMLU-Pro,
  GPQA, MMMU-Pro, ScreenSpot) and *better* on TAU2-Bench and AndroidWorld;
- **small enough to be boring** — 24.4 GB of weights and 20 KiB/token of KV, i.e.
  ~30 GB of a 96 GB card, so startup cannot OOM and there is room for CUDA
  graphs, a 32K context and Chromium's own allocations.

### Decision rule (when to switch)

| If this happens | Switch to |
|---|---|
| Plans still miss the budget (p95 > 2 s) after MTP + frame downscale | `Qwen/Qwen3.5-9B` 4-bit — ~1.2 s plans, 9.1 GB |
| The 2 s budget is renegotiated to ~3 s (see §7: it costs nothing) | `Qwen/Qwen3.5-27B-GPTQ-Int4` — +0.8 MMLU-Pro, +6.3 IFBench |
| Startup budget is the binding constraint, not latency | `Qwen/Qwen3.5-9B` — smallest load |

---

## 2. What the orchestrator actually has to do

Read from `kaggle_kernel/o1/orchestrator_llm.py` and `o1_agent.py`:

- **Called rarely.** `REFRESH_S = 25` game seconds, `MIN_GAP_S = 4`, or earlier on a
  screen change / stall. Roughly **1 request per 10–25 s per game**, ~24–60 per
  10-minute episode.
- **Never on the critical path.** `step()` submits the request to a
  `ThreadPoolExecutor(1)` and keeps playing the previous plan. A slow answer costs
  freshness, not frames.
- **One image + a short text brief in, one small JSON out.** The prompt is the game
  `description` + `controls` (260–691 chars across the 4 sample games, median 551)
  plus accumulated screen notes (capped at `NOTES_CHARS = 600`), and the image.
- **Output is capped at `max_tokens: 256`** and must parse as
  `{"goal":str,"screen":str,"options":[str,...]}` with 5–12 grammar lines;
  `MAX_OPTIONS = 16` afterwards. **~100–160 tokens of real output.**
- **Any failure silently degrades** to `default_options(controls)` — a regex over the
  controls text. So a broken model is worse than no model: it burns VRAM and
  produces nothing, invisibly.

So the requirements are: *small output, image in, strict JSON out, ~1–2 s, and
never the reason a game stalls.* Throughput at batch > 1 is irrelevant; **decode
latency at batch 1 is the whole game.**

---

## 3. The three candidates

| | Qwen3.5-9B | Qwen3.5-27B | Qwen3.5-35B-A3B |
|---|---|---|---|
| Architecture | dense, hybrid GDN+GQA | dense, hybrid GDN+GQA | **MoE** 256 experts, 3.45B active |
| Layers (full-attn / linear) | 32 (8 / 24) **[D]** | 64 (16 / 48) **[D]** | 40 (10 / 30) **[D]** |
| hidden / heads / KV heads | 4096 / 16 / 4 **[D]** | 5120 / 24 / 4 **[D]** | 2048 / 16 / 2 **[D]** |
| KV cache per token | 32 KiB **[D]** | 64 KiB **[D]** | **20 KiB [D]** |
| 4-bit weights on disk | 9.1 GB (AWQ) **[M]** | 30.2 GB (GPTQ) **[M]** | 24.4 GB (GPTQ) **[M]** |
| Official Qwen 4-bit? | no — community only | yes | yes |
| vLLM ≥ 0.17 support | yes | yes | yes |

KV per token, derived: `full_attention_layers × kv_heads × head_dim × 2 (K,V) × 2 B`.
9B: `8×4×256×2×2 = 32 KiB`; 27B: `16×4×256×2×2 = 64 KiB`; 35B: `10×2×256×2×2 = 20 KiB`.
These agree with the published per-token figures (32.8 / 65.5 / 20.5 KB), which is a
useful cross-check on the configs.

Note the counter-intuitive result: **the 35B MoE is the *smallest* KV cache of the
three**, because it only has 2 KV heads and 10 full-attention layers.

---

## 4. Memory budget on 96 GB

Weights + KV at a 16K context, one sequence, plus a working allowance:

| | 9B 4-bit | 27B GPTQ-Int4 | 35B-A3B GPTQ-Int4 |
|---|---|---|---|
| weights | 9.1 | 30.2 | 24.4 |
| KV @16K, 1 seq | 0.5 | 1.0 | 0.3 |
| DeltaNet state, 1 seq | ~0.1 | ~0.15 | ~0.06 |
| vision encoder (f16) | 0.2 | 0.2 | 0.2 |
| CUDA graphs + activations + fragmentation | ~4 | ~6 | ~5 |
| **total** | **~14 GB** | **~38 GB** | **~30 GB** |

All three fit. **Memory is not the discriminator** — this is worth stating plainly so
nobody optimises it. Even the 27B at BF16 (55.6 GB) fits, and `Qwen3.5-122B-A10B-GPTQ-Int4`
(78.9 GB) fits on paper; it is only rejected because 78.9 GB + KV + graphs on a 96 GB
card with a hard 15-minute startup and no second attempt is an avoidable gamble.

Practical consequence: run at `--gpu-memory-utilization 0.85`, **not** 0.92. Leave
~14 GB unclaimed so the Chromium/Xvfb side and the CUDA context cannot push vLLM into
an OOM mid-episode.

---

## 5. Latency

Measured, same GPU, vLLM 0.30.1, batch 1, 8K context **[M]** (LocalMaxxing matrix runs,
Oct 2026):

| | 9B (BF16) | 27B GPTQ-Int4 | 35B-A3B GPTQ-Int4 |
|---|---|---|---|
| decode, 1 request | 131 tok/s | 75.3 tok/s | **117.6 tok/s** |
| time per token | 7.6 ms | 13.3 ms | **8.5 ms** |
| prefill, 8K prompt | ~20.6K tok/s | 6,145 tok/s | 13.2K tok/s |
| TTFT (warm cache) | 58 ms | 188 ms | 136 ms |
| speculative decoding in that run | MTP n=2 | MTP n=2 | **none** |
| MTP headroom | +58% observed (83→131) | already included | **not yet applied** |

A plan of 150 output tokens with a 250-token image and a ~400-token prompt:

```
9B   : 150×7.6 ms + 400/20.6K + 0.06 s ≈ 1.2 s
27B  : 150×13.3 ms + 400/6.1K  + 0.19 s ≈ 2.2 s   ← misses a 2 s budget
35B  : 150×8.5 ms + 400/13.2K + 0.14 s ≈ 1.4 s   ← 0.6 s of margin
```

**[I]** arithmetic on [M] numbers. The 35B figure is a *floor*: that run used no
speculative decoding, and MTP is worth ~30–50% on this family, so ~1.0–1.1 s is
plausible once `--speculative-config` is on. Validate before trusting the optimistic end.

**The 27B is the only candidate that cannot meet the stated 2 s budget**, and it misses
it for a structural reason: 64 dense layers at 13.3 ms/token. No flag fixes that.

---

## 6. Quality on the axes that matter

Qwen's own model cards, same generation, same eval harness **[M]** (published):

| Benchmark | 9B | 27B | 35B-A3B | what it proxies here |
|---|---|---|---|---|
| MMLU-Pro | 82.5 | **86.1** | 85.3 | general reasoning about a novel game |
| GPQA Diamond | 81.7 | **85.5** | 84.2 | reasoning under unfamiliar rules |
| SuperGPQA | 58.2 | **65.6** | 63.4 | |
| IFBench | 64.5 | **76.5** | 70.2 | obeying "5–12 lines, each one of these 6 forms" |
| MultiChallenge | 54.5 | **60.8** | 60.0 | |
| TAU2-Bench | 79.1 | 79.0 | **81.2** | agentic tool choice |
| BFCL-V4 | 66.1 | **68.5** | 67.3 | function/argument selection |
| MMMU-Pro (vision) | 70.1 | 75.0 | **75.1** | reading a game screen |
| ScreenSpot Pro | 65.2 | **70.3** | 68.6 | GUI grounding — closest public proxy |
| OCRBench | 89.2 | 89.4 | **91.0** | HUD/menu text |
| AndroidWorld | 57.8 | 64.2 | **71.1** | acting on a screen over time |

Reading:

- **9B is a real step down** on every axis that matters, and it is the wrong place to
  save 16 GB we do not need. Keep it as the latency fallback, not the default.
- **27B vs 35B-A3B is a 0.5–1.5 point gap** on most rows — inside run-to-run noise for a
  32-game mean. The two places they separate: **IFBench (−6.3 for the 35B)** and
  **TAU2/AndroidWorld (+2.2 / +6.9 for the 35B)**.
- IFBench is the one that could bite: our prompt is a list of hard formatting
  constraints, and that is exactly what IFBench measures. **This is neutralised by
  constrained decoding** — a JSON schema on `options` with `minItems: 5, maxItems: 12`
  and a `pattern` for the grammar line makes the format non-negotiable, which converts
  an instruction-following problem into a decoding problem. That is the single highest
  -value change available and it applies to all three models.
- The 35B's agentic/vision edge (AndroidWorld, TAU2, MMMU-Pro, OCRBench) is closer to
  what "read the screen, pick an input" actually is than MMLU-Pro is.

---

## 7. The 2 s budget is not actually binding — say so out loud

`step()` never waits for the orchestrator (§2). A 2.2 s plan from the 27B costs *zero*
frames; it only means the plan is refreshed slightly later, and `REFRESH_S = 25` sets
the real ceiling. Under that reading the 27B's IFBench advantage is free.

I still recommend the 35B, because:

1. the brief's constraint is 2 s and I should not quietly relax a stated requirement;
2. the 35B's advantages are on the *agentic* axes, which is the task;
3. a faster answer also makes the `CHANGE_DISTANCE` / `STALL_STEPS` triggers (§2) fire
   usefully — a plan that arrives 1 s after a screen change is a different tool from one
   that arrives 2.5 s after;
4. it costs 8 GB of headroom we were not using.

**If the team decides the budget is 3 s, switch to the 27B.** The measurement that
should decide it is not a benchmark: it is *plans accepted per episode* and *score* on
the 4 sample games. Run both, one A/B, and let the score pick. That experiment is worth
more than any table above.

---

## 8. vLLM configuration (35B-A3B, GPTQ-Int4, 96 GB)

`tools/serve_orchestrator.sh` wraps this; the command is:

```bash
export VLLM_USE_RUST_FRONTEND=1          # official recipe frontend
vllm serve Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 \
  --served-model-name orchestrator \
  --trust-remote-code \
  --tensor-parallel-size 1 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.85 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 4096 \
  --max-cudagraph-capture-size 32 \
  --attention-backend FLASHINFER \
  --moe-backend triton \
  --quantization moe_wna16 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image":1}' \
  --mm-processor-kwargs '{"size":{"shortest_edge":65536,"longest_edge":262144}}' \
  --speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":2}' \
  --enable-prefix-caching \
  --port 8000
```

Why each flag, and what to cut if it fails:

| flag | why |
|---|---|
| `--max-model-len 16384` | we send <1K tokens of prompt; 16K is 4× headroom and keeps the KV tiny. **Do not copy the 262144 from the public benchmarks** — it only costs startup time and KV. |
| `--gpu-memory-utilization 0.85` | leaves ~14 GB for Chromium/Xvfb/CUDA context so a mid-episode OOM cannot happen. |
| `--max-num-seqs 4` | one game at a time, but a retry can overlap the previous request. |
| `--max-cudagraph-capture-size 32` | batch 1–4 only. Also **dodges the known `assert num_cache_lines >= batch` bug** (vLLM#34571) that hits Qwen3.5 when the default 512 is captured, and cuts graph-capture time out of the 15-minute startup budget. |
| `--attention-backend FLASHINFER` | what the measured 117 tok/s run used on this GPU. |
| `--moe-backend triton` + `--quantization moe_wna16` | the pairing the measured run used for this GPTQ MoE checkpoint. If vLLM auto-detects `gptq` correctly on your version, `--quantization` can be dropped; keep `moe-backend` explicit. |
| `--default-chat-template-kwargs '{"enable_thinking": false}'` | **the most important flag.** See §9 — without it this model returns nothing usable. |
| `--reasoning-parser qwen3` | strips ` thinking…</think>` if any leaks through anyway. |
| `--limit-mm-per-prompt '{"image":1}'` | one frame per request; bounds vision memory. |
| `--mm-processor-kwargs …longest_edge 262144` | caps the image at ~256 vision tokens. The stock `longest_edge` is 16777216 (≈224k tokens) — a full 1600×1000 frame is 1,562 tokens, which we do not need. |
| `--speculative-config …mtp n=2` | the measured 35B run had **no** speculative decoding; MTP was worth +58% on the 9B in the same matrix. Expect ~150 tok/s. **Validate — this is the one flag with no direct measurement for the MoE.** |
| `--enable-prefix-caching` | the system prompt and game brief repeat every request; prefix caching turns them into a cache hit. Marked experimental for the Mamba/DeltaNet state (align mode) — if it misbehaves, drop it, it is a bonus. |

### Fallbacks, in order

1. Drop `--speculative-config` → back to the measured 117 tok/s.
2. Drop `--enable-prefix-caching`.
3. `--quantization` unset (let vLLM detect).
4. `--max-model-len 8192`.
5. Switch checkpoint to `Qwen/Qwen3.5-9B` with `cyankiwi/Qwen3.5-9B-AWQ-4bit`
   (9.1 GB) — AWQ, not GPTQ: **Qwen published no GPTQ-Int4 for the 9B** (that repo
   does not exist). `RedHatAI/Qwen3.5-9B-quantized.w4a16` (11.4 GB) is the alternative.

Startup: 24.4 GB of safetensors off `/kaggle/input` + graph capture at 32 — comfortably
inside the 15-minute budget, and the notebook already waits on `/v1/models` in a loop.

---

## 9. Three client-side fixes this evaluation found (higher value than the model choice)

**9.1 — Thinking mode is silently eating the entire answer. [blocking]**

`orchestrator_llm.py` sends `"reasoning_effort": "none"`. That is an OpenAI
Responses-API field; **vLLM ignores it.** Qwen3.5 **thinks by default**, and the request
caps `max_tokens: 256`. A thinking trace is 300–800 tokens, so the JSON never
completes, `json.loads` throws, the exception is caught, and `Plan(source="default")` is
returned — a regex over the controls text. Nothing in the trace says the model was
ignored; it looks exactly like "the model is not very good."

Fix, both ends:

```python
# orchestrator_llm.py — request body
"chat_template_kwargs": {"enable_thinking": False},   # replaces "reasoning_effort"
"max_tokens": 384,
"response_format": {"type": "json_schema", "json_schema": PLAN_SCHEMA},
```

plus the server-side `--default-chat-template-kwargs` in §8, so a request that forgets
the field still behaves.

**9.2 — Constrain the JSON with a schema, not with prose.**

The prompt currently asks for JSON in words and hopes. Give vLLM the schema
(`--structured-outputs-config '{"backend":"xgrammar"}'` is on by default) and the format
becomes a decoding constraint:

```python
PLAN_SCHEMA = {
    "type": "object",
    "required": ["goal", "screen", "options"],
    "properties": {
        "goal":   {"type": "string", "maxLength": 120},
        "screen": {"type": "string", "maxLength": 120},
        "phase":  {"enum": ["menu", "playing", "gameover"]},
        "options": {"type": "array", "minItems": 5, "maxItems": 10,
                    "items": {"type": "string", "maxLength": 48}},
    },
}
```

This is what buys back the 35B's IFBench deficit (§6), and it caps the output length so
the 1.4 s estimate holds instead of drifting.

**9.3 — Downscale the frame before base64.**

The full 1600×1000 JPEG is 1,562 vision tokens (32×32 px per token). The orchestrator
only needs to read a menu, a HUD and blob positions. 640×400 = 250 tokens, ~6× less
prefill and a smaller request body:

```python
from PIL import Image
import io, base64
img = Image.open(io.BytesIO(jpeg))
img.thumbnail((640, 400), Image.BILINEAR)
buf = io.BytesIO(); img.save(buf, "JPEG", quality=80)
b64 = base64.b64encode(buf.getvalue()).decode("ascii")
```

`o1_perception.Scene` already works at 96×60 cells for the fast tier, so nothing
downstream needs the full frame.

Together 9.1–9.3 are worth more than 9B-vs-27B-vs-35B. **Validate them first** — if the
current submission is returning `source="default"` on every request, the model choice is
moot.

---

## 10. Validation plan (what to measure before trusting any of this)

1. **Is the model being used at all?** Run one sample game with `O1_TRACE` set and grep
   the trace for `"source":"llm"`. If it is all `"default"`, stop and fix §9.1.
2. **Plan latency**, from the trace's `latency_s` on `event=plan` — p50/p95, per model.
   Target p95 < 2 s. This is the number that decides 35B vs 9B.
3. **Plans accepted per episode** — `event=plan` count where `rejected` is empty and
   `source="llm"`.
4. **Score**, paired A/B on the 4 sample games (`experiments/ab_harness.py`), 3 reps,
   same seed (`GGA_SEED=0`). Compare 35B vs 27B only after 1–3 are green.
5. **VRAM headroom** during a full episode: `nvidia-smi` peak while Chromium runs. If
   peak > 90 GB, drop `--gpu-memory-utilization` to 0.80.

---

## 11. Sources

- Qwen3.5-35B-A3B model card (benchmarks, architecture, MTP, thinking-mode switch):
  https://huggingface.co/Qwen/Qwen3.5-35B-A3B
- Qwen3.5-9B model card: https://huggingface.co/Qwen/Qwen3.5-9B
- vLLM serving recipe, Qwen3.5-27B / 35B-A3B / 9B (flags, known issues, int4 checkpoint):
  https://recipes.vllm.ai/Qwen/Qwen3.5-27B , https://recipes.vllm.ai/Qwen/Qwen3.5-35B-A3B
- Measured speed matrices on **RTX PRO 6000 Blackwell Server Edition 96 GB**, vLLM 0.30.1
  (Oct 2026): `Qwen3.5-35B-A3B-GPTQ-Int4`, `Qwen3.5-27B-GPTQ-Int4`, `Qwen3.5-9B` —
  https://localmaxxing.com/en/inference-benchmarks/cmvq8op7i0txpng01g3xsi3mn ,
  .../cmvq8lmv90tfvng01tc7nyynq , .../cmvq99l2c0x3ong011l12hh2s
- INT4 vs FP8 vs BF16 at batch 1 on the same GPU (why 4-bit wins on decode):
  https://kaitchup.substack.com/p/qwen35-27b-latency-and-throughput
- Per-token KV figures cross-check: https://llmanatomy.com/family/qwen3.5
- Checkpoint sizes verified from the HF API (`safetensors` blob sum):
  35B-A3B-GPTQ-Int4 24.42 GB · 27B-GPTQ-Int4 30.24 GB · 9B-AWQ-4bit 9.07 GB.
