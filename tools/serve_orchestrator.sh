#!/usr/bin/env bash
# serve_orchestrator.sh — sobe o orchestrator O1 (Qwen3.5-35B-A3B GPTQ-Int4) no vLLM.
# Decisão e números: docs/orchestrator_model_selection.md
#
# Uso:
#   tools/serve_orchestrator.sh                    # 35B-A3B GPTQ-Int4 (recomendado)
#   MODEL=Qwen/Qwen3.5-27B-GPTQ-Int4 tools/serve_orchestrator.sh
#   MODEL=cyankiwi/Qwen3.5-9B-AWQ-4bit tools/serve_orchestrator.sh
#   NO_SPEC=1 tools/serve_orchestrator.sh          # sem MTP (fallback)
#   BATCH_INV=1 tools/serve_orchestrator.sh        # batch invariance (docs/tooling_research.md, Tool 1)
#
# Requer vLLM >= 0.17. No Kaggle, os pesos ficam em /kaggle/input (sem internet).
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3.5-35B-A3B-GPTQ-Int4}"
SERVED="${SERVED:-orchestrator}"
PORT="${PORT:-8000}"
MAX_LEN="${MAX_LEN:-16384}"
GPU_UTIL="${GPU_UTIL:-0.85}"          # 0.85 deixa ~14 GB para Chromium/Xvfb/CUDA
MAX_SEQS="${MAX_SEQS:-4}"
MAX_BATCH_TOKENS="${MAX_BATCH_TOKENS:-4096}"
CG_SIZE="${CG_SIZE:-32}"              # batch 1-4; evita o bug num_cache_lines>=batch (vLLM#34571)
ATTN="${ATTN:-FLASHINFER}"
MOE="${MOE:-triton}"
# O run medido usou --quantization moe_wna16 para este MoE GPTQ. Deixe vazio para autodetectar.
QUANT="${QUANT:-moe_wna16}"
WAIT_S="${WAIT_S:-900}"               # 15 min de orçamento de startup na competição

export VLLM_USE_RUST_FRONTEND="${VLLM_USE_RUST_FRONTEND:-1}"

# Batch invariance (beta): output bits independent of batch size/order. Opt-in; default off.
# See docs/tooling_research.md Tool 1. If the server refuses to start, try NO_SPEC=1 first
# or the deterministic backends the vLLM doc uses (ATTN=FLASH_ATTN or ATTN=TRITON_ATTN).
# PR #60074: the env var alone does not survive server restarts (Inductor autotunes the
# q/k-norm+RoPE combo kernel); pin the compile config as well. COMPILE_CFG="" disables it.
if [ "${BATCH_INV:-0}" = "1" ]; then
  export VLLM_BATCH_INVARIANT=1
  if [ -z "${COMPILE_CFG+x}" ]; then
    COMPILE_CFG='{"inductor_compile_config":{"batch_invariant":true,"combo_kernels":true,"benchmark_combo_kernel":false}}'
  fi
fi

ARGS=(
  serve "$MODEL"
  --served-model-name "$SERVED"
  --trust-remote-code
  --tensor-parallel-size 1
  --max-model-len "$MAX_LEN"
  --gpu-memory-utilization "$GPU_UTIL"
  --max-num-seqs "$MAX_SEQS"
  --max-num-batched-tokens "$MAX_BATCH_TOKENS"
  --max-cudagraph-capture-size "$CG_SIZE"
  --attention-backend "$ATTN"
  --moe-backend "$MOE"
  # Sem isto o Qwen3.5 pensa por padrão e o JSON de 256 tokens nunca fecha. Ver §9.1 do doc.
  --default-chat-template-kwargs '{"enable_thinking": false}'
  --reasoning-parser qwen3
  --limit-mm-per-prompt '{"image":1}'
  # stock longest_edge = 16777216 (~224k tokens de visão); 262144 = ~256 tokens
  --mm-processor-kwargs '{"size":{"shortest_edge":65536,"longest_edge":262144}}'
  --enable-prefix-caching
  --port "$PORT"
)

[ -n "$QUANT" ] && ARGS+=(--quantization "$QUANT")
# PR #60074: batch invariance that survives restarts (only when BATCH_INV=1). Remove the key
# if the installed vLLM version rejects unknown fields in --compilation-config.
[ -n "$COMPILE_CFG" ] && ARGS+=(--compilation-config "$COMPILE_CFG")

# MTP: +58% no 9B na mesma GPU; para o 35B-A3B não há medição direta (validar).
if [ "${NO_SPEC:-0}" != "1" ]; then
  ARGS+=(--speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":2}')
fi

echo "[serve_orchestrator] $MODEL -> :$PORT  (max_len=$MAX_LEN util=$GPU_UTIL cg=$CG_SIZE spec=${NO_SPEC:-0} batch_inv=${BATCH_INV:-0})"
vllm "${ARGS[@]}" &
VLLM_PID=$!

# espera /v1/models, como o notebook da submissão faz
for ((i = 0; i < WAIT_S / 2; i++)); do
  if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "[serve_orchestrator] ready em ${i}x2 s"
    wait "$VLLM_PID"
    exit 0
  fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "[serve_orchestrator] vllm morreu antes de subir; veja o log acima" >&2
    exit 1
  fi
  sleep 2
done

echo "[serve_orchestrator] ainda não pronto após ${WAIT_S}s; continuando (o agente cai no default_options)" >&2
wait "$VLLM_PID"
