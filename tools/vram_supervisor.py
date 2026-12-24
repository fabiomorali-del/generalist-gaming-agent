#!/usr/bin/env python3
"""vram_supervisor.py — decide se um modelo CABE na VRAM antes de carregá-lo.

Motivo: o Ollama carrega o modelo sem checar espaço e o processo morre com
`signal: killed` quando o treino já ocupa a placa. Nenhuma mensagem útil, o
cliente só vê "terminated". Este supervisor calcula o requisito REAL
(pesos + KV cache com GQA + margem) e decide: carregar, aguardar ou CPU.

  python vram_supervisor.py status                  # quadro atual
  python vram_supervisor.py check llama3.2:3b --ctx 4096
  python vram_supervisor.py wait  llama3.2:3b --ctx 4096 --timeout 3000
  python vram_supervisor.py guard --models llama3.2:3b,gemma3:4b   # monitor

Exit codes: 0 = cabe | 1 = não cabe | 2 = aguardou e caberia | 3 = erro

100% local, somente leitura (nvidia-smi + Ollama /api/show). Não altera nada.
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request

OLLAMA = "http://127.0.0.1:11434"
# margem de segurança: overhead de contexto CUDA, buffers, fragmentação
SAFETY_PCT = 0.12


# ------------------------------------------------------------------ GPU state
def gpu_state():
    """Lê VRAM livre/total em MiB e processos que usam a GPU."""
    q = ("memory.used,memory.total,utilization.gpu,temperature.gpu")
    r = subprocess.run(["nvidia-smi", f"--query-gpu={q}",
                        "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=15)
    if r.returncode != 0:
        return None
    p = [x.strip() for x in r.stdout.strip().split(",")]
    used, total = float(p[0]), float(p[1])

    procs = []
    r2 = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                         "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=15)
    if r2.returncode == 0:
        for line in r2.stdout.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3:
                procs.append({"pid": parts[0], "name": parts[1],
                              "mib": float(parts[2])})
    return {"used_mib": used, "total_mib": total, "free_mib": total - used,
            "util": p[2], "temp": p[3], "procs": procs}


# ---------------------------------------------------------------- model facts
def model_info(name):
    """Pega metadados do GGUF via Ollama: tamanho em disco + params de atenção."""
    req = urllib.request.Request(OLLAMA + "/api/show",
                                 data=json.dumps({"model": name}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.load(r)
    mi = d.get("model_info", {})
    # chaves variam por família (llama.*, qwen3.*, gemma3.*) -> busca por sufixo
    def find(suffix, default=None):
        for k, v in mi.items():
            if k.endswith(suffix):
                return v
        return default

    # tamanho real do arquivo de pesos
    size_bytes = None
    for m in _tags():
        if m.get("name") == name or m.get("model") == name:
            size_bytes = m.get("size")
            break

    return {
        "name": name,
        "weights_mib": (size_bytes / 1024 / 1024) if size_bytes else None,
        "blocks": find("block_count"),
        "heads": find("attention.head_count"),
        "heads_kv": find("attention.head_count_kv"),
        "k_len": find("attention.key_length"),
        "v_len": find("attention.value_length"),
        "embed": find("embedding_length"),
        "ctx_max": find("context_length"),
        "quant": d.get("details", {}).get("quantization_level"),
    }


_tags_cache = {"t": 0, "v": []}


def _tags():
    now = time.time()
    if now - _tags_cache["t"] < 5 and _tags_cache["v"]:
        return _tags_cache["v"]
    try:
        with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=20) as r:
            v = json.load(r).get("models", [])
    except Exception:
        v = []
    _tags_cache.update(t=now, v=v)
    return v


def kv_cache_mib(info, ctx, bytes_per_elem=2):
    """KV cache real, respeitando GQA (heads_kv < heads).

    Por token: blocos * heads_kv * (k_len + v_len) * bytes
    `(k_len + v_len)` já cobre K E V — NÃO multiplicar por 2 de novo.
    (Validado contra o llama.cpp: llama3.2:3b @4k = 112 KiB/token = 448 MiB.)"""
    blocks = info.get("blocks")
    heads_kv = info.get("heads_kv") or info.get("heads")
    k_len = info.get("k_len") or (info.get("embed", 0) // max(info.get("heads") or 1, 1))
    v_len = info.get("v_len") or k_len
    if not blocks or not heads_kv or not k_len:
        return None
    per_token = blocks * heads_kv * (k_len + v_len) * bytes_per_elem
    return per_token * ctx / 1024 / 1024


def estimate(info, ctx):
    """Devolve dict com pesos, kv e total necessário (MiB)."""
    w = info.get("weights_mib")
    kv = kv_cache_mib(info, ctx)
    if w is None or kv is None:
        return None
    subtotal = w + kv
    total = subtotal * (1 + SAFETY_PCT)
    return {"weights_mib": round(w), "kv_mib": round(kv),
            "overhead_mib": round(total - subtotal),
            "need_mib": round(total)}


# ------------------------------------------------------------------- verdicts
def verdict(info, ctx, state):
    est = estimate(info, ctx)
    if est is None:
        return {"ok": None, "reason": "metadados incompletos para estimar KV cache", "est": None}
    free = state["free_mib"]
    ok = est["need_mib"] <= free
    if ok:
        reason = f"cabe: precisa {est['need_mib']} MiB, livres {free:.0f} MiB"
    else:
        falta = est["need_mib"] - free
        reason = f"NAO cabe: precisa {est['need_mib']} MiB, livres {free:.0f} MiB (faltam {falta:.0f} MiB)"
    return {"ok": ok, "reason": reason, "est": est, "free_mib": free}


def max_ctx(info, state):
    """Maior contexto que ainda cabe na VRAM livre atual."""
    w = info.get("weights_mib")
    blocks = info.get("blocks")
    heads_kv = info.get("heads_kv") or info.get("heads")
    k_len = info.get("k_len") or 128
    v_len = info.get("v_len") or k_len
    if not (w and blocks and heads_kv):
        return None
    per_token = blocks * heads_kv * (k_len + v_len) * 2 / 1024 / 1024
    budget = state["free_mib"] / (1 + SAFETY_PCT) - w
    if budget <= 0:
        return 0
    return int(budget / per_token)


# ---------------------------------------------------------------------- verbs
def cmd_status(a):
    st = gpu_state()
    if not st:
        print("ERRO: nvidia-smi nao respondeu")
        return 3
    print(f"GPU: {st['used_mib']:.0f}/{st['total_mib']:.0f} MiB usados "
          f"({st['free_mib']:.0f} livres), util {st['util']}%, {st['temp']}C")
    if st["procs"]:
        print("\nprocessos na GPU:")
        for p in st["procs"]:
            print(f"  pid {p['pid']:>7}  {p['mib']:>7.0f} MiB  {p['name']}")
    else:
        print("\nnenhum processo de computacao na GPU")
    print("\nmodelos locais (necessidade @ ctx=4096 / contexto maximo):")
    for m in _tags():
        name = m.get("name")
        try:
            info = model_info(name)
            v = verdict(info, 4096, st)
            mc = max_ctx(info, st)
            need = v["est"]["need_mib"] if v["est"] else "?"
            print(f"  {name:24} {need:>6} MiB @4k   ctx_max~{mc if mc is not None else '?'}")
        except Exception as e:
            print(f"  {name:24} erro: {e}")
    return 0


def cmd_check(a):
    st = gpu_state()
    if not st:
        print("ERRO: nvidia-smi nao respondeu")
        return 3
    info = model_info(a.model)
    v = verdict(info, a.ctx, st)
    est = v["est"] or {}
    print(f"modelo : {a.model} ({info.get('quant')})")
    print(f"pesos  : {est.get('weights_mib')} MiB")
    print(f"kv     : {est.get('kv_mib')} MiB @ ctx={a.ctx} "
          f"(GQA {info.get('heads')}/{info.get('heads_kv')} heads)")
    print(f"overhead: {est.get('overhead_mib')} MiB (margem {int(SAFETY_PCT*100)}%)")
    print(f"total  : {est.get('need_mib')} MiB")
    print(f"livre  : {v.get('free_mib', 0):.0f} MiB")
    print()
    print(("OK   " if v["ok"] else "BLOQUEADO ") + v["reason"])
    mc = max_ctx(info, st)
    if mc is not None:
        print(f"contexto maximo que cabe agora: {mc} tokens")
    return 0 if v["ok"] else 1


def cmd_wait(a):
    """Espera a VRAM liberar (ex.: fim do treino) antes de liberar o load."""
    t0 = time.time()
    last = ""
    while time.time() - t0 < a.timeout:
        st = gpu_state()
        if not st:
            time.sleep(a.interval)
            continue
        info = model_info(a.model)
        v = verdict(info, a.ctx, st)
        if v["ok"]:
            print(f"[{time.strftime('%H:%M:%S')}] LIBERADO — {v['reason']}")
            return 2
        msg = v["reason"]
        if msg != last:
            print(f"[{time.strftime('%H:%M:%S')}] aguardando — {msg}")
            last = msg
        time.sleep(a.interval)
    print(f"timeout de {a.timeout}s: VRAM nao liberou")
    return 1


def cmd_guard(a):
    """Monitor: avisa quando um modelo NAO caberia (evita o 'signal: killed')."""
    print(f"guard ativo (intervalo {a.interval}s). Ctrl+C para sair.")
    prev = {}
    try:
        while True:
            st = gpu_state()
            if st:
                for name in a.models.split(","):
                    name = name.strip()
                    if not name:
                        continue
                    try:
                        info = model_info(name)
                        v = verdict(info, a.ctx, st)
                        state = "OK" if v["ok"] else "BLOQUEADO"
                        if prev.get(name) != state:
                            print(f"[{time.strftime('%H:%M:%S')}] {name}: {state} — {v['reason']}")
                            prev[name] = state
                    except Exception as e:
                        print(f"[{time.strftime('%H:%M:%S')}] {name}: erro {e}")
            time.sleep(a.interval)
    except KeyboardInterrupt:
        print("\nguard encerrado")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("status", help="quadro da GPU e dos modelos")
    s.set_defaults(fn=cmd_status)

    for nm, fn in (("check", cmd_check), ("wait", cmd_wait)):
        p = sub.add_parser(nm)
        p.add_argument("model")
        p.add_argument("--ctx", type=int, default=4096)
        if nm == "wait":
            p.add_argument("--timeout", type=int, default=3600)
            p.add_argument("--interval", type=int, default=20)
        p.set_defaults(fn=fn)

    g = sub.add_parser("guard", help="monitora se os modelos caberiam")
    g.add_argument("--models", default="llama3.2:3b")
    g.add_argument("--ctx", type=int, default=4096)
    g.add_argument("--interval", type=int, default=30)
    g.set_defaults(fn=cmd_guard)

    a = ap.parse_args()
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
