#!/usr/bin/env python3
"""serve.py — serve o D1 (Qwen2.5-3B-Instruct + adapter LoRA) como API
OpenAI-compatível em localhost, para plugar no Hermes como provider.

  .venv/bin/python serve.py                  # carrega adapter real (GPU)
  .venv/bin/python serve.py --stub           # sem GPU: responde canário (testa o HTTP)
  .venv/bin/python serve.py --port 8090 --adapter ./d1-adapter

Endpoints:
  GET  /health                 -> {status, mode, adapter, model}
  GET  /v1/models              -> lista de modelos (formato OpenAI)
  POST /v1/chat/completions    -> formato OpenAI (stream=false)
  POST /v1/completions         -> prompt cru (para clientes legados)

100% local, zero custo. Fala somente em 127.0.0.1 por padrão.
"""
import argparse, json, os, time, uuid

BASE_MODEL = os.environ.get("VAGALUME_BASE_MODEL", "Qwen/Qwen2.5-3B-Instruct")
SERVED_NAME = os.environ.get("VAGALUME_MODEL_NAME", "vagalume-d1")

STATE = {"mode": "stub", "adapter": None, "model": None, "tok": None}


# ---------------------------------------------------------------- carga real
def load(model_path, adapter_path):
    """Carrega base NF4 + adapter LoRA. Importa torch só aqui (stub não precisa)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path, quantization_config=bnb, device_map={"": 0})
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    STATE.update(mode="live", adapter=adapter_path, model=model, tok=tok)
    return model, tok


def generate_live(messages, max_new_tokens, temperature):
    import torch
    tok, model = STATE["tok"], STATE["model"]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok([prompt], return_tensors="pt", add_special_tokens=False).to(model.device)
    gen_kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.eos_token_id)
    if temperature and temperature > 0:
        gen_kw.update(do_sample=True, temperature=temperature, top_p=0.95)
    else:
        gen_kw.update(do_sample=False)
    with torch.no_grad():
        out = model.generate(**enc, **gen_kw)
    new_tokens = out[0][enc.input_ids.shape[1]:]
    text = tok.decode(new_tokens, skip_special_tokens=True)
    return text, int(new_tokens.shape[0])


def generate_stub(messages, max_new_tokens, temperature):
    """Modo sem GPU: devolve JSON canário — serve para validar o HTTP shim."""
    last = messages[-1]["content"] if messages else ""
    txt = json.dumps({"decision": "act", "confidence": 80,
                      "reason": f"stub: recebi {len(last)} chars"}, ensure_ascii=False)
    return txt, len(txt.split())


# ------------------------------------------------------------------- FastAPI
def build_app():
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    from typing import List, Optional

    class Message(BaseModel):
        role: str
        content: str

    class ChatReq(BaseModel):
        model: Optional[str] = None
        messages: List[Message]
        max_tokens: Optional[int] = 256
        temperature: Optional[float] = 0.0
        stream: Optional[bool] = False

    class CompReq(BaseModel):
        model: Optional[str] = None
        prompt: str
        max_tokens: Optional[int] = 256
        temperature: Optional[float] = 0.0
        stream: Optional[bool] = False

    app = FastAPI(title="Vaga-lume D1", version="1.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "mode": STATE["mode"],
                "adapter": STATE["adapter"], "model": SERVED_NAME}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{
            "id": SERVED_NAME, "object": "model", "created": int(time.time()),
            "owned_by": "vagalume-local"}]}

    @app.post("/v1/chat/completions")
    def chat(req: ChatReq):
        t0 = time.time()
        msgs = [{"role": m.role, "content": m.content} for m in req.messages]
        gen = generate_live if STATE["mode"] == "live" else generate_stub
        text, ntok = gen(msgs, req.max_tokens or 256, req.temperature or 0.0)
        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if req.stream:
            from fastapi.responses import StreamingResponse

            def sse():
                # chunk inicial: role
                head = {"id": cid, "object": "chat.completion.chunk", "created": created,
                        "model": SERVED_NAME,
                        "choices": [{"index": 0, "delta": {"role": "assistant"},
                                     "finish_reason": None}]}
                yield f"data: {json.dumps(head, ensure_ascii=False)}\n\n"
                # conteúdo em pedaços (streaming "de verdade" por palavra)
                step = 24
                for i in range(0, len(text), step):
                    piece = {"id": cid, "object": "chat.completion.chunk",
                             "created": created, "model": SERVED_NAME,
                             "choices": [{"index": 0, "delta": {"content": text[i:i + step]},
                                          "finish_reason": None}]}
                    yield f"data: {json.dumps(piece, ensure_ascii=False)}\n\n"
                tail = {"id": cid, "object": "chat.completion.chunk", "created": created,
                        "model": SERVED_NAME,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"completion_tokens": ntok, "total_tokens": ntok}}
                yield f"data: {json.dumps(tail, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream")

        return {
            "id": cid,
            "object": "chat.completion", "created": created,
            "model": SERVED_NAME,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": None, "completion_tokens": ntok,
                      "total_tokens": ntok},
            "vagalume": {"mode": STATE["mode"], "secs": round(time.time() - t0, 2)},
        }

    @app.post("/v1/completions")
    def completions(req: CompReq):
        msgs = [{"role": "user", "content": req.prompt}]
        gen = generate_live if STATE["mode"] == "live" else generate_stub
        text, ntok = gen(msgs, req.max_tokens or 256, req.temperature or 0.0)
        return {"id": f"cmpl-{uuid.uuid4().hex[:12]}", "object": "text_completion",
                "created": int(time.time()), "model": SERVED_NAME,
                "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
                "usage": {"completion_tokens": ntok, "total_tokens": ntok}}

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--base", default=BASE_MODEL)
    ap.add_argument("--adapter", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "d1-adapter"))
    ap.add_argument("--stub", action="store_true", help="não carrega modelo (testa só o HTTP)")
    a = ap.parse_args()

    if not a.stub:
        if not os.path.isdir(a.adapter):
            raise SystemExit(f"adapter não encontrado: {a.adapter} (use --stub para testar)")
        print(f"carregando {a.base} + adapter {a.adapter} ...", flush=True)
        load(a.base, a.adapter)
    else:
        STATE["mode"] = "stub"

    import uvicorn
    print(f"Vaga-lume D1 ({STATE['mode']}) em http://{a.host}:{a.port}/v1", flush=True)
    uvicorn.run(build_app(), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
