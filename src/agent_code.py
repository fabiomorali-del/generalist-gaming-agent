"""Experimental: LLM generates a Python policy once per game, executed in a sandbox."""
import os, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "kaggle_data"), os.path.join(HERE, "public_modules"), os.path.join(HERE, "public_modules", "o1"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from perception_fast import frame_hash as _fh

_SAFE_BUILTINS = {"abs": abs, "min": min, "max": max, "round": round, "int": int, "float": float, "len": len, "range": range}

class Agent:
    def __init__(self):
        self._code = None
        self._last_elapsed = float("inf")
        self._last_hash = None
        self._base = None
        try:
            from agent_base import Agent as _B
            self._base = _B()
        except Exception:
            self._base = None

    def _gen_code(self, obs):
        import urllib.request, json, base64, os
        url = os.environ.get("GGA_MODEL_URL")
        if not url:
            return None
        model = os.environ.get("GGA_MODEL_NAME", "default")
        prompt = (
            "You play a browser game. Write a Python function `def act(obs):` that returns a dict "
            '{"tool": str, "params": dict} for one action. obs has keys: elapsed_s, width, height. '
            "Allowed tools: click, move, press_key, wait, skip. Keep it simple and safe. "
            f"Brief: {obs.info['description']} Controls: {obs.info['controls']}. "
            "Output only the function, no markdown."
        )
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": 384, "temperature": 0.0,
                   "chat_template_kwargs": {"enable_thinking": False}}
        try:
            req = urllib.request.Request(url + "/chat/completions", data=json.dumps(payload).encode(),
                                        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.load(r)
            msg = data["choices"][0]["message"]
            text = msg.get("content") or msg.get("reasoning_content") or ""
            # extract function
            if "def act" in text:
                idx = text.index("def act")
                code = text[idx:]
                return code
        except Exception:
            return None
        return None

    def step(self, obs, tools):
        if obs.elapsed_s < self._last_elapsed:
            self._code = None
            self._last_hash = None
        self._last_elapsed = obs.elapsed_s
        # generate code once per game
        if self._code is None:
            self._code = self._gen_code(obs)
        # try executing
        if self._code:
            try:
                ns = {"__builtins__": _SAFE_BUILTINS}
                exec(self._code, ns)
                act = ns.get("act")
                if callable(act):
                    out = act({"elapsed_s": obs.elapsed_s, "width": obs.info["width"], "height": obs.info["height"]})
                    if isinstance(out, dict) and "tool" in out:
                        from gga.protocol import Action
                        return Action(out["tool"], out.get("params", {}))
            except Exception:
                self._code = None  # invalidate on failure
        # fallback
        if self._base is not None:
            return self._base.step(obs, tools)
        from gga.protocol import Action
        return Action("skip", {})