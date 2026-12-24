"""LLM orchestrator for O1: proposes options via an OpenAI-compatible chat endpoint.

Uses only stdlib (urllib) so it runs in the competition container. Falls back to
default_options(controls) on any failure, so a slow/broken model never blocks play.
"""
import base64
import json
import os
import time
import urllib.request
from o1_actions import Plan, default_options, parse_option


class LLMOrchestrator:
    def __init__(self, base_url=None, model=None, api_key=None, timeout=60.0):
        self.base_url = (base_url or os.environ.get("GGA_MODEL_URL") or "http://127.0.0.1:8000").rstrip("/")
        self.model = model or os.environ.get("GGA_MODEL_NAME") or "default"
        self.api_key = api_key or os.environ.get("GGA_MODEL_KEY") or "EMPTY"
        self.timeout = timeout

    def propose(self, description, controls, jpeg, goal, notes):
        t0 = time.time()
        try:
            b64 = base64.b64encode(jpeg).decode("ascii")
            prompt = (
                "You play a real-time browser game from a screenshot. Reply with JSON only: "
                '{"goal":str,"screen":str,"options":[str,...]} where options are 5-12 CONCRETE lines, EACH must be one of: '
                '"wait", "hold <key>", "tap <key>", "click <x> <y>", "toward <colour>", "away <colour>" '
                '(use real keys/colours from the brief; x,y are 0-100). '
                'Example: {"goal":"survive","screen":"menu","options":["tap Space","hold a","click 50 50","wait"]}. '
                'Always include "wait" and at least one movement key. '
                f"Brief: {description} Controls: {controls} Previous goal: {goal or ''} Notes: {notes or ''}."
            )
            # Downscale frame to 640x400 (Forge recommendation: 1562 -> 250 vision tokens)
            from PIL import Image as _I
            import io as _io
            _img = _I.open(_io.BytesIO(jpeg)).convert("RGB")
            _img = _img.resize((640, 400), _I.BILINEAR)
            _buf = _io.BytesIO()
            _img.save(_buf, format="JPEG", quality=85)
            b64 = base64.b64encode(_buf.getvalue()).decode("ascii")
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "You output strict JSON only."},
                    {"role": "user", "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ]},
                ],
                "max_tokens": 384,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "plan",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "goal": {"type": "string"},
                                "screen": {"type": "string"},
                                "options": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "minItems": 5,
                                    "maxItems": 12
                                }
                            },
                            "required": ["goal", "screen", "options"]
                        }
                    }
                }
            }
            url = self.base_url
            if not url.endswith("/v1"):
                url = url + "/v1"
            req = urllib.request.Request(
                url + "/chat/completions",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.load(r)
            msg = data["choices"][0]["message"]
            text = msg.get("content") or msg.get("reasoning_content") or ""
            obj = json.loads(text[text.find("{"):text.rfind("}") + 1])
            opts = []
            for line in obj.get("options", []):
                o = parse_option(str(line))
                if o is not None:
                    opts.append(o)
            if not opts:
                opts = default_options(controls)
            return Plan(
                goal=obj.get("goal", goal or ""),
                options=opts,
                source="llm",
                latency_s=time.time() - t0,
                raw=text,
                screen=obj.get("screen", ""),
            )
        except Exception as e:
            import sys
            print(f"LLMOrchestrator exception: {e!r}", file=sys.stderr, flush=True)
            return Plan(goal=goal or "", options=default_options(controls), source="default",
                        latency_s=time.time() - t0)