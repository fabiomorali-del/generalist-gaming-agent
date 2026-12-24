"""ONNX orchestrator (placeholder): runs an ONNX model for fast inference.

Requires an ONNX model file and onnxruntime. Falls back to default_options on failure.
"""
import os, time
from o1_actions import Plan, default_options, parse_option

class ONNXOrchestrator:
    def __init__(self, model_path=None):
        self.model_path = model_path or os.environ.get("GGA_ONNX_MODEL")
        self.session = None
        try:
            import onnxruntime as ort
            if self.model_path and os.path.isfile(self.model_path):
                self.session = ort.InferenceSession(self.model_path)
        except Exception:
            self.session = None

    def propose(self, description, controls, jpeg, goal, notes):
        t0 = time.time()
        # Placeholder: ONNX model would take preprocessed image and output option logits.
        # Until a trained ONNX model is available, fall back to default.
        return Plan(goal=goal or "", options=default_options(controls), source="default",
                    latency_s=time.time() - t0)