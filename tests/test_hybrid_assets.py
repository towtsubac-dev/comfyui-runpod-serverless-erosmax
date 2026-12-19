import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from hybrid_assets import WEIGHTS, verify


def load_worker(variant):
    path = Path(__file__).resolve().parents[1] / "handler.py"
    spec = importlib.util.spec_from_file_location("release_handler", path)
    worker = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, runpod=types.ModuleType("runpod")), patch.dict(
        os.environ, EROS_HYBRID_VARIANT=variant
    ):
        spec.loader.exec_module(worker)
    return worker


class HybridTests(unittest.TestCase):
    def test_hybrid_routes(self):
        for variant, weight in WEIGHTS.items():
            worker = load_worker(variant)
            for graph in (worker.build_i2v_workflow("first.png", "p", 864, 480, 76, 8, 42),
                          worker.build_t2v_workflow("p", 864, 480, 76, 8, 42)):
                self.assertEqual(graph["2"]["inputs"]["unet_name"], weight.name)
                loras = [{"filename": str(i), "strength": 0.5} for i in range(5)]
                worker.apply_optional_lora(graph, loras)
                self.assertEqual(graph["8"]["inputs"]["model"], ["34", 0])
                self.assertEqual(graph["30"]["inputs"]["model"], ["2", 0])
            extension = worker.build_h3_extend_workflow("in.mp4", "p", 76, 0, 5)
            self.assertEqual(extension["2"]["inputs"]["unet_name"], weight.name)
            for action, target in (("eros_ref2va_check", "check"), ("eros_ref2va_generate", "generate")):
                with patch("eros_ref2va."+target) as ref, patch.object(worker, "ensure_comfyui"):
                    worker.handler({"input": {"action": action, "model": "untrusted"}})
                    self.assertEqual(ref.call_args.kwargs["model"], weight.name)

    def test_extender_model(self):
        import inspect
        worker = load_worker("hybrid-int8")
        self.assertIn("model_filename=GENERATION_MODEL", inspect.getsource(worker.h3_extender_generate))
        with patch.object(worker, "ensure_comfyui"), patch.object(worker.requests, "get") as http:
            http.return_value.json.return_value = {}
            result = worker.handler({"input": {"action": "health"}})
            for key in ("ref2va_model", "extension_model", "model_filename"):
                self.assertEqual(result[key], WEIGHTS["hybrid-int8"].name)

    def test_no_unknown_variant_or_silent_fallback(self):
        self.assertIn("compact", load_worker("compact").GENERATION_MODEL)
        with self.assertRaises(KeyError):
            load_worker("typo")

    def test_integrity(self):
        sample = b"sample"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weight"
            path.write_bytes(sample)
            w = WEIGHTS["learned-hq"]._replace(size=len(sample), sha256=hashlib.sha256(sample).hexdigest())
            verify(path, w)
            for bad in (b"short", b"tamper"):
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    verify(path, w)
