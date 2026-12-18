import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch
from PIL import Image, PngImagePlugin

spec = importlib.util.spec_from_file_location("preview", Path(__file__).resolve().parents[1] / "int8_preview.py")
preview = importlib.util.module_from_spec(spec)
worker = types.SimpleNamespace(DIFFUSION_MODEL="compact", ensure_comfyui=lambda: None)
with patch.dict(sys.modules, handler=worker):
    spec.loader.exec_module(preview)


class CompareTests(unittest.TestCase):
    def test_routes_and_restores(self):
        worker.handler = lambda job: {"model": worker.DIFFUSION_MODEL}
        with patch.object(preview, "checkpoint", side_effect=lambda name: name):
            for mode, action in preview.ACTIONS.items():
                for variant in ("compact", "int8"):
                    result = preview.compare({"input": {"action": action, "eros_variant": variant}})
                    self.assertEqual(result["model"], "compact" if variant == "compact" else
                                     "orthfix" if mode == "reference" else "hybrid")
                    self.assertEqual(worker.DIFFUSION_MODEL, "compact")

    def test_rejects_unintended_modes(self):
        for request in [{"action": "h3_extend_generate", "eros_variant": "int8"},
                        {"action": "h3_t2v_generate", "eros_variant": "int8", "output_resolution": "720p"},
                        {"action": "h3_i2v_generate"}]:
            with self.assertRaises(ValueError):
                preview.compare({"input": request})

    def test_error_does_not_leak_variant(self):
        worker.handler = lambda job: {"error": "bad job"}
        with patch.object(preview, "checkpoint", return_value="hybrid"), self.assertRaises(RuntimeError):
            preview.compare({"input": {"action": "h3_i2v_generate", "eros_variant": "int8"}})
        self.assertEqual(worker.DIFFUSION_MODEL, "compact")

    def test_reproducible_fixtures(self):
        for mode in preview.ACTIONS:
            self.assertEqual(preview.smoke_input(mode), preview.smoke_input(mode))
