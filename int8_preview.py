"""Isolated v1.0 comparison entry point. Production handler is unchanged."""
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import time

import handler as worker
from PIL import Image, ImageDraw

MODELS = {
    "hybrid": ("10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors",
               "776194990379ecaf81f8c56925164894f78f3ab27d905c23d85c1164f20ec5bc"),
    "orthfix": ("10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors",
                "267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2"),
}
COMPACT = worker.DIFFUSION_MODEL
LOCK = threading.Lock()
ACTIONS = {"image": "h3_i2v_generate", "frames": "h3_first_last_generate", "text": "h3_t2v_generate", "reference": "eros_ref2va_generate"}


def checkpoint(kind):
    from huggingface_hub import hf_hub_download
    name, digest = MODELS[kind]
    root = Path(worker.COMFYUI_DIR) / "models/diffusion_models"
    target = root / name
    if target.is_file():
        return name
    print("Downloading", name, flush=True)
    src = Path(hf_hub_download(repo_id="TenStrip/10Eros-Max", filename=name,
                               local_dir="/workspace/eros-preview-cache"))
    sha = hashlib.sha256()
    with src.open("rb") as fp:
        for chunk in iter(lambda: fp.read(8 * 1024 * 1024), b""):
            sha.update(chunk)
    if sha.hexdigest() != digest:
        raise RuntimeError("Checkpoint SHA256 mismatch: " + name)
    src.replace(target)
    return name


def fixture(x):
    frame = Image.new("RGB", (864, 480), "#c5e2f1")
    draw = ImageDraw.Draw(frame)
    draw.rectangle((0, 336, 864, 480), "#a5c99a")
    draw.ellipse((x-70, 212, x+70, 352), fill="#d53b29")
    draw.ellipse((x-38, 230, x-13, 255), fill="#ffbba3")
    out = io.BytesIO()
    frame.save(out, "PNG")
    return base64.b64encode(out.getvalue()).decode()


def smoke_input(mode):
    data = dict(action=ACTIONS[mode], width=864, height=480, steps=8, seed=314159,
                length=73 if mode == "reference" else 76, output_resolution="native",
                prompt="A single red ball bounces gently on the green ground under a blue sky. Static camera.")
    if mode in ("image", "frames"):
        data["image"] = fixture(320)
    if mode == "frames":
        data["last_frame"] = fixture(420)
    if mode == "reference":
        data["reference_images"] = [{"image": fixture(x)} for x in (320, 420)]
    return data


def probe(result):
    mp4 = next(o for o in result["outputs"] if o["filename"].lower().endswith(".mp4"))
    raw = base64.b64decode(mp4["data"], validate=True)
    with tempfile.NamedTemporaryFile(suffix=".mp4") as video:
        video.write(raw)
        video.flush()
        info = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
            "-count_frames", "-show_entries", "stream=width,height,nb_read_frames,duration",
            "-of", "json", video.name], timeout=30)
    stream = json.loads(info)["streams"][0]
    if (stream["width"], stream["height"]) != (864, 480) or int(stream["nb_read_frames"]) < 70:
        raise RuntimeError("Unexpected video format")
    return dict(video=stream, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def compare(job):
    data = job["input"]
    smoke = data.get("action") == "smoke"
    variant = data.get("eros_variant")
    if smoke:
        data = smoke_input(data["mode"])
    if variant not in ("compact", "int8") or data.get("action") not in ACTIONS.values():
        raise ValueError("Only native comparison modes are supported")
    if data.get("output_resolution", "native") != "native":
        raise ValueError("Unsupported resolution")
    kind = "orthfix" if data["action"] == ACTIONS["reference"] else "hybrid"
    # ComfyUI and the existing handler share state. Serialize selection through completion.
    with LOCK:
        start = time.monotonic()
        model = COMPACT if variant == "compact" else checkpoint(kind)
        worker.ensure_comfyui()
        ready = time.monotonic()
        worker.DIFFUSION_MODEL = model
        try:
            result = worker.handler({"input": data})
        finally:
            worker.DIFFUSION_MODEL = COMPACT
        if result.get("error"):
            raise RuntimeError(str(result["error"])[:1000])
        if not smoke:
            return dict(result, checkpoint=model)
        elapsed = time.monotonic()-ready
        return dict(checkpoint=model, seed=data["seed"], setup_s=round(ready-start, 2),
                    generation_s=round(elapsed, 2), **probe(result))


if __name__ == "__main__":
    worker.runpod.serverless.start({"handler": compare})
