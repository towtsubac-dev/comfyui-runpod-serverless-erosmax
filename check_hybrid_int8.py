"""Offline startup check for the production Hybrid INT8 worker."""
from pathlib import Path
import os
from hybrid_assets import WEIGHTS


def check(root):
    if os.environ.get("EROS_HYBRID_VARIANT") != "hybrid-int8":
        raise RuntimeError("This image requires hybrid-int8")
    model = WEIGHTS["hybrid-int8"]
    required = {
        "diffusion_models/" + model.name: model.size,
        "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors": 15687142551,
        "vae/minimax_h3_video_vae_int8_convrot.safetensors": 2811065184,
        "vae/minimax_h3_audio_vae_fp32.safetensors": 605254808,
    }
    for name, size in required.items():
        path = root / name
        if not path.is_file() or path.stat().st_size != size:
            raise RuntimeError(f"Missing or invalid Eros Max asset: {name}")
    print("Hybrid INT8 and three H3 assets ready", flush=True)


if __name__ == "__main__":
    check(Path("/workspace/ComfyUI/models"))
