import os
from huggingface_hub import hf_hub_download

COMFYUI_MODELS = "/workspace/ComfyUI/models"


def download(repo_id: str, filename: str, subdir: str = "") -> None:
    local_dir = os.path.join(COMFYUI_MODELS, subdir)
    target = os.path.join(local_dir, filename)
    os.makedirs(os.path.dirname(target), exist_ok=True)

    if os.path.isfile(target) and os.path.getsize(target) > 0:
        print(f"[MODEL] already exists: {target}", flush=True)
        return

    print(f"[MODEL] downloading {repo_id}/{filename}", flush=True)
    hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=local_dir,
    )
    print(f"[MODEL] ready: {target}", flush=True)


from types import SimpleNamespace
asset = SimpleNamespace(name="PRISM_DMAD_PDMD_int8.safetensors", size=20284678584)
WEIGHTS = {"prism-int8": asset}
target = os.path.join(COMFYUI_MODELS, "diffusion_models", asset.name)
if not os.path.isfile(target):
    hf_hub_download("OliviaRossi/Minimax-h3_Singularity-x-10Eros-Max_PRISM", asset.name,
                    revision="c3240ac4508f431899b663cb00062bfa49d4bdc6",
                    local_dir=os.path.dirname(target))
if os.path.getsize(target) != asset.size:
    raise ValueError("Invalid PRISM INT8 size")

# Official MiniMax H3 NVFP4/AWQ text encoder.
download(
    "Comfy-Org/MiniMax-H3",
    "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
)

# Official INT8 ConvRot video VAE.
download(
    "Comfy-Org/MiniMax-H3",
    "vae/minimax_h3_video_vae_int8_convrot.safetensors",
)

# Official H3 audio VAE.
download(
    "Comfy-Org/MiniMax-H3",
    "vae/minimax_h3_audio_vae_fp32.safetensors",
)

print("[MODEL] All PRISM / MiniMax H3 models are ready.", flush=True)
