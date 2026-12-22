# syntax=docker/dockerfile:1
# Keep the GPU runtime out of the build workspace. Only the new model is materialized.
FROM python:3.12-slim AS weights
RUN pip install --no-cache-dir huggingface_hub==0.36.0
ENV HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180
RUN python - <<'PY'
from huggingface_hub import hf_hub_download, hf_hub_url, get_hf_file_metadata
import hashlib, os
repo = "OliviaRossi/Minimax-h3_Singularity-x-10Eros-Max_PRISM"
revision = "c3240ac4508f431899b663cb00062bfa49d4bdc6"
name = "PRISM_DMAD_PDMD_int8.safetensors"
meta = get_hf_file_metadata(hf_hub_url(repo, name, revision=revision))
path = hf_hub_download(repo, name, revision=revision, local_dir="/weights")
if os.path.getsize(path) != 20284678584:
    raise ValueError("Unexpected PRISM size")
with open(path, "rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != meta.etag:
        raise ValueError("PRISM LFS digest mismatch")
print("Verified", name, meta.etag)
PY

FROM ghcr.io/towtsubac-dev/comfyui-runpod-serverless-erosmax:hybrid-int8-all-43a35b1f791c5756668c25da3dd477d82f42cedb
ENV EROS_HYBRID_VARIANT=prism-int8 HF_HUB_OFFLINE=1
COPY --link --from=weights /weights/PRISM_DMAD_PDMD_int8.safetensors /workspace/ComfyUI/models/diffusion_models/
COPY --link handler.py download_models.py video_frame_r2.py video_720p.py registered_lora.py /workspace/
ENTRYPOINT ["python", "-u", "/workspace/handler.py"]
CMD []
