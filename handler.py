import base64
from video_720p import apply_720p_crop
import json
import os
import subprocess
import time
import uuid

import requests
import runpod

from registered_lora import download_registered_lora

COMFYUI_DIR = "/workspace/ComfyUI"
COMFYUI_URL = "http://127.0.0.1:8188"

COMPACT_MODEL = "10Eros_Max_8stepTurbo_v1.0_hybrid_activation_learned_compact_w4w6int8_14.50gb.safetensors"
# Only the release image can choose the checkpoint. Never accept a path from a job.
HYBRID_VARIANT = os.environ.get("EROS_HYBRID_VARIANT", "compact")
if HYBRID_VARIANT != "compact":
    from hybrid_assets import WEIGHTS
    HYBRID_WEIGHT = WEIGHTS[HYBRID_VARIANT]
    GENERATION_MODEL = HYBRID_WEIGHT.name
else:
    GENERATION_MODEL = COMPACT_MODEL

TEXT_ENCODER = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VIDEO_VAE = "minimax_h3_video_vae_int8_convrot.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"

DEFAULT_WIDTH = 864
DEFAULT_HEIGHT = 480
DEFAULT_LENGTH = 124
DEFAULT_STEPS = 8
DEFAULT_SHIFT_VIDEO = 12.0
DEFAULT_SHIFT_AUDIO = 3.0
DEFAULT_TIMEOUT = 900

_comfy_process = None
_models_ready = False


def ensure_models():
    global _models_ready
    if _models_ready:
        return
    print("[ErosMax] Preparing models...", flush=True)
    subprocess.run(
        ["python", "/workspace/download_models.py"],
        check=True,
        timeout=3600,
    )
    if HYBRID_VARIANT != "compact":
        path = os.path.join(COMFYUI_DIR, "models", "diffusion_models", GENERATION_MODEL)
        if os.path.getsize(path) != HYBRID_WEIGHT.size:
            raise RuntimeError(f"Invalid Hybrid checkpoint: {GENERATION_MODEL}")
    _models_ready = True
    print("[ErosMax] Models ready.", flush=True)


def start_comfyui():
    global _comfy_process
    if _comfy_process is not None:
        return

    print("[ErosMax] Starting ComfyUI...", flush=True)
    _comfy_process = subprocess.Popen(
        [
            "python", "main.py",
            "--listen", "127.0.0.1",
            "--port", "8188",
            "--use-sage-attention",
        ],
        cwd=COMFYUI_DIR,
    )


def wait_for_comfyui(timeout=180):
    start = time.time()
    while time.time() - start < timeout:
        if _comfy_process is not None and _comfy_process.poll() is not None:
            raise RuntimeError(
                f"ComfyUI exited during startup: {_comfy_process.returncode}"
            )
        try:
            response = requests.get(f"{COMFYUI_URL}/system_stats", timeout=5)
            if response.status_code == 200:
                print("[ErosMax] ComfyUI is ready.", flush=True)
                return
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("ComfyUI did not become ready in time.")


def ensure_comfyui():
    ensure_models()
    if _comfy_process is None:
        start_comfyui()
        wait_for_comfyui()
        return
    try:
        if requests.get(f"{COMFYUI_URL}/system_stats", timeout=5).status_code == 200:
            return
    except Exception:
        pass
    wait_for_comfyui()


def upload_image(image_bytes, filename):
    response = requests.post(
        f"{COMFYUI_URL}/upload/image",
        files={"image": (filename, image_bytes, "application/octet-stream")},
        data={"overwrite": "true"},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["name"]


def queue_prompt(workflow):
    response = requests.post(
        f"{COMFYUI_URL}/prompt",
        json={"prompt": workflow, "client_id": str(uuid.uuid4())},
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    if data.get("node_errors"):
        raise RuntimeError(f"ComfyUI node validation failed: {data['node_errors']}")
    prompt_id = data.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(f"No prompt_id returned: {data}")
    print(f"[ErosMax] queued prompt: {prompt_id}", flush=True)
    return prompt_id


def wait_for_result(prompt_id, timeout=DEFAULT_TIMEOUT):
    start = time.time()
    while time.time() - start < timeout:
        response = requests.get(f"{COMFYUI_URL}/history/{prompt_id}", timeout=30)
        response.raise_for_status()
        history = response.json()
        if prompt_id in history:
            record = history[prompt_id]
            status = record.get("status", {}).get("status_str", "")
            if status == "success":
                return record
            if status in {"error", "failed", "canceled"}:
                # Never log the complete ComfyUI record: it contains prompt
                # text, input tensors, and potentially private source data.
                details = [
                    item[1] for item in record.get("status", {}).get("messages", [])
                    if isinstance(item, (list, tuple)) and len(item) == 2
                    and item[0] == "execution_error" and isinstance(item[1], dict)
                ]
                issue = details[-1] if details else {}
                reason = str(issue.get("exception_message") or status)[:700]
                node = str(issue.get("node_type") or "unknown")[:100]
                raise RuntimeError(f"ComfyUI job failed at {node}: {reason}")
        time.sleep(2)
    raise TimeoutError(f"ComfyUI job timed out after {timeout} seconds.")


def extract_outputs(record):
    results = []
    for node_id, node_output in record.get("outputs", {}).items():
        for key in ("videos", "gifs", "images"):
            for item in node_output.get(key, []) or []:
                if item.get("filename"):
                    results.append({
                        "type": key,
                        "filename": item["filename"],
                        "subfolder": item.get("subfolder", ""),
                        "file_type": item.get("type", "output"),
                        "node_id": node_id,
                    })
    return results


def download_output(item):
    response = requests.get(
        f"{COMFYUI_URL}/view",
        params={
            "filename": item["filename"],
            "subfolder": item["subfolder"],
            "type": item["file_type"],
        },
        timeout=120,
    )
    response.raise_for_status()
    return base64.b64encode(response.content).decode("utf-8")



def optional_lora(job_input):
    """Return selected LoRAs in order; preserve legacy input.lora support."""
    selections = job_input.get("loras")
    if selections is None:
        legacy = job_input.get("lora", "none")
        selections = [] if legacy in (None, "none", False) else [
            {"name": legacy, "strength": job_input.get("lora_strength")}
        ]
    if not isinstance(selections, list):
        raise ValueError("input.loras must be a list.")
    if len(selections) > 5:
        raise ValueError("Too many LoRAs selected (maximum 5).")

    selected = []
    seen = set()
    for entry in selections:
        if isinstance(entry, str):
            name, raw_strength = entry, None
        elif isinstance(entry, dict):
            name, raw_strength = entry.get("name"), entry.get("strength")
        else:
            raise ValueError("Each LoRA must be a name or {name, strength}.")
        registered = entry.get("registered") if isinstance(entry, dict) else None
        if registered is not None:
            if not isinstance(registered, dict) or name != "library:" + str(registered.get("id")):
                raise ValueError("Registered LoRA ID mismatch.")
            if name in seen:
                raise ValueError(f"Duplicate LoRA: {name}.")
            seen.add(name)
            strength = float(1.0 if raw_strength is None else raw_strength)
            if not -2 <= strength <= 2:
                raise ValueError("Registered LoRA strength must be between -2 and 2.")
            filename = download_registered_lora(registered)
            selected.append({"filename": filename, "strength": strength})
            continue
        raise ValueError("Only registered library LoRAs are supported.")
    return selected


def apply_optional_lora(workflow, loras):
    """Chain model-only LoRAs before MiniMaxH3SigmaShift."""
    model_ref = ["2", 0]
    for index, lora in enumerate(loras or []):
        node_id = str(30 + index)
        workflow[node_id] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": lora["filename"],
                "strength_model": lora["strength"],
            },
        }
        model_ref = [node_id, 0]
    workflow["8"]["inputs"]["model"] = model_ref
    return workflow


def build_i2v_workflow(image_filename, prompt, width, height, length, steps, seed):
    return {
        "1": {
            "class_type": "LoadImage",
            "inputs": {"image": image_filename},
        },
        "2": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": GENERATION_MODEL,
                "weight_dtype": "default",
            },
        },
        "3": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": TEXT_ENCODER,
                "type": "minimax",
                "device": "default",
            },
        },
        "4": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": VIDEO_VAE},
        },
        "5": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": AUDIO_VAE},
        },
        "6": {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {
                "clip": ["3", 0],
                "vae": ["4", 0],
                "first_frame": ["1", 0],
                "prompt": prompt,
                "width": width,
                "height": height,
                "length": length,
            },
        },
        "7": {
            "class_type": "EmptyMiniMaxH3LatentAV",
            "inputs": {
                "width": width,
                "height": height,
                "length": length,
            },
        },
        "8": {
            "class_type": "MiniMaxH3SigmaShift",
            "inputs": {
                "model": ["2", 0],
                "shift_video": DEFAULT_SHIFT_VIDEO,
                "shift_audio": DEFAULT_SHIFT_AUDIO,
            },
        },
        "9": {
            "class_type": "KSamplerSelect",
            "inputs": {"sampler_name": "res_multistep"},
        },
        "10": {
            "class_type": "BasicScheduler",
            "inputs": {
                "model": ["8", 0],
                "scheduler": "simple",
                "steps": steps,
                "denoise": 1.0,
            },
        },
        "11": {
            "class_type": "BasicGuider",
            "inputs": {
                "model": ["8", 0],
                "conditioning": ["6", 0],
            },
        },
        "12": {
            "class_type": "RandomNoise",
            "inputs": {"noise_seed": seed},
        },
        "13": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["12", 0],
                "guider": ["11", 0],
                "sampler": ["9", 0],
                "sigmas": ["10", 0],
                "latent_image": ["7", 0],
            },
        },
        "14": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["13", 0],
                "vae": ["4", 0],
            },
        },
        "15": {
            "class_type": "VAEDecodeAudio",
            "inputs": {
                "samples": ["13", 0],
                "vae": ["5", 0],
            },
        },
        "16": {
            "class_type": "CreateVideo",
            "inputs": {
                "images": ["14", 0],
                "audio": ["15", 0],
                "fps": 24,
                "bit_depth": 8,
            },
        },
        "17": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["16", 0],
                "filename_prefix": "video/ErosMax_H3_I2V",
                "format": "mp4",
                "codec": "h264",
            },
        },
    }



def build_t2v_workflow(prompt, width, height, length, steps, seed):
    # Reuse the proven Eros Max sampler, model, VAE and MP4 pipeline.
    # MiniMaxH3ImageToVideo accepts a text-only request when first_frame
    # is omitted, as in the original H3 serverless implementation.
    workflow = build_i2v_workflow(
        "", prompt, width, height, length, steps, seed
    )
    del workflow["1"]
    del workflow["6"]["inputs"]["first_frame"]
    workflow["17"]["inputs"]["filename_prefix"] = "video/ErosMax_H3_T2V"
    return workflow


def h3_t2v_generate(job_input):
    ensure_comfyui()
    prompt = job_input.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Missing input.prompt.")

    width = int(job_input.get("width", DEFAULT_WIDTH))
    height = int(job_input.get("height", DEFAULT_HEIGHT))
    length = int(job_input.get("length", DEFAULT_LENGTH))
    steps = int(job_input.get("steps", DEFAULT_STEPS))
    seed = int(job_input.get(
        "seed", int.from_bytes(os.urandom(8), "big") % 10_000_000_000
    ))

    workflow = build_t2v_workflow(
        prompt, width, height, length, steps, seed
    )
    workflow = apply_optional_lora(workflow, optional_lora(job_input))
    apply_720p_crop(workflow, width, height, job_input.get("output_resolution"))
    prompt_id = queue_prompt(workflow)
    history = wait_for_result(prompt_id)

    outputs = []
    for item in extract_outputs(history):
        outputs.append({
            "type": item["type"],
            "filename": item["filename"],
            "data": download_output(item),
        })
    return {"prompt_id": prompt_id, "outputs": outputs, "mode": "t2v", "seed": seed, "checkpoint": GENERATION_MODEL}



def cache_check():
    """Inspect cache locations without downloading or modifying models."""
    import glob

    roots = {
        "runpod_model_cache": "/runpod-volume/huggingface-cache/hub",
        "huggingface_cache": os.environ.get(
            "HF_HOME", os.path.expanduser("~/.cache/huggingface")
        ),
        "comfyui_models": f"{COMFYUI_DIR}/models",
    }
    filenames = {
        "diffusion_model": GENERATION_MODEL,
        "text_encoder": TEXT_ENCODER,
        "video_vae": VIDEO_VAE,
        "audio_vae": AUDIO_VAE,
    }
    locations = {}
    for key, root in roots.items():
        locations[key] = {
            "path": root,
            "exists": os.path.isdir(root),
        }

    models = {}
    for key, filename in filenames.items():
        subdir = {
            "diffusion_model": "diffusion_models",
            "text_encoder": "text_encoders",
            "video_vae": "vae",
            "audio_vae": "vae",
        }[key]
        local_path = os.path.join(COMFYUI_DIR, "models", subdir, filename)
        local_exists = os.path.isfile(local_path)
        matches = []
        for cache_root in (
            "/runpod-volume/huggingface-cache/hub",
            os.path.join(roots["huggingface_cache"], "hub"),
        ):
            if not os.path.isdir(cache_root):
                continue
            # HF hub snapshots may store symlinks to cached blobs.
            pattern = os.path.join(cache_root, "models--*", "snapshots", "*", "**", filename)
            for path in glob.glob(pattern, recursive=True)[:5]:
                matches.append({
                    "path": path,
                    "size_bytes": os.path.getsize(path),
                })
        models[key] = {
            "local_path": local_path,
            "local_exists": local_exists,
            "local_size_bytes": os.path.getsize(local_path) if local_exists else 0,
            "cache_matches": matches,
        }
    return {"status": "ok", "locations": locations, "models": models}


def h3_check():
    ensure_comfyui()
    files = {
        "diffusion_model": f"{COMFYUI_DIR}/models/diffusion_models/{GENERATION_MODEL}",
        "text_encoder": f"{COMFYUI_DIR}/models/text_encoders/{TEXT_ENCODER}",
        "video_vae": f"{COMFYUI_DIR}/models/vae/{VIDEO_VAE}",
        "audio_vae": f"{COMFYUI_DIR}/models/vae/{AUDIO_VAE}",
    }
    models = {}
    for name, path in files.items():
        exists = os.path.isfile(path)
        size = os.path.getsize(path) if exists else 0
        models[name] = {"exists": exists, "size_bytes": size}

    try:
        object_info = requests.get(f"{COMFYUI_URL}/object_info", timeout=30).json()
        h3_nodes = {
            name: data.get("display_name")
            for name, data in object_info.items()
            if "minimaxh3" in name.lower() or "minimax" in name.lower()
        }
    except Exception as exc:
        h3_nodes = {"error": str(exc)}

    ready = all(item["exists"] for item in models.values()) and "MiniMaxH3ImageToVideo" in h3_nodes
    return {"status": "ok" if ready else "error", "h3_ready": ready, "models": models, "h3_nodes": h3_nodes}


def h3_generate(job_input):
    from video_frame_r2 import download_frame, fit_frame

    ensure_comfyui()

    image_b64 = job_input.get("image")
    image_url = job_input.get("image_url")
    first_frame_url = job_input.get("first_frame_url")
    if not image_b64 and not image_url and not first_frame_url:
        raise ValueError("Missing start image.")

    prompt = job_input.get(
        "prompt",
        "Create a natural cinematic video from the input image. Preserve the subject identity and overall composition. Use smooth realistic motion and subtle camera movement.",
    )
    width = int(job_input.get("width", DEFAULT_WIDTH))
    height = int(job_input.get("height", DEFAULT_HEIGHT))
    length = int(job_input.get("length", DEFAULT_LENGTH))
    steps = int(job_input.get("steps", DEFAULT_STEPS))
    seed = int(job_input.get("seed", int.from_bytes(os.urandom(8), "big") % 10_000_000_000))

    if first_frame_url is not None:
        image_bytes = fit_frame(
            download_frame(first_frame_url), width, height, job_input.get("first_frame_fit")
        )
    elif image_url:
        if not image_url.startswith(("http://", "https://")):
            raise ValueError("input.image_url must start with http:// or https://")
        response = requests.get(image_url, timeout=60)
        response.raise_for_status()
        image_bytes = response.content
    else:
        if image_b64.startswith("data:"):
            image_b64 = image_b64.split(",", 1)[1]
        try:
            image_bytes = base64.b64decode(image_b64)
        except Exception as exc:
            raise ValueError(f"Invalid base64 image: {exc}")

    uploaded = upload_image(image_bytes, f"runpod_erosmax_{uuid.uuid4().hex}.png")
    workflow = build_i2v_workflow(uploaded, prompt, width, height, length, steps, seed)
    workflow = apply_optional_lora(workflow, optional_lora(job_input))
    apply_720p_crop(workflow, width, height, job_input.get("output_resolution"))
    if job_input.get("action") == "h3_first_last_generate":
        last_frame_url = job_input.get("last_frame_url")
        if last_frame_url is not None:
            last_bytes = fit_frame(
                download_frame(last_frame_url), width, height, job_input.get("last_frame_fit")
            )
        else:
            last_frame = job_input.get("last_frame")
            if not isinstance(last_frame, str) or not last_frame:
                raise ValueError("Missing end image.")
            last_bytes = base64.b64decode(last_frame, validate=True)
        last_name = upload_image(last_bytes, f"last_{uuid.uuid4().hex}.png")
        workflow["last_frame_image"] = {"class_type": "LoadImage", "inputs": {"image": last_name}}
        workflow["6"]["inputs"]["last_frame"] = ["last_frame_image", 0]

    prompt_id = queue_prompt(workflow)
    history = wait_for_result(prompt_id)

    outputs = []
    for item in extract_outputs(history):
        outputs.append({
            "type": item["type"],
            "filename": item["filename"],
            "data": download_output(item),
        })

    return {"prompt_id": prompt_id, "outputs": outputs, "mode": "i2v", "seed": seed, "checkpoint": GENERATION_MODEL}


# Test-only video-context extension. Requires custom nodes installed by test Dockerfile.
def _probe_video(path):
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-count_frames",
            "-show_entries", "stream=width,height,nb_read_frames,codec_type",
            "-show_entries", "format=duration",
            "-of", "json", path,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise ValueError("The uploaded file does not contain a video stream.")
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = float(data.get("format", {}).get("duration", 0) or 0)
    frames = int(video_stream.get("nb_read_frames") or round(duration * 24))
    return {
        "width": int(video_stream["width"]),
        "height": int(video_stream["height"]),
        "frames": frames,
        "duration": duration,
        "has_audio": audio_stream is not None,
    }


def _normalize_video_for_concat(source, destination, width, height):
    info = _probe_video(source)
    video_filter = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
        "fps=24,setsar=1,format=yuv420p"
    )
    cmd = ["ffmpeg", "-y", "-i", source]
    if info["has_audio"]:
        cmd += [
            "-map", "0:v:0", "-map", "0:a:0",
            "-vf", video_filter,
            "-af", "aresample=32000:async=1:first_pts=0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "32000", "-ac", "2",
            "-shortest", "-movflags", "+faststart", destination,
        ]
    else:
        cmd += [
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=32000",
            "-map", "0:v:0", "-map", "1:a:0",
            "-vf", video_filter,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "32000", "-ac", "2",
            "-shortest", "-movflags", "+faststart", destination,
        ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=300)


def _concat_extended_video(original_path, segment_path, output_path):
    info = _probe_video(original_path)
    work_dir = os.path.dirname(output_path)
    normalized_original = os.path.join(work_dir, "normalized_original.mp4")
    normalized_segment = os.path.join(work_dir, "normalized_segment.mp4")
    _normalize_video_for_concat(
        original_path, normalized_original, info["width"], info["height"]
    )
    _normalize_video_for_concat(
        segment_path, normalized_segment, info["width"], info["height"]
    )
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", normalized_original,
            "-i", normalized_segment,
            "-filter_complex",
            "[0:v:0][0:a:0][1:v:0][1:a:0]concat=n=2:v=1:a=1[outv][outa]",
            "-map", "[outv]", "-map", "[outa]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "32000", "-ac", "2",
            "-movflags", "+faststart", output_path,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    )
    for path in (normalized_original, normalized_segment):
        try:
            os.remove(path)
        except OSError:
            pass



# Keep within the known 24GB model envelope. Larger clips are resized only
# for inference; the source and final MP4 retain their original dimensions.
H3_EXTEND_MAX_PIXELS = 1024 * 1024
H3_EXTEND_MAX_AXIS = 1536


def _h3_extend_aligned_size(width, height):
    """Pick a 32-aligned inference canvas without upscaling or exceeding 24GB limits."""
    import math
    width, height = int(width), int(height)
    if width < 2 or height < 2 or width % 2 or height % 2:
        raise ValueError("ErosMax extension requires even source dimensions of at least 2px.")
    ratio = min(
        1.0,
        H3_EXTEND_MAX_AXIS / max(width, height),
        math.sqrt(H3_EXTEND_MAX_PIXELS / (width * height)),
    )
    target_w = max(32, math.ceil((width * ratio) / 32) * 32)
    target_h = max(32, math.ceil((height * ratio) / 32) * 32)
    while target_w * target_h > H3_EXTEND_MAX_PIXELS:
        if target_w > 32 and (
            target_h <= 32 or target_w / width >= target_h / height
        ):
            target_w -= 32
        elif target_h > 32:
            target_h -= 32
        else:
            raise ValueError("ErosMax cannot fit source aspect ratio within inference limits.")
    return target_w, target_h


def _h3_extend_geometry(width, height):
    """Canvas, exact proportional content, and symmetric smear border widths."""
    import math
    target_w, target_h = _h3_extend_aligned_size(width, height)
    ratio = min(1.0, target_w / width, target_h / height)
    inner_w = max(2, min(target_w, int(math.floor(width * ratio / 2)) * 2))
    inner_h = max(2, min(target_h, int(math.floor(height * ratio / 2)) * 2))
    left = (target_w - inner_w) // 2
    top = (target_h - inner_h) // 2
    return {
        "width": target_w, "height": target_h,
        "inner_width": inner_w, "inner_height": inner_h,
        "left": left, "right": target_w - inner_w - left,
        "top": top, "bottom": target_h - inner_h - top,
        "downscaled": inner_w != width or inner_h != height,
    }


def _add_silent_audio_to_h3_extend_source(source, destination, duration):
    """Mux a silent AAC track onto video-only input without re-encoding video."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", source,
            "-f", "lavfi", "-i",
            "anullsrc=channel_layout=stereo:sample_rate=32000",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "64k",
            "-t", f"{float(duration):.6f}",
            "-movflags", "+faststart", destination,
        ],
        check=True, capture_output=True, text=True, timeout=300,
    )
    print("[EROS EXTEND ALIGN] added silent audio to video-only input", flush=True)


def _pad_h3_extend_source(source, destination, width, height):
    """Edge-smear rather than black padding; avoid recoding the input audio."""
    plan = _h3_extend_geometry(width, height)
    video_filter = (
        f"scale={plan['inner_width']}:{plan['inner_height']}:flags=lanczos,"
        f"pad={plan['width']}:{plan['height']}:{plan['left']}:{plan['top']}:black,"
        f"fillborders=left={plan['left']}:right={plan['right']}:"
        f"top={plan['top']}:bottom={plan['bottom']}:mode=smear,"
        "setsar=1,format=yuv420p"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", source,
         "-map", "0:v:0", "-map", "0:a:0?", "-vf", video_filter,
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "14",
         "-pix_fmt", "yuv420p", "-c:a", "copy",
         "-movflags", "+faststart", destination],
        check=True, capture_output=True, text=True, timeout=300,
    )
    print(
        f"[EROS EXTEND ALIGN] source={width}x{height} "
        f"model={plan['width']}x{plan['height']} "
        f"border={plan['left']},{plan['top']},{plan['right']},{plan['bottom']} "
        f"downscaled={plan['downscaled']}",
        flush=True,
    )
    return plan


def _crop_h3_extend_segment(source, destination, width, height, plan):
    """For optional flash repair only: restore the native canvas before repair."""
    crop_filter = (
        f"crop={plan['inner_width']}:{plan['inner_height']}:"
        f"{plan['left']}:{plan['top']},"
        f"scale={width}:{height}:flags=lanczos,setsar=1,format=yuv420p"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", source,
         "-map", "0:v:0", "-map", "0:a:0?", "-vf", crop_filter,
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "14",
         "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart",
         destination],
        check=True, capture_output=True, text=True, timeout=300,
    )
    restored = _probe_video(destination)
    if (restored["width"], restored["height"]) != (width, height):
        raise RuntimeError("ErosMax extension restored segment with unexpected dimensions.")
    print(f"[EROS EXTEND ALIGN] restored generated segment to {width}x{height}", flush=True)


def _concat_extended_video_onepass(original_path, segment_path, output_path, plan=None, seam_filters=()):
    """Single video encoding: source + segment, optional inline crop/rescale.

    Audio is re-encoded only in this final output. A silent track is synthesized
    for inputs without audio, preserving the normal ErosMax MP4 contract.
    """
    original_info = _probe_video(original_path)
    segment_info = _probe_video(segment_path)
    width, height = original_info["width"], original_info["height"]
    if plan and (segment_info["width"], segment_info["height"]) != (
        plan["width"], plan["height"]
    ):
        raise RuntimeError("Generated ErosMax segment has unexpected aligned dimensions.")
    command = ["ffmpeg", "-y", "-v", "error", "-i", original_path, "-i", segment_path]
    audio_inputs = []
    for index, info in enumerate((original_info, segment_info)):
        if info["has_audio"]:
            audio_inputs.append(f"[{index}:a:0]")
        else:
            input_number = 2 + sum(not a["has_audio"] for a in (
                original_info, segment_info
            )[:index])
            command += [
                "-f", "lavfi", "-t", f"{info['duration']:.6f}",
                "-i", "anullsrc=channel_layout=stereo:sample_rate=32000",
            ]
            audio_inputs.append(f"[{input_number}:a:0]")
    crop = ""
    if plan:
        crop = (
            f"crop={plan['inner_width']}:{plan['inner_height']}:"
            f"{plan['left']}:{plan['top']},"
        )
    video_base = f"scale={width}:{height}:flags=lanczos,fps=24,setsar=1,format=yuv420p,setpts=PTS-STARTPTS"
    filters = [
        f"[0:v:0]{video_base}[v0]",
        "[1:v:0]" + ",".join((*seam_filters, crop + video_base)) + "[v1]",
    ]
    for index, (label, info) in enumerate(zip(
        audio_inputs, (original_info, segment_info)
    )):
        duration = max(0.001, float(info["duration"]))
        filters.append(
            f"{label}aresample=32000:async=1:first_pts=0,"
            "aformat=sample_fmts=fltp:sample_rates=32000:channel_layouts=stereo,"
            f"atrim=duration={duration:.6f},apad=whole_dur={duration:.6f},"
            f"asetpts=PTS-STARTPTS[a{index}]"
        )
    filters.append("[v0][a0][v1][a1]concat=n=2:v=1:a=1[outv][outa]")
    command += [
        "-filter_complex", ";".join(filters),
        "-map", "[outv]", "-map", "[outa]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
        "-ar", "32000", "-ac", "2", "-movflags", "+faststart", output_path,
    ]
    subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
    restored = _probe_video(output_path)
    if (restored["width"], restored["height"]) != (width, height):
        raise RuntimeError("ErosMax concatenation changed the source dimensions.")
    if not restored["has_audio"]:
        raise RuntimeError("ErosMax concatenation did not produce the expected audio track.")


# ErosMax Preview-only extension flash repair, ported from MiniMax H3 v11.
# Apply after one successful inference, before concatenating with the input video.
# No impact on T2V/I2V, LoRA selection, or extension sampling.
def _log_extension_start_luma(path, label, count=8):
    # Diagnostic only: inspect every decoded frame in the first ~0.33 seconds.
    # No changes to output video, audio, or existing RGB matching.
    import numpy as np
    cmd = [
        "ffmpeg", "-v", "error", "-i", path,
        "-map", "0:v:0", "-frames:v", str(count),
        "-vf", "scale=160:90,format=rgb24",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    raw = subprocess.run(cmd, check=True, capture_output=True, timeout=60).stdout
    frame_size = 160 * 90 * 3
    frames = len(raw) // frame_size
    if frames == 0 or len(raw) % frame_size:
        raise ValueError("Unable to decode extension-start frames")
    pixels = np.frombuffer(raw, dtype=np.uint8).reshape(frames, 90, 160, 3).astype(np.float32) / 255.0
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    luma = pixels @ weights
    means = np.round(luma.mean(axis=(1, 2)), 4).tolist()
    print(f"[EROS EXTEND FRAME] {label} first_{frames}_luma={means}", flush=True)


def _probe_extension_start_rgb(path, count=12, geometry=None):
    """Decode the opening frames once so calibration never samples a flash by timestamp."""
    import numpy as np
    crop = (f"crop={geometry['inner_width']}:{geometry['inner_height']}:"
            f"{geometry['left']}:{geometry['top']}," if geometry else "")
    cmd = [
        "ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0",
        "-frames:v", str(count), "-vf", crop + "scale=160:90,format=rgb24",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    raw = subprocess.run(cmd, check=True, capture_output=True, timeout=60).stdout
    size = 160 * 90 * 3
    if len(raw) < 6 * size or len(raw) % size:
        raise ValueError("Insufficient extension frames for seam analysis")
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, 90, 160, 3).astype(np.float32) / 255.0


def _read_extension_source_tail_rgb(path):
    import numpy as np
    args = ["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0",
            "-vf", "scale=160:90,format=rgb24", "-f", "rawvideo", "pipe:1"]
    size = 160 * 90 * 3
    for seek in (["-sseof", "-2"], []):
        raw = subprocess.run(args[:3] + seek + args[3:], check=True,
                             capture_output=True, timeout=180).stdout
        if len(raw) >= 4 * size and len(raw) % size == 0:
            break
    if not raw or len(raw) % size:
        raise ValueError("Cannot inspect source tail")
    return np.frombuffer(raw[-4 * size:], dtype=np.uint8).reshape(-1, 90, 160, 3).astype(np.float32) / 255.0


def _transient_chroma_filters(tail, frames):
    """Correct only a global cast that returns to the source color in 1-4 frames."""
    import numpy as np
    if len(tail) < 4 or len(frames) < 8:
        return []
    # Four spatial regions guard against a moving colored object or a cut.
    def regions(images):
        rgb = images.reshape(len(images), 2, 45, 2, 80, 3).mean(axis=(2, 4))
        y = rgb @ np.array([0.299, 0.587, 0.114])
        return np.stack(((rgb[..., 2] - y) * 126.4,
                         (rgb[..., 0] - y) * 159.8), axis=-1)

    source = regions(tail)
    baseline = np.median(source, axis=0)
    if np.max(np.abs(source - baseline)) > 3:
        return []
    luma = np.array([0.299, 0.587, 0.114])
    reference = tail[-1] @ luma
    if reference.std() < 0.025:
        return []
    for frame in frames[:8]:
        current = frame @ luma
        if current.std() < 0.025 or np.corrcoef(reference.ravel(), current.ravel())[0, 1] < 0.85:
            return []
    delta = regions(frames[:8]) - baseline
    filters = []
    for i in range(5):
        if np.max(np.abs(delta[i:i + 3])) <= 4:
            return filters
        shift = np.median(delta[i], axis=(0, 1))
        amplitude = np.max(np.abs(shift))
        if amplitude < 5 or amplitude > 28 or np.max(np.abs(delta[i] - shift)) > 5:
            return []
        u, v = np.rint(-shift).astype(int)
        filters.append(f"lutyuv=u='clip(val+({u}),16,240)':v='clip(val+({v}),16,240)':enable='eq(n,{i})'")
    return []


def _v10_flash_plan(frames, source, label):
    """Locate an exposure-only opening glitch using the actual source end frame."""
    import numpy as np
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    means = (frames @ weights).mean(axis=(1, 2))
    reference_y = source @ weights
    source_mean = float(reference_y.mean())
    reference_std = float(reference_y.std())
    corrs = []
    for frame in frames:
        current_y = frame @ weights
        if min(reference_std, float(current_y.std())) < 0.01:
            corrs.append(0.0)
        else:
            corrs.append(float(np.corrcoef(reference_y.ravel(), current_y.ravel())[0, 1]))
    corrs = np.asarray(corrs, dtype=np.float32)
    peak = int(np.argmax(means[:min(6, len(means))]))
    first_excess = float(means[0] - source_mean)
    peak_excess = float(means[peak] - source_mean)
    print(
        f"[EROS EXTEND FLASH] {label}: v10 scan source={source_mean:.4f} "
        f"first_12={means[:12].round(4).tolist()} "
        f"corr={corrs[:12].round(3).tolist()}", flush=True,
    )
    if float(corrs[0]) < 0.92:
        return None
    residual = False
    if first_excess >= 0.032:
        start = 0
    elif (abs(first_excess) < 0.020 and peak in (1, 2, 3, 4)
          and peak_excess > 0.032
          and bool(np.all(corrs[:peak + 1] > 0.93))):
        start, residual = 1, True
    else:
        return None

    anchor = None
    # A bright three-frame plateau may still be part of a fading flash.
    # Only accept a recovered window at most 0.014 brighter than the source.
    # A slightly darker window is allowed for natural movement / darkening.
    for i in range(max(start + 1, peak + 1 if residual else 1),
                   min(11, len(means) - 2)):
        window = means[i:i + 3]
        window_delta = float(window.mean() - source_mean)
        if (float(np.max(np.abs(np.diff(window)))) >= 0.014
                or window_delta > 0.014 or window_delta < -0.035
                or float(corrs[i]) < 0.72):
            continue
        if max(float(means[k] - window.mean())
               for k in range(start, min(i, 7))) < 0.030:
            continue
        anchor = i
        break
    # v7-style isolated 1-frame flash followed immediately by a normal frame.
    if anchor is None and start == 0 and len(means) > 2:
        if (abs(float(means[1] - source_mean)) < 0.025
                and abs(float(means[2] - source_mean)) < 0.025
                and abs(float(means[1] - means[2])) < 0.018
                and float(corrs[1]) > 0.92
                and float(means[0] - means[1]) > 0.030):
            anchor = 1
    if anchor is None:
        return None

    offsets = []
    # TV-range YUV420p uses 219 luma codes per unit; do not touch U/V chroma.
    # Interpolate *exposure* only; never duplicate frames or change motion.
    for frame_i in range(start, anchor):
        fraction = (frame_i - start) / (anchor - start)
        target = source_mean * (1.0 - fraction) + float(means[anchor]) * fraction
        y_offset = int(round((target - float(means[frame_i])) * 219))
        if abs(y_offset) > 48:
            return None
        offsets.append(y_offset)
    return {
        "start": start, "anchor": anchor, "offsets": offsets,
        "source_mean": source_mean, "recovery_mean": float(means[anchor]),
    }


def _v11_fade_flash_plan(frames, source):
    """Detect a strongly source-correlated, 4-10 frame fading exposure flash.

    This is deliberately a narrow fallback to v10: normal motion or a new
    lighting condition must not be flattened simply to match mean luminance.
    """
    import numpy as np
    if len(frames) < 11:
        return None
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    means = (frames @ weights).mean(axis=(1, 2))
    reference = source @ weights
    source_mean = float(reference.mean())
    source_std = float(reference.std())
    if source_std < 0.01:
        return None

    corrs = []
    for frame in frames[:3]:
        current = frame @ weights
        if float(current.std()) < 0.01:
            return None
        corrs.append(float(np.corrcoef(reference.ravel(), current.ravel())[0, 1]))
    if not (
        float(means[0] - source_mean) >= 0.07
        and corrs[0] >= 0.955
        and corrs[1] >= 0.90
        and corrs[2] >= 0.74
    ):
        return None

    early_drops = np.diff(means[:5])
    if not (
        bool(np.all(early_drops < 0.012))
        and float(means[0] - means[2]) > 0.035
        and float(means[0] - means[4]) > 0.065
        and int(np.count_nonzero(early_drops < -0.006)) >= 3
        and float(np.max(early_drops)) < 0.009
    ):
        return None

    anchor = None
    for i in range(4, min(11, len(means) - 2)):
        window = means[i:i + 3]
        if (
            float(np.ptp(window)) > 0.018
            or abs(float(np.median(window) - source_mean)) > 0.035
            or float(means[i] - source_mean) > 0.021
            or float(means[i] - means[0]) > -0.065
            or bool(np.any(means[1:i] < means[i] - 0.028))
            or bool(np.any(np.diff(means[:i + 1]) > 0.014))
        ):
            continue
        anchor = i
        break
    if anchor is None:
        return None

    offsets = []
    for i in range(anchor):
        target = source_mean + (float(means[anchor]) - source_mean) * i / anchor
        offset = int(round((target - float(means[i])) * 219))
        if abs(offset) > 40:
            return None
        offsets.append(offset)
    print(
        f"[EROS EXTEND FLASH] v11 gradual fade confirmed: "
        f"source={source_mean:.4f} first_12={means[:12].round(4).tolist()} "
        f"first_corr={[round(c, 3) for c in corrs]} "
        f"anchor={anchor} offsets={offsets}",
        flush=True,
    )
    return {
        "start": 0, "anchor": anchor, "offsets": offsets,
        "source_mean": source_mean, "recovery_mean": float(means[anchor]),
    }



def _v12_slow_fade_flash_plan(frames, source):
    """ErosMax-specific 8-14 frame fade fallback for a source-matching exposure flash.

    Keep v10/v11 decisions unchanged. A scene transition or persistent
    lighting change must not be corrected: require high source correlation,
    sustained decay and a stabilized recovery near the source brightness.
    """
    import numpy as np
    if len(frames) < 15:
        return None
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    means = (frames @ weights).mean(axis=(1, 2))
    reference = source @ weights
    source_mean = float(reference.mean())
    if (
        float(reference.std()) < 0.025
        or float(means[0] - source_mean) < 0.085
        or float(np.min(means[:3]) - source_mean) < 0.065
    ):
        return None

    corrs = []
    for frame in frames[:16]:
        luminance = frame @ weights
        if float(luminance.std()) < 0.025:
            return None
        corrs.append(float(np.corrcoef(reference.ravel(), luminance.ravel())[0, 1]))
    # ErosMax can preserve the scene with a lower initial correlation (~0.90)
    # than MiniMax v11, while reaching ~0.95 by frames 4-8.
    if (
        min(corrs[:4]) < 0.88
        or max(corrs[2:8]) < 0.935
        or float(np.median(corrs[2:8])) < 0.91
    ):
        return None

    anchor = None
    for i in range(8, min(15, len(means) - 2)):
        window = means[i:i + 3]
        drops = np.diff(means[:i + 1])
        if not (
            float(np.ptp(window)) <= 0.021
            and abs(float(np.median(window) - source_mean)) <= 0.035
            and abs(float(means[i] - source_mean)) <= 0.030
            and float(means[0] - means[i]) >= 0.085
            and float(np.max(drops)) < 0.012
            and int(np.count_nonzero(drops < -0.006)) >= 5
            and float(np.min(corrs[:i + 1])) >= 0.86
            and float(np.mean(corrs[max(i - 2, 0):i + 1])) >= 0.89
        ):
            continue
        anchor = i
        break
    if anchor is None:
        return None

    offsets = []
    for i in range(anchor):
        target = source_mean + (float(means[anchor]) - source_mean) * i / anchor
        offset = int(round((target - float(means[i])) * 219))
        if abs(offset) > 40:
            return None
        offsets.append(offset)
    print(
        "[EROS EXTEND FLASH] v12 slow fade confirmed: "
        f"source={source_mean:.4f} first_18={means[:18].round(4).tolist()} "
        f"first_corr={[round(c, 3) for c in corrs]} "
        f"anchor={anchor} offsets={offsets}",
        flush=True,
    )
    return {
        "start": 0, "anchor": anchor, "offsets": offsets,
        "source_mean": source_mean, "recovery_mean": float(means[anchor]),
    }



def _v13_isolated_flash_plan(frames, source):
    """Conservative single-frame fallback for ErosMax continuity flashes.

    Requires the *same source scene* to continue: the first generated frame
    is overexposed, frames 1-4 are already close to the source brightness,
    and frame 0 remains structurally similar to both source and frame 1.
    Do not correct scene cuts, persistent relighting or normal camera motion.
    """
    import numpy as np
    if len(frames) < 6:
        return None

    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    reference = source @ weights
    initial = frames[0] @ weights
    recovered = frames[1] @ weights
    reference_mean = float(reference.mean())
    means = (frames[:6] @ weights).mean(axis=(1, 2))
    excess = float(means[0] - reference_mean)

    if (
        float(reference.std()) < 0.025
        or float(initial.std()) < 0.025
        or float(recovered.std()) < 0.025
        or not 0.085 <= excess <= 0.18
        or float(means[0] - means[1]) < 0.085
        or float(np.max(np.abs(means[1:5] - reference_mean))) > 0.026
        or float(np.ptp(means[1:5])) > 0.018
    ):
        return None

    # A real single-frame exposure glitch should affect all RGB channels,
    # not introduce a different-colored frame or new scene.
    channel_change = frames[0].mean(axis=(0, 1)) - frames[1].mean(axis=(0, 1))
    if (
        float(np.min(channel_change)) < 0.07
        or float(np.ptp(channel_change)) > 0.045
    ):
        return None

    source_y = reference.ravel()
    first_y = initial.ravel()
    next_y = recovered.ravel()
    source_corr_first = float(np.corrcoef(source_y, first_y)[0, 1])
    source_corr_next = float(np.corrcoef(source_y, next_y)[0, 1])
    first_next_corr = float(np.corrcoef(first_y, next_y)[0, 1])
    if (
        source_corr_first < 0.85
        or source_corr_next < 0.85
        or first_next_corr < 0.94
        or first_next_corr - max(source_corr_first, source_corr_next) < 0.025
    ):
        return None

    offset = int(round((reference_mean - float(means[0])) * 219))
    if not -40 <= offset <= -12:
        return None
    print(
        "[EROS EXTEND FLASH] v13 isolated frame confirmed: "
        f"source={reference_mean:.4f} first_6={means[:6].round(4).tolist()} "
        f"corr_source_first={source_corr_first:.3f} "
        f"corr_source_next={source_corr_next:.3f} "
        f"corr_first_next={first_next_corr:.3f} "
        f"anchor=1 offsets={[offset]}",
        flush=True,
    )
    return {
        "start": 0, "anchor": 1, "offsets": [offset],
        "source_mean": reference_mean, "recovery_mean": float(means[1]),
    }


def _extension_seam_filters(segment_path, original_path, geometry=None):
    frames = _probe_extension_start_rgb(segment_path, count=18, geometry=geometry)
    tail = _read_extension_source_tail_rgb(original_path)
    source = tail[-1]
    plan = _v10_flash_plan(frames, source, "standard")

    if plan is None:
        plan = _v11_fade_flash_plan(frames, source)

    if plan is None:
        plan = _v12_slow_fade_flash_plan(frames, source)

    if plan is None:
        plan = _v13_isolated_flash_plan(frames, source)


    filters = []
    if plan is not None:
        for i, offset in enumerate(plan["offsets"], start=plan["start"]):
            filters.append(f"lutyuv=y='clip(val+({offset}),16,235)':enable='eq(n,{i})'")
    return filters + _transient_chroma_filters(tail, frames)


def build_h3_extend_workflow(video_filename, prompt, length, skip_first_frames,
                             frame_load_cap, steps=DEFAULT_STEPS, seed=None,
                             optional_loras=None):
    if seed is None:
        seed = int.from_bytes(os.urandom(8), "big") % 10_000_000_000

    workflow = {
        "1": {
            "class_type": "VHS_LoadVideo",
            "inputs": {
                "video": video_filename,
                "force_rate": 24,
                "custom_width": 0,
                "custom_height": 0,
                "frame_load_cap": frame_load_cap,
                "skip_first_frames": skip_first_frames,
                "select_every_nth": 1,
                "format": "AnimateDiff",
            },
        },
        "2": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": GENERATION_MODEL, "weight_dtype": "default"},
        },
        "3": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": TEXT_ENCODER, "type": "minimax", "device": "default"},
        },
        "4": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": VIDEO_VAE},
        },
        "5": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": AUDIO_VAE},
        },
        "6": {
            "class_type": "MiniMaxH3EncodeAVPatched",
            "inputs": {
                "vae": ["4", 0],
                "images": ["1", 0],
                "audio_vae": ["5", 0],
                "audio": ["1", 2],
            },
        },
        "7": {
            "class_type": "MiniMaxH3VideoExtendPatched",
            "inputs": {
                "clip": ["3", 0],
                "vae": ["4", 0],
                "context_latent": ["6", 0],
                "audio_vae": ["5", 0],
                "prompt": prompt,
                "length": length,
                "context_frames": 4,
                "pin_last_frame": True,
            },
        },
        "8": {
            "class_type": "MiniMaxH3SigmaShift",
            "inputs": {
                "model": ["2", 0],
                "shift_video": DEFAULT_SHIFT_VIDEO,
                "shift_audio": DEFAULT_SHIFT_AUDIO,
            },
        },
        "10": {
            "class_type": "KSamplerSelect",
            "inputs": {"sampler_name": "res_multistep"},
        },
        "11": {
            "class_type": "BasicScheduler",
            "inputs": {
                "model": ["8", 0],
                "scheduler": "simple",
                "steps": steps,
                "denoise": 1.0,
            },
        },
        "12": {
            "class_type": "BasicGuider",
            "inputs": {"model": ["8", 0], "conditioning": ["7", 0]},
        },
        "13": {
            "class_type": "RandomNoise",
            "inputs": {"noise_seed": seed},
        },
        "14": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["13", 0],
                "guider": ["12", 0],
                "sampler": ["10", 0],
                "sigmas": ["11", 0],
                "latent_image": ["7", 1],
            },
        },
        "15": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["14", 0], "vae": ["4", 0]},
        },
        "16": {
            "class_type": "VAEDecodeAudio",
            "inputs": {"samples": ["14", 0], "vae": ["5", 0]},
        },
        "17": {
            "class_type": "CreateVideo",
            "inputs": {"images": ["15", 0], "audio": ["16", 0], "fps": 24, "bit_depth": 8},
        },
        "18": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["17", 0],
                "filename_prefix": f"video/H3_Extend_{uuid.uuid4().hex}",
                "format": "mp4",
                "codec": "h264",
            },
        },
    }

    apply_optional_lora(workflow, optional_loras)

    return workflow



def h3_extend_generate(job_input):
    import json
    import tempfile
    ensure_comfyui()
    prompt = str(job_input.get("prompt", "")).strip()
    if not prompt:
        raise ValueError("Missing input.prompt.")
    seconds = int(job_input.get("extend_seconds", 5))
    if seconds not in (3, 5, 8, 10):
        raise ValueError("ErosMax extension supports 3, 5, 8 or 10 seconds.")
    video_url = job_input.get("video_url")
    video_b64 = job_input.get("video")
    if not video_url and not video_b64:
        raise ValueError("Missing input.video or input.video_url.")
    with tempfile.TemporaryDirectory(prefix="eros_extend_") as temp_dir:
        if video_url:
            from urllib.parse import urlparse
            parsed = urlparse(video_url)
            if parsed.scheme != "https" or not parsed.hostname:
                raise ValueError("input.video_url must be an HTTPS URL.")
            response = requests.get(video_url, timeout=90)
            response.raise_for_status()
            video_bytes = response.content
        else:
            video_bytes = base64.b64decode(str(video_b64).split(",")[-1], validate=True)
        if not video_bytes or len(video_bytes) > 100 * 1024 * 1024:
            raise ValueError("Input video must be 1-100 MiB.")
        job_id = uuid.uuid4().hex
        filename = f"eros_extend_{job_id}.mp4"
        input_path = os.path.join(COMFYUI_DIR, "input", filename)
        os.makedirs(os.path.dirname(input_path), exist_ok=True)
        try:
            with open(input_path, "wb") as file:
                file.write(video_bytes)
            info = _probe_video(input_path)
            if info["duration"] <= 0 or info["duration"] > 120:
                raise ValueError("Input video duration must be 0-120 seconds.")
            if info["width"] % 2 or info["height"] % 2:
                raise ValueError("Input video width and height must both be even for H.264 output.")
            # Keep the original MP4 intact. Align the temporary model input
            # using edge-smear. Large sources also fit the 24GB inference budget.
            model_filename = filename
            model_info = info
            plan = None
            # VHS_LoadVideo expects an audio stream even when the source MP4 is
            # legitimately video-only. Add a silent AAC track by stream-copying
            # the video. The original input is left untouched for final concat.
            audio_filename = f"eros_extend_audio_{job_id}.mp4"
            audio_path = os.path.join(COMFYUI_DIR, "input", audio_filename)
            if not info["has_audio"]:
                _add_silent_audio_to_h3_extend_source(
                    input_path, audio_path, info["duration"]
                )
                model_filename = audio_filename
                model_info = _probe_video(audio_path)
                if not model_info["has_audio"]:
                    raise RuntimeError("Silent-audio mux did not add an audio stream.")
            expected = _h3_extend_aligned_size(info["width"], info["height"])
            if expected != (info["width"], info["height"]):
                aligned_filename = f"eros_extend_align_{job_id}.mp4"
                aligned_path = os.path.join(COMFYUI_DIR, "input", aligned_filename)
                model_input_path = os.path.join(
                    COMFYUI_DIR, "input", model_filename
                )
                plan = _pad_h3_extend_source(
                    model_input_path, aligned_path, info["width"], info["height"]
                )
                model_filename = aligned_filename
                model_info = _probe_video(aligned_path)
                if (model_info["width"], model_info["height"]) != expected:
                    raise RuntimeError("Temporary ErosMax aligned video has unexpected dimensions.")
            frame_cap = min(81, max(2, model_info["frames"]))
            skip = max(0, model_info["frames"] - frame_cap)
            seed = int(job_input.get("seed", int.from_bytes(os.urandom(8), "big") % 10_000_000_000))
            workflow = build_h3_extend_workflow(model_filename, prompt, {3: 76, 5: 124, 8: 196, 10: 244}[seconds], skip, frame_cap, steps=8, seed=seed, optional_loras=optional_lora(job_input))
            prompt_id = queue_prompt(workflow)
            record = wait_for_result(prompt_id)
            outputs = [item for item in extract_outputs(record) if item["filename"].lower().endswith(".mp4")]
            if not outputs:
                # Test-only diagnostics: capture the actual ComfyUI output structure.
                # Do not include input video bytes or prompt text in the error.
                node_outputs = record.get("outputs", {})
                diagnostics = {
                    "prompt_id": prompt_id,
                    "comfy_status": record.get("status", {}).get("status_str"),
                    "messages": [
                        {"event": event, "details": (
                            {k: v for k, v in details.items()
                             if k in ("node_id", "node_type", "exception_type", "exception_message")}
                            if isinstance(details, dict) else str(details)[:300]
                        )}
                        for event, details in record.get("status", {}).get("messages", [])[-12:]
                    ],
                    "output_nodes": {
                        str(node_id): {
                            "keys": list(value.keys()) if isinstance(value, dict) else [],
                            "files": [
                                {"key": key, "filename": item.get("filename"), "type": item.get("type")}
                                for key in ("videos", "gifs", "images")
                                for item in ((value.get(key) or []) if isinstance(value, dict) else [])
                                if isinstance(item, dict)
                            ][:10],
                        }
                        for node_id, value in node_outputs.items()
                    },
                    "extracted_files": extract_outputs(record),
                }
                print("[ErosMax] Extension missing MP4: " + json.dumps(diagnostics, ensure_ascii=False)[:12000], flush=True)
                raise RuntimeError("Extension completed without MP4 output. Diagnostics: " + json.dumps(diagnostics, ensure_ascii=False)[:9000])
            segment = outputs[-1]
            segment_b64 = download_output(segment)
            segment_path = os.path.join(temp_dir, "segment.mp4")
            with open(segment_path, "wb") as file:
                file.write(base64.b64decode(segment_b64))
            flash_requested = job_input.get("extension_flash_repair", False) is True
            seam_filters = []
            if flash_requested:
                try:
                    seam_filters = _extension_seam_filters(segment_path, input_path, plan)
                except Exception as exc:
                    print(f"[EROS EXTEND FLASH] analysis skipped: {exc}", flush=True)
            combined = os.path.join(temp_dir, "extended.mp4")
            if plan is not None or seam_filters:
                try:
                    _concat_extended_video_onepass(
                        input_path, segment_path, combined, plan, seam_filters
                    )
                except (subprocess.CalledProcessError, RuntimeError) as exc:
                    print(f"[EROS EXTEND ALIGN] one-pass concat fallback: {exc}", flush=True)
                    seam_filters = []
                    fallback_segment = segment_path
                    if plan:
                        fallback_segment = os.path.join(temp_dir, "segment_fallback.mp4")
                        _crop_h3_extend_segment(segment_path, fallback_segment,
                                                info["width"], info["height"], plan)
                    _concat_extended_video(input_path, fallback_segment, combined)
            else:
                _concat_extended_video(input_path, segment_path, combined)
            # Standard ErosMax extension can return a small authenticated R2
            # receipt instead of a large base64 MP4. Reuse the proven H3
            # Extender staging transport; original output quality is unchanged.
            output_upload = job_input.get("output_upload")
            if output_upload is not None:
                from extender_r2_io import upload_r2_output
                receipt = upload_r2_output(combined, output_upload)
                print(
                    "[EROS EXTEND R2] uploaded video bytes="
                    + str(receipt["bytes"]),
                    flush=True,
                )
                result = {
                    "status": "ok", "mode": "extend", "checkpoint": GENERATION_MODEL,
                    "prompt_id": prompt_id,
                    "flash_repair_requested": flash_requested,
                    "flash_repair_applied": bool(seam_filters),
                    "r2_upload": receipt, "outputs": [],
                }
                # The optional flash A/B comparison needs its own signed
                # one-object R2 upload; never send a second base64 MP4.
                if (job_input.get("extension_compare_flash") is True
                        and flash_requested and bool(seam_filters)):
                    comparison_upload = job_input.get("comparison_output_upload")
                    if comparison_upload is not None:
                        try:
                            raw_combined = os.path.join(temp_dir, "extended_no_flash.mp4")
                            _concat_extended_video_onepass(
                                input_path, segment_path, raw_combined, plan
                            )
                            result["comparison_r2_upload"] = upload_r2_output(
                                raw_combined, comparison_upload
                            )
                            print(
                                "[EROS EXTEND R2] flash comparison uploaded bytes="
                                + str(result["comparison_r2_upload"]["bytes"]),
                                flush=True,
                            )
                        except Exception as exc:
                            # The corrected primary video has already been
                            # uploaded; optional comparison must not lose it.
                            print(
                                "[EROS EXTEND R2] flash comparison unavailable: "
                                + str(exc), flush=True
                            )
                return result
            # RunPod's job-done API rejects oversized JSON even after the
            # GPU job succeeds. Fail explicitly BEFORE base64 encoding so a
            # completed job never silently loses its MP4.
            MAX_RUNPOD_INLINE_RESULT_BYTES = 19_500_000
            MAX_RUNPOD_INLINE_MP4_BYTES = 14_000_000
            if os.path.getsize(combined) > MAX_RUNPOD_INLINE_MP4_BYTES:
                raise RuntimeError(
                    "ErosMax output exceeds 14 MB inline limit; "
                    "enable R2 direct output for full-quality video."
                )
            with open(combined, "rb") as file:
                result_b64 = base64.b64encode(file.read()).decode("ascii")
            returned_outputs = [{
                "type": "videos",
                "filename": f"ErosMax_Extended_{job_id}.mp4",
                "data": result_b64,
            }]
            # Optional A/B comparison of the same inferred segment: no extra
            # GPU inference. Keep the primary video if the second file is too
            # large for RunPod's inline job result.
            if (job_input.get("extension_compare_flash", False) is True
                    and flash_requested and bool(seam_filters)):
                try:
                    raw_combined = os.path.join(temp_dir, "extended_no_flash.mp4")
                    _concat_extended_video_onepass(input_path, segment_path, raw_combined, plan)
                    with open(raw_combined, "rb") as file:
                        raw_b64 = base64.b64encode(file.read()).decode("ascii")
                    if len(result_b64) + len(raw_b64) + 4096 <= MAX_RUNPOD_INLINE_RESULT_BYTES:
                        returned_outputs.append({
                            "type": "videos",
                            "filename": f"ErosMax_Extended_NO_FLASH_{job_id}.mp4",
                            "data": raw_b64,
                        })
                    else:
                        print("[EROS EXTEND FLASH] A/B skipped: inline result safety limit 19.5MB", flush=True)
                except Exception as exc:
                    print(f"[EROS EXTEND FLASH] A/B unavailable: {exc}", flush=True)
            if len(result_b64) + 4096 > MAX_RUNPOD_INLINE_RESULT_BYTES:
                print("[EROS EXTEND RETURN] primary video exceeds inline 19.5MB safety margin", flush=True)
            return {
                "status": "ok", "mode": "extend", "checkpoint": GENERATION_MODEL, "prompt_id": prompt_id,
                "flash_repair_requested": flash_requested,
                "flash_repair_applied": bool(seam_filters),
                "outputs": returned_outputs,
            }
        finally:
            if os.path.isfile(input_path):
                os.remove(input_path)
            aligned_path = os.path.join(COMFYUI_DIR, "input", f"eros_extend_align_{job_id}.mp4")
            if os.path.isfile(aligned_path):
                os.remove(aligned_path)
            audio_path = os.path.join(COMFYUI_DIR, "input", f"eros_extend_audio_{job_id}.mp4")
            if os.path.isfile(audio_path):
                os.remove(audio_path)



def h3_extender_probe():
    """Report actual installed ComfyUI node sockets; never queue a GPU job."""
    from h3_extender_poc import summarize_comfy_contract
    ensure_comfyui()
    response = requests.get(f"{COMFYUI_URL}/object_info", timeout=90)
    response.raise_for_status()
    return summarize_comfy_contract(response.json())


def h3_extender_generate(job_input):
    """Production one-clip v3.0.14 Extender with source geometry preservation."""
    import glob
    import tempfile
    from h3_extender_poc import build_workflow, continuation_frame_plan
    from extender_r2_io import download_r2_source, upload_r2_output

    prompt = str(job_input.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("Missing input.prompt.")
    seconds = int(job_input.get("extend_seconds", 5))
    if seconds != 5:
        raise ValueError("Extender PoC is limited to a single 5-second continuation.")

    video_url = job_input.get("video_url")
    video_b64 = job_input.get("video")
    output_upload = job_input.get("output_upload")
    if not video_url and not video_b64:
        raise ValueError("Missing input.video or input.video_url.")

    contract = h3_extender_probe()
    if contract["missing"]:
        raise RuntimeError("Missing Extender PoC nodes: " + ", ".join(contract["missing"]))

    job_id = uuid.uuid4().hex
    filename = f"eros_h3_extender_poc_{job_id}.mp4"
    output_prefix = f"ErosH3Extender_PoC_{job_id}"
    input_path = os.path.join(COMFYUI_DIR, "input", filename)
    aligned_path = None
    audio_path = None
    try:
        os.makedirs(os.path.dirname(input_path), exist_ok=True)
        if video_url:
            # Studio passes a signed R2 GET. Stream with a hard size cap and
            # reject arbitrary hosts/redirects to avoid worker-side SSRF.
            download_r2_source(video_url, input_path)
        else:
            video_bytes = base64.b64decode(str(video_b64).split(",")[-1], validate=True)
            if not 16 <= len(video_bytes) <= 100 * 1024 * 1024:
                raise ValueError("Input video must be 16 bytes to 100 MiB.")
            with open(input_path, "wb") as handle:
                handle.write(video_bytes)

        meta = _probe_video(input_path)
        if not (0 < float(meta["duration"]) <= 120):
            raise ValueError("Source video must be 0-120 seconds.")
        # The Extender node requires a 32-pixel canvas. Align only the
        # inference input; preserve the source MP4 and restore the *complete*
        # generated movie to the exact source dimensions before returning it.
        source_w, source_h = int(meta["width"]), int(meta["height"])
        model_path = input_path
        if not meta["has_audio"]:
            audio_path = os.path.join(
                COMFYUI_DIR, "input", f"eros_extender_audio_{job_id}.mp4"
            )
            _add_silent_audio_to_h3_extend_source(
                input_path, audio_path, meta["duration"]
            )
            model_path = audio_path
        geometry = _h3_extend_geometry(source_w, source_h)
        needs_alignment = (
            geometry["width"] != source_w or geometry["height"] != source_h
        )
        if needs_alignment:
            aligned_path = os.path.join(
                COMFYUI_DIR, "input", f"eros_extender_align_{job_id}.mp4"
            )
            _pad_h3_extend_source(
                model_path, aligned_path, source_w, source_h
            )
            model_path = aligned_path
        model_meta = _probe_video(model_path)
        if (model_meta["width"], model_meta["height"]) != (
            geometry["width"], geometry["height"]
        ):
            raise RuntimeError("Extender input alignment returned unexpected dimensions.")
        seed = int(job_input.get("seed", 123456))
        context_length = int(job_input.get("context_length", 5))
        frame_plan = continuation_frame_plan(seconds, context_length)
        # Existing ErosMax library downloader validates the R2 host, SHA-256,
        # safetensors structure and per-item strength before returning filenames.
        # Preserve user-specified LoRA order. The Extender node itself applies
        # these model-only patches per clip; do not chain global LoraLoader nodes.
        resolved_loras = optional_lora(job_input)
        workflow = build_workflow(
            video_filename=os.path.basename(model_path),
            prompt=prompt,
            width=model_meta["width"],
            height=model_meta["height"],
            seed=seed,
            model_filename=GENERATION_MODEL,
            clip_filename=TEXT_ENCODER,
            video_vae_filename=VIDEO_VAE,
            audio_vae_filename=AUDIO_VAE,
            seconds=seconds,
            context_length=context_length,
            steps=8,
            filename_prefix=output_prefix,
            loras=resolved_loras,
        )
        print(
            f"[EROS EXTENDER POC] native VIDEO; ref2va; Motion Context ON; "
            f"context={context_length}; native_frames={frame_plan['native_frames']}; "
            f"expected_visible_frames={frame_plan['visible_frames']}; "
            f"source={source_w}x{source_h}; "
            f"model={model_meta['width']}x{model_meta['height']}; "
            f"seed={seed}; loras={len(resolved_loras)}",
            flush=True,
        )
        prompt_id = queue_prompt(workflow)
        record = wait_for_result(prompt_id, timeout=DEFAULT_TIMEOUT)

        # Extender Final Decode reports custom h3_video UI metadata rather
        # than the standard SaveVideo videos[] array. Its documented full_batch
        # path writes the final file into the normal ComfyUI output directory.
        candidates = glob.glob(os.path.join(
            COMFYUI_DIR, "output", output_prefix + "*.mp4"
        ))
        if not candidates:
            node_keys = {
                str(node_id): list(value.keys()) if isinstance(value, dict) else []
                for node_id, value in (record.get("outputs") or {}).items()
            }
            raise RuntimeError(
                "Extender PoC completed without an output MP4. "
                f"ComfyUI output keys: {node_keys}"
            )
        final_path = max(candidates, key=os.path.getmtime)
        if needs_alignment:
            generated_meta = _probe_video(final_path)
            if (generated_meta["width"], generated_meta["height"]) != (
                geometry["width"], geometry["height"]
            ):
                raise RuntimeError(
                    "Extender produced unexpected aligned output dimensions."
                )
            restored_path = os.path.join(
                COMFYUI_DIR, "output", output_prefix + "_native.mp4"
            )
            # Retain source audio when present. The Extender's full-batch
            # final video includes the original source and its continuation.
            _crop_h3_extend_segment(
                final_path, restored_path, source_w, source_h, geometry
            )
            final_path = restored_path
        result = {
            "status": "ok",
            "mode": "h3_extender_poc", "checkpoint": GENERATION_MODEL,
            "source_resolution": [source_w, source_h],
            "output_resolution": [source_w, source_h],
            "prompt_id": prompt_id,
            "node_revision": contract["upstream_sha"],
            "context_length": context_length,
            "frame_plan": frame_plan,
            "lora_count": len(resolved_loras),
        }
        if output_upload is not None:
            # Output is sent directly to one presigned R2 staging key.
            # The RunPod result contains only a small signed receipt;
            # no R2 secrets or signed URLs are returned.
            result["r2_upload"] = upload_r2_output(final_path, output_upload)
            result["outputs"] = []
            print("[EROS EXTENDER R2] uploaded video bytes="
                  + str(result["r2_upload"]["bytes"]), flush=True)
        else:
            # Legacy direct-RunPod tests remain compatible if the new
            # Preview feature flag is OFF; keep the old 14MB safety cap.
            if os.path.getsize(final_path) > 14_000_000:
                raise RuntimeError("Extender inline result exceeds 14 MB; "
                                   "enable the Studio R2 direct-output Preview")
            with open(final_path, "rb") as handle:
                data = handle.read()
            result["outputs"] = [{
                "type": "videos",
                "filename": output_prefix + ".mp4",
                "data": base64.b64encode(data).decode("ascii"),
            }]
        return result
    finally:
        for temporary in (input_path, aligned_path, audio_path):
            if temporary and os.path.isfile(temporary):
                os.remove(temporary)


def handler(job):
    job_input = job.get("input", {})
    action = job_input.get("action", "h3_generate")

    try:
        if action == "health":
            ensure_comfyui()
            return {"status": "ok", "message": "ComfyUI is running", "eros_extend_revision": "v13-isolated-flash-preview", "eros_model_revision": "v1.0-" + HYBRID_VARIANT, "model_filename": GENERATION_MODEL, "ref2va_model": GENERATION_MODEL, "extension_model": GENERATION_MODEL, "system_stats": requests.get(f"{COMFYUI_URL}/system_stats", timeout=30).json()}
        if action == "eros_ref2va_check":
            from eros_ref2va import check
            ensure_comfyui()
            return check(
                comfyui_dir=COMFYUI_DIR,
                comfyui_url=COMFYUI_URL,
                model=GENERATION_MODEL,
                clip=TEXT_ENCODER,
                video_vae=VIDEO_VAE,
                audio_vae=AUDIO_VAE,
            )
        if action == "eros_ref2va_generate":
            from eros_ref2va import generate
            return generate(
                job_input,
                comfyui_dir=COMFYUI_DIR,
                model=GENERATION_MODEL,
                clip=TEXT_ENCODER,
                video_vae=VIDEO_VAE,
                audio_vae=AUDIO_VAE,
                ensure_comfyui=ensure_comfyui,
                upload_image=upload_image,
                queue_prompt=queue_prompt,
                wait_for_result=wait_for_result,
                extract_outputs=extract_outputs,
                download_output=download_output,
                resolve_loras=optional_lora,
            )
        if action == "h3_check":
            return h3_check()
        if action == "h3_extend_generate":
            return h3_extend_generate(job_input)
        if action == "h3_extender_probe":
            return h3_extender_probe()
        if action == "h3_extender_generate":
            return h3_extender_generate(job_input)
        if action == "cache_check":
            return cache_check()
        if action in {"h3_generate", "h3_i2v_generate", "h3_first_last_generate", "generate"}:
            return h3_generate(job_input)
        if action in {"h3_t2v_generate", "t2v_generate"}:
            return h3_t2v_generate(job_input)
        raise ValueError(f"Unsupported action: {action}")
    except Exception as exc:
        print(f"[ErosMax] ERROR: {exc}", flush=True)
        return {"status": "error", "error": str(exc)}


if __name__ == "__main__":
    ensure_models()
    start_comfyui()
    wait_for_comfyui()
    print("[ErosMax] revision=v13-isolated-flash-preview; flash=v10+v11 Y-only; Preview opt-in", flush=True)
    print("[ErosMax] Starting RunPod Serverless handler...", flush=True)
    runpod.serverless.start({"handler": handler})
