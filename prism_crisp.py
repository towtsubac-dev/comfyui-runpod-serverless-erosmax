"""PRISM Comfy trial. Keep the production worker and its audio path intact."""
import time

MODEL = "minimax_h3_crispvae_enc_int8_convrot.safetensors"
LOADER = "MiniMaxH3CrispVAELoader"


def use_crisp(workflow, original):
    for node in workflow.values():
        if node.get("class_type") == "VAELoader" and node["inputs"].get("vae_name") == original:
            node["class_type"] = LOADER
            node["inputs"]["vae_name"] = MODEL


if __name__ == "__main__":
    import handler as base

    base.ensure_models()
    base.start_comfyui()
    base.wait_for_comfyui()
    submit = base.queue_prompt

    def queue(workflow):
        use_crisp(workflow, base.VIDEO_VAE)
        return submit(workflow)

    base.queue_prompt = queue

    def handle(job):
        start = time.monotonic()
        result = base.handler(job)
        if isinstance(result, dict):
            result["worker_seconds"] = round(time.monotonic() - start, 2)
            if job["input"].get("action") == "health":
                nodes = base.requests.get(f"{base.COMFYUI_URL}/object_info/{LOADER}", timeout=30).json()
                result["crisp_ready"] = MODEL in nodes[LOADER]["input"]["required"]["vae_name"][0]
        return result

    base.runpod.serverless.start({"handler": handle})
