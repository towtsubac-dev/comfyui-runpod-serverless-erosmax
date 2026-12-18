"""Pinned Hybrid checkpoints. Only the selected weight is added to each image."""
from pathlib import Path
from typing import NamedTuple


class Weight(NamedTuple):
    repo: str
    revision: str
    remote: str
    size: int
    sha256: str

    @property
    def name(self):
        return Path(self.remote).name


WEIGHTS = {
    "hybrid-int8": Weight(
        "TenStrip/10Eros-Max",
        "86b73ae46fe21a583d142b6d41d3889ad324d5ee",
        "10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors",
        22893198448,
        "776194990379ecaf81f8c56925164894f78f3ab27d905c23d85c1164f20ec5bc",
    ),
    "learned-hq": Weight(
        "LokkenJP/TenEros_Max_optimized_learned",
        "44e66ba73014518a65b0701c461ab17346062570",
        "ErosMax_v1_hybrid/10Eros_Max_8stepTurbo_v1.0_hybrid_activation_learned_HQ.safetensors",
        17921480246,
        "42d1e0f0e68a6ed744442d01d28ccc01a125271dbadbb9a54b11ca42c3bb1c05",
    ),
}


def verify(path, weight):
    import hashlib
    if path.stat().st_size != weight.size:
        raise ValueError(f"Invalid size for {weight.name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != weight.sha256:
            raise ValueError(f"Invalid SHA-256 for {weight.name}")


if __name__ == "__main__":
    import sys
    from huggingface_hub import hf_hub_download

    asset = WEIGHTS[sys.argv[1]]
    target = Path("/verified")
    target.mkdir(exist_ok=True)
    source = Path(hf_hub_download(asset.repo, asset.remote, revision=asset.revision,
                                  local_dir="/tmp/hybrid"))
    verify(source, asset)
    source.replace(target / asset.name)
    print(f"Verified {asset.name} {asset.sha256}", flush=True)
