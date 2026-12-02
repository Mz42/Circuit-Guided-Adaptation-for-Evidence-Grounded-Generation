"""Run the revised normalized EAP-IG selection on the second Modal account.

Inputs and outputs live in the account-local ``raft-eap-second`` volume.
Create the ``huggingface`` secret in that account before launching.
"""
import os
import subprocess
from pathlib import Path

import modal

app = modal.App("raft-normalized-eap")
volume = modal.Volume.from_name("raft-eap-second", create_if_missing=False)
secrets = [modal.Secret.from_name("huggingface")]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch==2.8.0",
        "transformer_lens==2.18.0",
        "transformers==4.57.6",
        "peft==0.17.1",
        "accelerate>=1.1",
        "datasets==3.6.0",
        "pyarrow==17.0.0",
        "safetensors",
        "matplotlib",
        "sentencepiece",
        "protobuf",
    )
    .add_local_file(
        "RAFT/circuit_analysis/aws/raft_eap_aws.py",
        remote_path="/root/raft_eap_aws.py",
    )
)


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=8 * 60 * 60,
    volumes={"/mnt/eap": volume},
    secrets=secrets,
)
def run_eap():
    os.environ["HF_HOME"] = "/mnt/eap/cache/huggingface"
    os.environ["TRANSFORMERS_CACHE"] = "/mnt/eap/cache/huggingface"
    os.environ["HF_DATASETS_CACHE"] = "/mnt/eap/cache/huggingface/datasets"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    root = Path("/mnt/eap")
    adapter = root / "inputs" / "adapter"
    calibration = root / "inputs" / "calibration_pool_1500.json"
    output = root / "outputs" / "raft_circuitlora_eap_normalized_v2"
    output.mkdir(parents=True, exist_ok=True)
    if not adapter.joinpath("adapter_config.json").exists():
        raise FileNotFoundError(adapter)
    if not calibration.exists():
        raise FileNotFoundError(calibration)
    cmd = [
        "python", "/root/raft_eap_aws.py",
        "--adapter", str(adapter),
        "--calibration", str(calibration),
        "--out", str(output),
        "--per-category", "64",
        "--selection", "normalized",
        "--corruption", "gold_docs",
        "--max-tokens", "900",
        "--top-k", "8",
    ]
    print("EAP_START", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    volume.commit()
    print("EAP_DONE", output, flush=True)


@app.local_entrypoint()
def main():
    print(run_eap.remote())
