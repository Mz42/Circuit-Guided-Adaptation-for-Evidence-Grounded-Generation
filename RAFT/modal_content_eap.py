"""Modal runner for category-stratified RAFT EAP-IG attribution.

Runs the existing EAP-IG implementation once per content stratum, sequentially
on one A100, with persistent outputs and resume support in the Modal volume.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal


APP_NAME = "raft-content-eap"
VOLUME_NAME = "raft-eap-second"
CATEGORIES = [
    "comparison_like",
    "lookup_entity_or_phrase",
    "lookup_numeric_or_date",
    "yes_no",
]

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)
secrets = [modal.Secret.from_name("HF_TOKEN")]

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
    .add_local_file(
        "RAFT/calibration/calibration_pool_content_balanced512.json",
        remote_path="/root/calibration_pool_content_balanced512.json",
    )
)


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=8 * 60 * 60,
    volumes={"/mnt/eap": volume},
    secrets=secrets,
)
def run_content_eap():
    os.environ["HF_HOME"] = "/mnt/eap/cache/huggingface"
    os.environ["TRANSFORMERS_CACHE"] = "/mnt/eap/cache/huggingface"
    os.environ["HF_DATASETS_CACHE"] = "/mnt/eap/cache/huggingface/datasets"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    root = Path("/mnt/eap")
    adapter = root / "inputs" / "adapter"
    if not adapter.joinpath("adapter_config.json").exists():
        raise FileNotFoundError(f"Missing adapter: {adapter}")

    rows = json.loads(Path("/root/calibration_pool_content_balanced512.json").read_text())
    output_root = root / "outputs" / "raft_content_eap"
    output_root.mkdir(parents=True, exist_ok=True)
    print(f"CONTENT_EAP_START categories={CATEGORIES} n={len(rows)}", flush=True)

    for category in CATEGORIES:
        subset = [
            row for row in rows
            if row["content_categories"]["primary"] == category
        ]
        if len(subset) != 128:
            raise ValueError(f"Expected 128 rows for {category}, found {len(subset)}")
        subset_path = Path("/tmp") / f"calibration_{category}.json"
        subset_path.write_text(json.dumps(subset))
        out = output_root / category
        out.mkdir(parents=True, exist_ok=True)
        cmd = [
            "python", "/root/raft_eap_aws.py",
            "--adapter", str(adapter),
            "--calibration", str(subset_path),
            "--out", str(out),
            "--per-category", "0",
            "--selection", "normalized",
            "--corruption", "gold_docs",
            "--max-tokens", "900",
            "--top-k", "8",
        ]
        print(f"CONTENT_EAP_CATEGORY_START category={category} command={' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
        volume.commit()
        print(f"CONTENT_EAP_CATEGORY_DONE category={category} output={out}", flush=True)

    print(f"CONTENT_EAP_DONE output={output_root}", flush=True)


@app.local_entrypoint()
def main():
    print(run_content_eap.remote())
