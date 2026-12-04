"""Detached Modal launcher for the corrected PubMedQA EAP-IG rerun."""
from pathlib import Path
import os
import subprocess
import modal

app = modal.App("pubmedqa-eap-corrected-v1")
volume = modal.Volume.from_name("raft-eap-second", create_if_missing=False)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "graphviz", "libgraphviz-dev")
    .pip_install(
        "torch==2.8.0", "transformer_lens==2.18.0", "transformers==4.57.6",
        "peft==0.17.1", "accelerate>=1.1", "safetensors", "sentencepiece",
        "protobuf", "matplotlib", "numpy<2", "scipy<1.14",
        "datasets==3.6.0", "pyarrow==17.0.0",
    )
    .add_local_file("RAFT/pubmedqa_eap_rerun_handoff/raft_eap_aws_corrected.py", remote_path="/root/raft_eap_aws_corrected.py")
    .add_local_file("RAFT/pubmedqa_eap_rerun_handoff/eap_calibration.json", remote_path="/root/eap_calibration.json")
)

@app.function(
    image=image, gpu="A100-80GB", timeout=8 * 60 * 60, retries=3,
    volumes={"/mnt/eap": volume}, secrets=[modal.Secret.from_name("HF_TOKEN")],
)
def run():
    root = Path("/mnt/eap")
    os.environ["HF_HOME"] = str(root / "cache" / "huggingface")
    os.environ["TRANSFORMERS_CACHE"] = str(root / "cache" / "huggingface")
    os.environ["HF_DATASETS_CACHE"] = str(root / "cache" / "huggingface" / "datasets")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    adapter = root / "outputs" / "pubmedqa_standard_lora_v1" / "adapter"
    output = root / "outputs" / "pubmedqa_eap_corrected_v1"
    if not (adapter / "adapter_config.json").exists():
        raise FileNotFoundError(f"Missing Standard LoRA adapter: {adapter}")
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "python", "/root/raft_eap_aws_corrected.py",
        "--adapter", str(adapter), "--calibration", "/root/eap_calibration.json",
        "--out", str(output), "--per-category", "0", "--selection", "normalized",
        "--corruption", "gold_docs", "--max-tokens", "2048", "--top-k", "8",
    ], check=True)
    volume.commit()
    print(f"CORRECTED_EAP_DONE {output}", flush=True)

@app.local_entrypoint()
def main():
    print(run.spawn().object_id, flush=True)
