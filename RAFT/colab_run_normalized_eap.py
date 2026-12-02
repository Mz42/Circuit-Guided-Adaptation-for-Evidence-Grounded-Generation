"""Launch the revised, category-balanced normalized EAP-IG run in Colab.

Run after mounting Drive and copying ``circuit_analysis/aws/raft_eap_aws.py``
to ``/content/raft_eap_aws.py``. The script uses training-only calibration
examples and writes resumable outputs to Drive.
"""
import subprocess
import sys
from pathlib import Path

DRIVE = "/content/drive/MyDrive/RAFT_CircuitLoRA"
calibration_candidates = [
    f"{DRIVE}/calibration/calibration_pool_1500.json",
    f"{DRIVE}/calibration_pool_1500.json",
    "/content/drive/MyDrive/ContrastLoRA/code/RAFT/calibration/calibration_pool_1500.json",
    "/content/drive/MyDrive/ContrastLoRA/raft/calibration.json",
]
calibration = next((p for p in calibration_candidates if Path(p).exists()), None)
if calibration is None:
    raise FileNotFoundError("Upload calibration_pool_1500.json to Drive; checked: " + ", ".join(calibration_candidates))
subprocess.run([
    sys.executable,
    "/content/raft_eap_aws.py",
    "--adapter", f"{DRIVE}/hotpotqa_pilot_v1/lora/adapter",
    "--calibration", calibration,
    "--out", f"{DRIVE}/raft_circuitlora_eap_normalized_v2",
    "--per-category", "64",
    "--selection", "normalized",
    "--corruption", "gold_docs",
    "--max-tokens", "900",
    "--top-k", "8",
], check=True)
