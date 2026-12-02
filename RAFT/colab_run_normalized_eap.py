"""Launch the revised, category-balanced normalized EAP-IG run in Colab.

Run after mounting Drive and copying ``circuit_analysis/aws/raft_eap_aws.py``
to ``/content/raft_eap_aws.py``. The script uses training-only calibration
examples and writes resumable outputs to Drive.
"""
import subprocess
import sys

DRIVE = "/content/drive/MyDrive/RAFT_CircuitLoRA"
subprocess.run([
    sys.executable,
    "/content/raft_eap_aws.py",
    "--adapter", f"{DRIVE}/hotpotqa_pilot_v1/lora/adapter",
    "--calibration", f"{DRIVE}/calibration/calibration_pool_1500.json",
    "--out", f"{DRIVE}/raft_circuitlora_eap_normalized_v2",
    "--per-category", "64",
    "--selection", "normalized",
    "--corruption", "gold_docs",
    "--max-tokens", "900",
    "--top-k", "8",
], check=True)
