#!/usr/bin/env python3
"""Run the two 1,000-example RAFT baselines sequentially on Delta.

The evaluator writes a flushed per-example partial JSONL, so a requeued job
can resume each method without changing the evaluation set or generation
settings.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ["CONTRASTLORA_ROOT"])
EVALUATOR = ROOT / "repo" / "RAFT" / "evaluate_saved_adapter.py"
EVAL = ROOT / "inputs" / "eval1000.json"
ADAPTER = ROOT / "inputs" / "standard_lora_adapter"
OUTROOT = ROOT / "outputs" / "raft_baselines_eval1000"


def run(method: str, base_only: bool) -> None:
    out = OUTROOT / method
    out.mkdir(parents=True, exist_ok=True)
    if (out / "eval_metrics.json").exists() and (out / "eval_predictions.jsonl").exists():
        print(f"BASELINE_ALREADY_COMPLETE {method}", flush=True)
        return
    cmd = [
        sys.executable, str(EVALUATOR),
        "--eval-examples", str(EVAL),
        "--output-dir", str(out),
        "--tokenizer-dir", str(ADAPTER),
        "--max-new-tokens", "128",
        "--progress-every", "5",
    ]
    if base_only:
        cmd.append("--base-only")
    else:
        cmd.extend(["--adapter-dir", str(ADAPTER)])
    print(f"BASELINE_START {method} base_only={base_only}", flush=True)
    subprocess.run(cmd, check=True)
    provenance = out / "evaluation_provenance.json"
    if provenance.exists():
        payload = json.loads(provenance.read_text())
        payload.update({"training_method": method, "training_seed": 423,
                        "source_manifest": str(ROOT / "repo" / "RAFT" / "results" / "raft" / "expanded_eval_1000_v1.manifest.json")})
        provenance.write_text(json.dumps(payload, indent=2))
    print(f"BASELINE_DONE {method}", flush=True)


if __name__ == "__main__":
    run("untuned_base", True)
    run("standard_lora", False)
    print("BASELINES_COMPLETE", flush=True)
