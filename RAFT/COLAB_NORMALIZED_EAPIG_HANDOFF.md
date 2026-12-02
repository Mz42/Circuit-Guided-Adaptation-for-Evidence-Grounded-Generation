# Colab Handoff: Normalized, Category-Balanced EAP-IG

## Objective

Run a revised circuit-selection experiment to test whether better EAP-IG selection produces a more faithful circuit than the original CircuitLoRA selection.

This is a selection and faithfulness experiment first. Do **not** train a new CircuitLoRA model until the revised circuit passes the faithfulness check.

## Why this revision is needed

The completed original EAP-IG run used only 32 training examples and summed edge-score changes by source layer. Its measured faithfulness was low:

- Base-model top-5% circuit: `-0.08`
- Standard-LoRA top-5% circuit: `0.18`
- Selected layers: `[0, 5, 6, 7, 8, 9, 10, 11]`

The same layers were used for the final CircuitLoRA comparison, where random placement outperformed CircuitLoRA. The revised run addresses two likely issues: small/heterogeneous calibration data and early-layer bias in raw layer aggregation.

## Required Colab runtime

Use an **A100 high-memory GPU**. The two-model EAP-IG workload is not expected to fit reliably on a T4 or L4. No quantization is used because the attribution scores should be computed against the same full-precision/BF16 model setup as the original analysis.

## Files

Import this notebook into Colab:

`RAFT/RAFT_Normalized_EAPIG_Colab.ipynb`

The notebook automatically clones the latest repository version. The relevant implementation files are:

- `RAFT/circuit_analysis/aws/raft_eap_aws.py`
- `RAFT/colab_run_normalized_eap.py`
- `RAFT/calibration/calibration_pool_1500.json`

The existing standard-LoRA adapter must already be in Drive at:

`MyDrive/RAFT_CircuitLoRA/hotpotqa_pilot_v1/lora/adapter/`

It should contain `adapter_model.safetensors` and `adapter_config.json`.

## Data and selection protocol

- Dataset: RAFT-style HotpotQA distractor setting.
- Calibration source: training-only 1,500-example pool.
- Calibration sample: 64 bridge + 64 comparison examples, sampled with seed 423.
- Corruption: replace the gold-document text with same-length distractor text; document titles remain fixed.
- Attribution: EAP-IG with 5 integration steps and the pinned `FinetuneCircuits` implementation.
- Circuit: top 5% of edge scores.
- Layer selection: absolute before/after edge-score changes divided by the number of possible outgoing edges for each source layer.
- Models: the pinned base Llama-2-7B and the completed standard-LoRA model.
- Evaluation data: calibration examples only; do not use the frozen 200- or 1,000-question test sets for selection.

## Run procedure

1. Add the repository's `HF_TOKEN` to Colab Secrets.
2. Import `RAFT_Normalized_EAPIG_Colab.ipynb`.
3. Select an A100/high-memory runtime.
4. Run all notebook cells in order.
5. If the runtime disconnects, rerun the notebook. The output directory is on Drive and the script skips completed stages using `results.json`.

## Expected output

The run writes to:

`MyDrive/RAFT_CircuitLoRA/raft_circuitlora_eap_normalized_v2/`

Important files:

- `results.json`: faithfulness, log-probability, and selected-layer results.
- `pairs_gold_docs.json`: clean/corrupted calibration pairs.
- `circuits/raw/`: raw EAP-IG circuits.
- `circuits/collapsed/`: collapsed circuits used for layer scoring.
- `manifests/circuitlora.json`: revised CircuitLoRA module selection.
- `layer_scores.png` and `layer_scores.pdf`: raw layer-score visualization.

At the end, report:

```python
import json
from pathlib import Path

p = Path('/content/drive/MyDrive/RAFT_CircuitLoRA/raft_circuitlora_eap_normalized_v2/results.json')
r = json.loads(p.read_text())
print('base faithfulness:', r['circuit_before']['faithfulness'])
print('after-LoRA faithfulness:', r['circuit_after']['faithfulness'])
print('raw layers:', r['critical_layers']['layers_raw'])
print('normalized layers:', r['critical_layers']['layers_if_normalized_per_possible_edge'])
print('selected layers:', r['critical_layers']['layers'])
```

## Decision rule

Compare the revised `after-LoRA` faithfulness against the original `0.18`.

- If it improves substantially and the selected layers are reasonably stable, create a matched-budget CircuitLoRA manifest and train a 200-question pilot.
- If it remains low, do not spend compute on a revised full evaluation. Report that circuit faithfulness is weak and that the negative CircuitLoRA result is consistent with the attribution signal.

Send the full `results.json`, `manifests/circuitlora.json`, and the runtime log back to the project team. Do not upload HF tokens, base-model weights, or adapter weights to GitHub.
