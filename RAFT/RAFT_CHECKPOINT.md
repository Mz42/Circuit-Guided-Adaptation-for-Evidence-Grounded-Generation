# RAFT Work Checkpoint

Updated: 2026-11-20

## Objective

Evaluate whether circuit-guided parameter-efficient fine-tuning improves evidence-grounded HotpotQA performance compared with ordinary LoRA/QLoRA and full SFT.

## Completed

- Built a RAFT-style HotpotQA pilot using Llama-2-7B and the distractor configuration.
- Used 128 training examples and 25 pilot evaluation examples.
- Constructed prompts containing gold supporting evidence, distractor documents, and a `Final answer:` target.
- Trained ordinary QLoRA and full-SFT baselines.
- Created a frozen 200-question evaluation set with no overlap with the training or pilot evaluation IDs.
- Created a train-only 32-example calibration set for circuit analysis.
- Saved model/data provenance, manifests, predictions, metrics, and runtime metadata under this directory; model checkpoints remain in Google Drive.

## Current baseline results

Results on the frozen 200-question evaluation set:

| Model | Exact match | Token F1 | Parse rate |
|---|---:|---:|---:|
| Untuned | 4.0% | 7.6% | 23.0% |
| LoRA | 35.0% | 46.3% | 78.5% |
| Full SFT | 40.0% | 49.5% | 80.0% |

## Interpretation

This is currently a documented RAFT-style pilot, not a faithful reproduction of RAFT’s synthetic chain-of-thought target construction. Fine-tuning substantially improves performance, and full SFT is modestly stronger than ordinary LoRA. Circuit-guided RAFT has not yet been implemented or evaluated.

## Next steps

1. Implement Llama-2-compatible EAP-IG clean/corrupt circuit analysis using only the 32 calibration examples.
2. Compare base-model and ordinary-RAFT circuits, compute faithfulness, and select critical layers.
3. Train circuit-guided RAFT with a matched adapter budget and a random-layer control.
4. Evaluate all methods on the frozen 200-question set using exact match and token F1.
5. Analyze evidence use, parsing failures, per-question differences, and parameter efficiency.
6. Decide whether to retain the RAFT-style pilot or implement faithful RAFT synthetic targets.

## Artifact locations

- `RAFT_HotpotQA_QLoRA_Colab.ipynb`: pilot data construction and training.
- `RAFT_Expanded_Evaluation_Colab.ipynb`: frozen held-out evaluation.
- `configs/`: model and dataset revisions.
- `calibration/`: train-only circuit-calibration examples and manifest.
- `results/raft/`: metrics, predictions, evaluation manifests, provenance, and runtime metadata.
