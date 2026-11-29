# CircuitLoRA layer selection on RAFT (Llama-2-7B, HotpotQA), v1

EAP-IG circuits before and after RAFT fine-tuning, and the layers CircuitLoRA selects from them.
Run by Martin on 2026-11-29. Code: `RAFT/circuit_analysis/`.

## Setup
- **Model:** `meta-llama/Llama-2-7b-hf`, revision `01c7f73d771dfac7d292323805ebc428287df4f9`.
- **"After" model:** Jaden's standard LoRA (`hotpotqa_pilot_v1/lora/adapter`; `q_proj`, `v_proj`, r=8, alpha 16), merged in fp32, then cast to fp16 (92.3% of the LoRA update kept after the cast).
- **Calibration data:** the 32 training-set questions in `calibration/raft_calibration_train32.manifest.json`. The frozen 200-question evaluation set was not used.
- **Clean / corrupted pairs (`gold_docs`):** the corrupted prompt replaces the text of both gold documents with distractor text of the same token length (titles kept). Both prompts end at `Final answer:`; the evidence quotes are skipped because they contain the answer. All 32 pairs kept (354–667 tokens).
- **Metric:** log-probability of the answer's first token.
- **EAP-IG:** authors' code (`Xu0615/FinetuneCircuits` at `fdaeeaac`), 5 integration steps, top 5% of 1,592,881 edges, fp16 with fp32 score accumulation, gradient checkpointing per block (scores verified identical without it).
- **Layer score:** CircuitLoRA's rule: |edge score change| between the two circuits, summed by source layer. Top 8 layers.
- **Hardware:** AWS g6e.xlarge (NVIDIA L40S, 48 GB); about 30 minutes.
- **Libraries:** torch 2.8.0, transformer_lens 2.18.0, transformers 4.57.6, peft 0.17.1.

## Results
| | Before (base) | After (LoRA) |
|---|---|---|
| Answer log-prob, full prompt | -1.777 | -0.969 |
| Drop when gold documents are replaced | 0.64 | 1.08 |
| Faithfulness of top-5% circuit | -0.08 | 0.18 |

Faithfulness = (m(circuit) - m(corrupted)) / (m(full) - m(corrupted)); CircuitLoRA's bar is 0.7.

- **Critical layers (CircuitLoRA):** [0, 5, 6, 7, 8, 9, 10, 11]
- **If scores are divided by possible outgoing edges** (early-layer bias check): [8, 9, 10, 11, 12, 13, 30, 31], overlap 4/8.

## Interpretation
- The top-5% circuits are not faithful, so evidence use is spread across the model rather than concentrated in a small circuit. The CircuitLoRA layer choice therefore rests on a weak signal; a CircuitLoRA ≈ Random result would be consistent with this.
- RAFT fine-tuning increases the model's reliance on the gold evidence (0.64 → 1.08).
- Half of the selected layers depend on the early-layer bias of summing by source layer.

## Files
- `results.json`: all numbers above, plus per-layer scores.
- `pairs_gold_docs.json`: the 32 clean/corrupted pairs and answer tokens.
- `layer_scores.png` / `.pdf`: per-layer scores, selected layers highlighted.
- Manifests for training: `RAFT/configs/circuitlora_manifest.json` and `RAFT/configs/random_layers_seed{0,1,2}.json` (q_proj, v_proj in 8 layers, rank 32, alpha 64; 4,194,304 trainable parameters, the same as standard LoRA).
- Full circuit JSON files (too large for git): Drive `RAFT_CircuitLoRA/hotpotqa_pilot_v1/circuitlora_eap_v1/circuits/`.
