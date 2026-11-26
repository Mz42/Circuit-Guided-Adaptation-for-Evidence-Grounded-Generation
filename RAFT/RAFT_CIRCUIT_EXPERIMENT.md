# RAFT CircuitLoRA experiment

This is the next RAFT experiment after the completed untuned, standard-LoRA, and full-SFT baselines.

## Fixed inputs

- Base model: `meta-llama/Llama-2-7b-hf` at revision `01c7f73d771dfac7d292323805ebc428287df4f9`.
- Dataset: `hotpotqa/hotpot_qa`, `distractor` configuration, revision `1908d6afbbead072334abe2965f91bd2709910ab`.
- Training data: the existing 128-example RAFT-style training set.
- Circuit calibration: the existing 32-example subset from that training set, described by `calibration/raft_calibration_train32.manifest.json`.
- Final evaluation: the frozen 200-question set in `results/raft/expanded_eval_200_v1.manifest.json`.

The 25-question pilot and 200-question held-out set must not be used for EAP-IG selection, layer selection, or hyperparameter tuning.

## Runs

1. Compute EAP-IG scores for clean/corrupted calibration pairs on the base Llama-2-7B model and the saved standard-LoRA model.
2. Aggregate absolute before/after edge-attribution changes by source layer and select the highest-scoring layers.
3. Train CircuitLoRA using the selected layers and the same total adapter parameter budget as standard LoRA.
4. Train a random-layer control with the same number of selected layers, parameter budget, training examples, optimizer settings, and seeds.
5. Evaluate both models on the unchanged frozen 200-question set.

The completed standard-LoRA configuration is the reference: `q_proj` and `v_proj`, rank 8, alpha 16, dropout 0.05, BF16, no quantization, and 4,194,304 trainable parameters. The existing `RAFT_HotpotQA_QLoRA_Colab.ipynb` is not the experiment to use: it contains optional 4-bit QLoRA code and does not implement EAP-IG.

## Required evidence

Save the edge scores, selected and random layer lists, exact adapter configurations, model/data revisions, seeds, runtime hardware, predictions, and EM/F1/parse-rate metrics. Update `RAFT_CHECKPOINT.md` only after both controls have been evaluated.

## Current blocker

The repository contains the calibration examples and provenance but no completed Llama-2 EAP-IG implementation or circuit scores. The attribution and training steps therefore need to be run in Colab on a GPU before the experiment can be reported as complete.

## Integration scaffold

`raft_circuitlora_train_eval.py` is the RAFT-side training and evaluation
harness. It consumes preconstructed RAFT examples and a module manifest, so
Ethan's circuit-selection rule can change without changing the data or
evaluator. The example manifest is
`configs/circuitlora_manifest.example.json`.

Example usage after downloading the Drive artifacts:

```bash
python RAFT/raft_circuitlora_train_eval.py \
  --train-examples /content/raft_examples_train128.json \
  --eval-examples /content/expanded_eval_200_v1.json \
  --module-manifest /content/circuitlora_manifest.json \
  --output-dir /content/drive/MyDrive/RAFT_CircuitLoRA/hotpotqa_pilot_v1/circuitlora_seed423
```

The harness uses standard, unquantized LoRA. It does not select circuits or
reuse Martin's Pythia/GPT-NeoX adapter weights. It validates train/evaluation
ID separation, resolves Llama-2 module names, checks an optional trainable
parameter budget, saves adapter-only outputs, and reports EM/F1/parse rate.
