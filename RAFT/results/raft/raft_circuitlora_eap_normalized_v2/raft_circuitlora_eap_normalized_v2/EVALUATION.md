# Normalized EAP-IG Evaluation

## Result

The revised run completed on 128 calibration examples: 64 bridge and 64 comparison questions, using gold-document corruption and the normalized per-possible-edge layer score.

| Circuit | Full log-probability | Corrupted log-probability | Circuit log-probability | Faithfulness |
|---|---:|---:|---:|---:|
| Base model (`circuit_before`) | -2.9252 | -3.6130 | -3.7400 | -0.1847 |
| Base + standard LoRA (`circuit_after`) | -2.3208 | -3.3270 | NaN | NaN |

Faithfulness is defined as `(circuit - corrupted) / (full - corrupted)`. The base-model circuit is therefore below the corrupted baseline, rather than preserving the model's evidence-grounded behavior. This is lower than the desired positive result and does not validate the extracted circuit.

The post-LoRA result is not interpretable because circuit evaluation returned `NaN`. The full and corrupted evaluations are finite, so the failure is localized to the circuit-only evaluation and should be diagnosed before using the post-LoRA circuit for selection.

## Selection output

The normalized layer score selected layers:

```text
[7, 8, 9, 10, 11, 12, 30, 31]
```

The corresponding CircuitLoRA manifest uses q_proj and v_proj in those eight layers at rank 32, for the matched budget of 4,194,304 trainable parameters. The raw, unnormalized score selected layers 5--12, so normalization materially changed the placement, particularly by selecting layers 30 and 31.

## Comparison with the earlier run

The earlier EAP-IG run reported base faithfulness `-0.0831` and post-LoRA faithfulness `0.1793`. The revised base result, `-0.1847`, is worse rather than better, and the revised post-LoRA value is unavailable because of `NaN`. Thus, this run does not provide evidence that the revised selection is more faithful.

## Decision

Do not train a new CircuitLoRA model from this manifest yet. First diagnose the `NaN` in `evaluate_graph` and rerun the circuit-only faithfulness calculation with finite-value checks. If the corrected base and post-LoRA faithfulness remain low or negative, the defensible conclusion is that the current EAP-IG signal is not reliable enough to support circuit-guided placement on this RAFT task. The existing RAFT model comparisons remain valid and should not be recomputed.
