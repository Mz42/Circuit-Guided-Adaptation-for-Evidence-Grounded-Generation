# RAFT frozen-1000 placement checkpoint

This checkpoint records the completed baseline and placement comparison on the frozen
1,000-question HotpotQA evaluation set. The six placement methods and two
reference systems used the same
RAFT-style data, prompt, evaluation parser, and matched trainable-parameter
budget of 4,194,304 parameters. The first 200 examples were verified to match
the previously frozen 200-question set in identity and order.

## Results

| Method | Exact match | Token F1 | Parse rate |
|---|---:|---:|---:|
| Untuned Llama-2-7B | 3.4% | 6.25% | 23.8% |
| RAFT-style Standard LoRA | 33.1% | 43.89% | 81.7% |
| CircuitLoRA | 26.9% | 35.85% | 67.3% |
| ContrastLoRA | 22.5% | 29.89% | 52.9% |
| AttrSize | 22.2% | 29.35% | 52.4% |
| Random, seed 6000 | 30.6% | 40.61% | 79.3% |
| Random, seed 6001 | 29.3% | 39.34% | 72.0% |
| Random, seed 6002 | 30.5% | 41.74% | 87.5% |

The baseline results establish the expected effect of RAFT-style fine-tuning:
standard LoRA substantially improves over the untuned model. The 1,000-example
placement results preserve the qualitative ranking from the earlier
200-example comparison: the random controls are strongest, CircuitLoRA is
intermediate, and ContrastLoRA/AttrSize are weakest. Paired bootstrap
intervals are included in `metrics/paired_bootstrap_comparisons.csv`.
Against CircuitLoRA, ContrastLoRA's EM difference is -4.4 percentage points
(95% paired bootstrap CI [-7.1, -1.6]); against the mean of the three random
controls it is -7.6 points (CI [-10.3, -5.0]). Thus, under this configuration,
the current attribution signal does not outperform matched random placement.

## Contents

- `metrics/results_table.csv`: per-method metrics and parameter counts.
- `metrics/paired_bootstrap_comparisons.csv`: paired bootstrap comparisons.
- `metrics/summary_metadata.json`: evaluation-set and method provenance.
- `runs/<method>/`: metrics, per-example predictions, provenance, and configs.

Model checkpoints and adapter weights are intentionally not committed. The
corresponding persistent artifacts remain in the Modal volume and can be
recreated from the recorded provenance.

The complete baseline and placement comparison is now available in this
checkpoint. The baseline predictions were generated on an A100-80GB with the
same deterministic evaluator and expanded evaluation manifest; the placement
predictions used the matched-budget runs recorded in the original placement
checkpoint.
