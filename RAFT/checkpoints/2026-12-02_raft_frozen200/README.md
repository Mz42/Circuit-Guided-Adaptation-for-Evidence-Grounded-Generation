# RAFT Frozen-200 Training Checkpoint

Date: 2026-12-02

This checkpoint records the completed RAFT-style HotpotQA placement comparison. Six matched-budget LoRA models were trained on the same 128-example training set and evaluated on the same frozen 200-question set:

- CircuitLoRA
- ContrastLoRA
- AttrSize
- Random module placement with seeds 6000, 6001, and 6002

Every run used exactly 4,194,304 trainable parameters. The checkpoint contains per-example predictions, evaluation metrics, run provenance, and the paired-bootstrap summary. Model checkpoints and adapter weights are intentionally excluded.

## Results

| Method | Exact match | Token F1 | Parse rate |
|---|---:|---:|---:|
| CircuitLoRA | 28.0% | 38.45% | 69.0% |
| ContrastLoRA | 23.5% | 31.72% | 55.0% |
| AttrSize | 22.5% | 30.69% | 53.5% |
| Random, seed 6000 | 32.0% | 42.21% | 78.5% |
| Random, seed 6001 | 29.0% | 40.71% | 72.5% |
| Random, seed 6002 | 31.5% | 44.12% | 88.0% |

## Interpretation

The results do not support the prediction that attribution-guided placement would outperform matched random placement in this RAFT setting. Random placement produced the strongest results across the three seeds. CircuitLoRA was intermediate, outperforming ContrastLoRA and AttrSize but not the random controls. ContrastLoRA was 7.3 exact-match points below the mean random control, with a paired-bootstrap 95% confidence interval of approximately [-12.8, -1.8] points.

This is consistent with the NB6 diagnostic that the RAFT attribution signal was not validated as task-specific (`raft_signal_ok = false`). The result should be interpreted as evidence that this attribution and placement configuration did not identify reliably useful update locations, not as proof that all circuit-guided LoRA methods fail. The 200-question evaluation is a checkpoint; the planned full 1,000-question comparison remains outstanding.

## Directory layout

- `metrics/results_table.csv`: metrics and trainable-parameter counts.
- `metrics/paired_bootstrap_comparisons.csv`: paired exact-match bootstrap comparisons.
- `metrics/summary_metadata.json`: bootstrap settings and included runs.
- `runs/<method>/eval_predictions.jsonl`: per-example predictions.
- `runs/<method>/eval_metrics.json`: aggregate metrics.
- `runs/<method>/run_config_and_provenance.json`: seed, model, dataset, GPU, and parameter-budget metadata.
