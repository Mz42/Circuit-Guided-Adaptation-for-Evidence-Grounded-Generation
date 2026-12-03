# Content-Stratified EAP-IG Evaluation

This experiment evaluates EAP-IG separately on four deterministic content
strata, using 128 balanced examples per stratum (512 total). The corruption
replaces gold-document text while preserving prompt length. All methods use
the same Llama-2-7B model, standard RAFT LoRA adapter, 5 EAP-IG steps, top 5%
of edges, normalized layer scoring, and an 8-layer q/v placement budget.

| Content category | Base faithfulness | Post-LoRA faithfulness | Post-LoRA gold-evidence effect |
|---|---:|---:|---:|
| `comparison_like` | -1.409 | -0.086 | 0.311 |
| `lookup_entity_or_phrase` | 0.018 | 0.105 | 0.903 |
| `lookup_numeric_or_date` | -1.979 | 0.191 | 0.394 |
| `yes_no` | 0.230 | 1.360 | -0.308 |

Faithfulness is `(circuit - corrupted) / (full - corrupted)`. The `yes_no`
score above 1 is not evidence of successful evidence-grounded circuit
selection because the gold-evidence effect is negative: the post-LoRA model
assigns lower answer log-probability with the gold documents than with the
corrupted documents.

## Interpretation

Content stratification reveals heterogeneous attribution behavior, but it does
not reliably increase faithfulness. The entity/phrase and numeric/date groups
produce modest positive post-LoRA faithfulness, while comparison-like examples
remain negative. None of the groups provides a robust, consistently positive
signal near the project target of 0.7. The results therefore support using
content labels for diagnostic subgroup analysis, not as a validated solution
for circuit selection.

The native HotpotQA `bridge`/`comparison` labels remain potential confounds;
the content strata were not designed to be independent of those labels.
Raw circuit JSON files are intentionally excluded from Git because they are
large; the compact `results.json`, manifests, calibration pools, and plots
are retained for reproducibility.
