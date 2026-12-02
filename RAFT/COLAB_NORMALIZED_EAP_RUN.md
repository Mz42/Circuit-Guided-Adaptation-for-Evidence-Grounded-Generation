# Colab: normalized, category-balanced EAP-IG

Delta is not being used for this follow-up because of its queue delay. Use an
A100/high-memory Colab runtime; an L4/T4 is not expected to fit the two-model
EAP-IG workload reliably.

1. Open a GPU Colab notebook and mount Drive.
2. Upload `circuit_analysis/aws/raft_eap_aws.py` and
   `colab_run_normalized_eap.py` from this repository to `/content/`.
3. Install the pinned dependencies:

```python
%pip -q install transformer_lens==2.18.0 transformers==4.57.6 peft==0.17.1 accelerate datasets safetensors sentencepiece
```

4. Run:

```python
!python /content/colab_run_normalized_eap.py
```

The run uses 64 bridge and 64 comparison examples sampled from the training-
only 1,500-example pool. It normalizes layer scores by the number of possible
outgoing edges and writes resumable outputs to:

`Drive/RAFT_CircuitLoRA/raft_circuitlora_eap_normalized_v2/`

Do not use the frozen 200- or 1,000-question evaluation sets for selection.
After the run, inspect `results.json`: the revised circuit must first beat the
matched random ablation on faithfulness before we train a revised CircuitLoRA.
