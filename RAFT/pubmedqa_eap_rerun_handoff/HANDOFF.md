# Corrected PubMedQA EAP-IG rerun handoff

## Objective

Rerun the PubMedQA EAP-IG attribution experiment after correcting the target
metric. The previous run produced circuits, but its metric likely targeted a
Llama-2 whitespace token rather than the actual `yes`, `no`, or `maybe` token.
Do not use the previous faithfulness values to select CircuitLoRA modules.

The low-cost diagnostic already established that the corruption is valid:
gold-abstract replacement caused margin drops of 0.300 for the base model and
0.341 for Standard LoRA, while distractor-only replacement caused drops of
0.024 and 0.016. Therefore, the remaining correction is the EAP-IG metric.

## Resources in this directory

- `raft_eap_aws_corrected.py`: corrected EAP-IG implementation.
- `modal_pubmedqa_eap_corrected.py`: detached A100 launcher with retry support.
- `eap_calibration.json`: the original 144-example PubMedQA calibration pool.
- `previous_eap_results.json`: prior results for comparison only.
- `previous_circuitlora_manifest.json`: prior selection for comparison only.

The base Llama-2-7B weights are downloaded from Hugging Face and must not be
copied into the repository. The Standard LoRA adapter is also excluded from
Git and must be available in the Modal volume at:

```text
/mnt/eap/outputs/pubmedqa_standard_lora_v1/adapter
```

Use the same `HF_TOKEN` secret that was used for the baseline and Standard
LoRA runs.

## What changed in the corrected script

1. Attribution prompts end in `Final answer: ` with a deliberate trailing
   space, so the next model prediction is the answer label.
2. The script verifies that `yes`, `no`, and `maybe` each map to one actual
   Llama-2 token.
3. `first_answer_token` uses the label token directly rather than taking the
   first token from a string containing a leading space.
4. The attribution metric is a gold-label logit margin:

   ```text
   logit(gold label) - max(logit(other labels))
   ```

5. Faithfulness remains normalized against the corrupted condition, but the
   full-versus-corrupted margin must be reported and checked for stability.
6. The original calibration size, 2,048-token cap, 5 IG steps, top-5% edge
   circuit, normalized layer selection, and matched 4,194,304-parameter
   manifests are preserved.

## Launch on Modal

From the repository root, authenticate to the teammate's Modal profile and
confirm that the adapter exists in the shared volume. Then run:

```bash
modal run --detach --profile TEAMMATE_PROFILE \
  RAFT/pubmedqa_eap_rerun_handoff/modal_pubmedqa_eap_corrected.py
```

The launcher submits asynchronously, so the terminal and laptop can close.
Record the app ID and function call ID printed by Modal.

Monitor it with:

```bash
modal app list --profile TEAMMATE_PROFILE
modal app logs APP_ID --profile TEAMMATE_PROFILE \
  --since 10m --tail 100 --timestamps
```

Expected progress is:

```text
[1/4] 143 pairs (gold_docs)
[2/4] circuit before done
[3/4] circuit after done
[4/4] done
```

The job uses an A100-80GB and may take approximately 3 hours based on the
previous run. Allow at least $10 of Modal credit for compute and possible
retry overhead.

## Expected output paths

```text
/mnt/eap/outputs/pubmedqa_eap_corrected_v1/results.json
/mnt/eap/outputs/pubmedqa_eap_corrected_v1/pairs_gold_docs.json
/mnt/eap/outputs/pubmedqa_eap_corrected_v1/circuits/raw/
/mnt/eap/outputs/pubmedqa_eap_corrected_v1/circuits/collapsed/
/mnt/eap/outputs/pubmedqa_eap_corrected_v1/manifests/circuitlora.json
/mnt/eap/outputs/pubmedqa_eap_corrected_v1/manifests/random_seed*.json
/mnt/eap/outputs/pubmedqa_eap_corrected_v1/layer_scores.png
```

Retrieve the completed directory with:

```bash
modal volume get raft-eap-second outputs/pubmedqa_eap_corrected_v1 \
  ./pubmedqa_eap_corrected_v1 --profile TEAMMATE_PROFILE
```

## Validation checklist

Before using the new CircuitLoRA manifest:

1. Confirm `pairs_gold_docs.json` contains 143 valid pairs and only the known
   long example is skipped.
2. Confirm the results contain `circuit_before`, `circuit_after`, and
   `critical_layers`.
3. Confirm both full-versus-corrupted margin gaps are nonzero and report them.
4. Treat faithfulness near or below zero as a failed circuit selection.
5. Confirm the selected and random manifests all report 4,194,304 trainable
   parameters.
6. Only then train CircuitLoRA and the matched random controls on the same
   256-example PubMedQA training split.

## Interpretation guide

- Faithfulness around 0.7–1.0 with a meaningful denominator supports using the
  selected CircuitLoRA modules.
- Negative faithfulness means the selected circuit is worse than the corrupted
  model and should not be treated as faithful.
- A large full-versus-corrupted margin gap with low circuit faithfulness means
  the model uses the abstract, but EAP-IG failed to isolate the responsible
  circuit.
- If the corrected run still fails, report that limitation and compare
  CircuitLoRA against the matched random controls rather than claiming a
  successful mechanistic explanation.
