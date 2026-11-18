# CircuitLoRA Replication

A replication of **CircuitLoRA** from *Towards Understanding Fine-Tuning Mechanisms of LLMs via Circuit Analysis* ([Wang et al., ICML 2025](https://arxiv.org/abs/2502.11812)) on the **Add/Sub (within 300)** task with **Pythia-1.4B-deduped**.

This is the replication stage of our CMU 10-423 (Generative AI) course project. The full project then extends CircuitLoRA to retrieval-augmented fine-tuning ([RAFT](https://arxiv.org/abs/2403.10131)) on Llama 2-7B.

The notebook runs the authors' released code ([Xu0615/FinetuneCircuits](https://github.com/Xu0615/FinetuneCircuits)) for the LoRA layers, EAP-IG circuit discovery, and critical-layer selection. Their code is cloned at runtime and is not copied into this repo.

## What CircuitLoRA does

1. Fine-tune a model with ordinary LoRA.
2. Find the model's **circuit**, the small set of internal connections that does the task, both **before** and **after** fine-tuning, using EAP-IG (edge attribution patching with integrated gradients) and keeping the top 5% of edges.
3. Score each layer by how much its circuit edges changed, and mark the top 5 layers as **critical**.
4. Fine-tune again with a **higher LoRA rank on the critical layers** (r_c = 32) and a lower rank elsewhere (r_o = 8).

The control is **RandomLoRA**: the same parameter budget, but with 5 randomly chosen "critical" layers. If CircuitLoRA beats RandomLoRA, the circuit information is helping, not just the extra rank.

## Results

Accuracy (%) on the held-out split, Add/Sub (within 300), Pythia-1.4B-deduped. Paper numbers are from Table 1 of Wang et al. (2025).

| Method | Trainable params | Paper | Ours (mean ± std) | Seeds |
|---|---|---|---|---|
| Pre-trained | 0% | 18.30 | TODO | – |
| LoRA (r = 2)* | 0.1111% | 72.60 | TODO | 1 |
| LoRA (r = 16) | 0.8816% | 78.40 | TODO | TODO |
| RandomLoRA (r_o = 8, r_c = 32) | 0.7175% | 77.50 | TODO | TODO |
| CircuitLoRA (r_o = 8, r_c = 32) | 0.7175% | 82.70 | TODO | TODO |

\*The r = 2 model is the one used to find the "after" circuit. It is a single run (seed 42), so it is not directly comparable to the multi-seed rows.

**Circuit discovery**

| | Ours |
|---|---|
| Faithfulness, circuit before fine-tuning | TODO % |
| Faithfulness, circuit after fine-tuning | TODO % |
| Critical layers selected | TODO |

Faithfulness is the share of the full model's behavior that the 5% circuit recovers on its own. The paper reports that its circuits exceed 70% faithfulness.

<!-- Fill the TODOs from results/addsub300/replication_table.csv and results.json -->

## How to run

1. Open `circuitlora_replication.ipynb` in Google Colab.
2. **Runtime → Change runtime type → A100 GPU.**
3. **Runtime → Run all.** The first cell installs pinned libraries and restarts the runtime once. When it reconnects, click **Run all** again.
4. Approve the Google Drive prompt. All outputs are saved to `MyDrive/circuitlora_replication/`.

Finished steps are saved and skipped on re-run, so if Colab disconnects, just **Run all** again. Settings (seeds, methods, task range) are in cell 3.

**Compute:** one Colab A100 (40 GB). Each training run takes roughly 5–10 minutes; 5 seeds × 3 methods takes a few hours. Circuit discovery uses batch size 8, because batch size 32 runs out of memory on a 40 GB GPU (results are unaffected, since attribution scores are averaged over all examples).

**Pinned versions:** `transformer_lens==2.18.0`, `transformers==4.57.6`, authors' code at commit `fdaeeaac63d555aa4bfcae1d4d0cf25e30b8c70f`.

## Repository layout

```
circuitlora_replication.ipynb   # the full pipeline
results/addsub300/
  results.json                  # every run: accuracy, parameter ratio, training time, critical layers
  replication_table.csv         # the results table above
  data/                         # generated Add/Sub data and the train/test split
  circuits/collapsed/           # EAP-IG circuits before and after fine-tuning
```

Trained LoRA adapters (`*.safetensors`, about 650 MB in total) are not stored in this repo. <!-- If you upload them to the Hugging Face Hub, link them here. -->

## Implementation details and differences from the paper

The paper leaves several details unstated. These were taken from the authors' released code:

- **Adapted layers:** LoRA is applied to all four linear layers in every block (`query_key_value`, `dense`, `dense_h_to_4h`, `dense_4h_to_h`), with scaling α = 2r. This reproduces the paper's parameter ratios exactly.
- **Critical layers** receive only the rank-r_c adapter, not r_o + r_c.
- **Layer scores:** for each edge in either circuit, the absolute change in its score (or its absolute score if it appears in only one circuit), summed by the edge's source layer.
- **Data split:** the code uses 90/10, while the paper text says 80/20. We follow the code.
- **"After" circuit:** found on a LoRA r = 2 model, as in the authors' notebook.
- **Paper's larger CircuitLoRA row:** labeled (r_o = 32, r_c = 64) in the paper, but its parameter ratio (1.4248%) only matches (16, 64).

Choices we had to make ourselves (not specified in the paper or code):

- **Evaluation:** the authors release no evaluation script. We use greedy decoding of the first token after `prompt + "\n"` (matching the training format) and count exact matches.
- **Learning rates:** 3e-4 for normal layers and 4e-4 for critical layers (the paper says "4e-4 or 5e-4"). The released notebook overrides both to 2e-4, which looks unintentional.
- **Warmup:** 50 steps (paper) rather than 25 (released notebook).
- **Data:** generated with a fixed seed (42), keeping only single-token answers as in the authors' generator.

These are the first places to look if our numbers differ from the paper's.

## Use of AI assistance

The notebook were drafted with AI assistance (Claude) and then reviewed and run by the team. All paper numbers were checked against the original publication.

## Citation

```bibtex
@inproceedings{wang2025circuitlora,
  title     = {Towards Understanding Fine-Tuning Mechanisms of {LLMs} via Circuit Analysis},
  author    = {Wang, Xu and Hu, Yan and Du, Wenyu and Cheng, Reynold and Wang, Benyou and Zou, Difan},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning},
  year      = {2025}
}
```

The circuit discovery code builds on [EAP-IG](https://github.com/hannamw/eap-ig) (Hanna et al., 2024).
