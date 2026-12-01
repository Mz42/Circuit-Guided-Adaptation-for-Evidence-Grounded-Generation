# Handoff: RAFT HotpotQA on Llama-2-7B (Jaden)

*Written 2026-11-30 by Ethan. Read this first. For more detail, see `ROADMAP.md` §0.4 B (protocol), §0.4 B2 (Pythia gate), §0.5 (what NB6 does) and `DESIGN_LOG.md` D70–D75. If documents disagree, the order of authority is: midway report → `ROADMAP.md` → this file.*

**R1 result: module** (D75). On Pythia, module-level ContrastLoRA beat module-level AttrSize (+1.23 points, 95% CI [+0.27, +2.22]) and tied layer-level ContrastLoRA, so NB6 selects **16 q/v modules** (not 8 whole layers), and NB6's three module-level Random sets are the Random row. **R2 result: pass in bf16** (D76): Llama-2 EAP-IG on NB6's real inputs (613–669-token prompts) peaks at 42.4 GB and takes **50.4 s per prompt** (5 IG steps); fp32 runs out of memory, so NB6 uses bf16 automatically. Disk: 3.0 MB per prompt (full graph, temporary) and 0.23 MB (circuit edges).

---

## 1. Goal and deadlines

**Goal.** At a fixed budget of 4,194,304 trainable parameters, does ContrastLoRA's placement (chosen from the base model alone) train a better RAFT model than CircuitLoRA's placement (which needs a preliminary fine-tune), AttrSize, Random and standard LoRA? You own **all RAFT training and evaluation** on Llama-2-7B. You also run NB6, the notebook that produces the ContrastLoRA and AttrSize placements, and, if there is time, the Pythia-on-RAFT gate.

| When | What |
|---|---|
| Nov 30 | Harness fix; test set and evaluation timing; standard LoRA, learning-rate sweep, Random, CircuitLoRA; calibration set |
| Dec 1 | NB6 → ContrastLoRA, AttrSize, ContrastLoRA-all, Random-all; Martin's update rule ("M") once it's in the harness (he aims for Dec 1 noon); B2 gate |
| **Dec 1 night** | **Results freeze.** Ethan merges the poster table. |
| Dec 2 | Poster. Your panel: the RAFT results. |

**Fallback (decided in advance, graded).** The poster shows the Pythia results (already complete) plus every RAFT row that has finished by the freeze, each with its CI. Rows that haven't finished are listed as "in progress". So the order of work matters more than finishing everything. The checklist below runs in priority order.

---

## 2. Checklist, in order

All harness commands are run from the repo root. The harness (`RAFT/raft_circuitlora_train_eval.py`) always **trains, then evaluates** on `--eval-examples`, and writes the following to `--output-dir`: `adapter/`, `eval_metrics.json` (`n, em, f1, parse_rate, seconds`), `eval_predictions.jsonl` (per question: `id, gold, pred, generated_text, em, f1, parsed`), and `run_config_and_provenance.json` (`trainable_parameters`, `training_metrics`, `num_eval`, `gpu`, `packages`, ...). Its flags are `--train-examples --eval-examples --module-manifest --output-dir` (all required), and `--model-id --model-revision --seed --rank --alpha --dropout --epochs --learning-rate --gradient-accumulation-steps --max-seq-len --max-new-tokens --trainable-parameter-tolerance`. The defaults are the baseline's settings: seed 423, lr 2e-4, 1 epoch, grad-accum 8, max-seq-len 1024, 128 new tokens, Llama revision `01c7f73d771dfac7d292323805ebc428287df4f9`. `rank`/`alpha`/`dropout` in a manifest override the flags.

**Data files the harness needs.** These are JSON lists of rows with `id, prompt, target, answer`.
- The 128 training and 25 pilot questions are in your Drive at `RAFT_CircuitLoRA/hotpotqa_pilot_v1/shared/raft_examples.json` (sha256 `6fbf8346…`). That file is a dict `{"train": [...], "eval": [...]}`. **Don't pass it to the harness directly:** `read_rows` takes the first matching key, so it would read `"train"` for both arguments and stop with "Train/evaluation overlap". Split it once:
  ```bash
  python - <<'EOF'
  import json
  d = json.load(open("raft_examples.json"))
  json.dump(d["train"], open("train128.json", "w")); json.dump(d["eval"], open("pilot25.json", "w"))
  assert sorted(x["id"] for x in d["train"]) == sorted(json.load(open("RAFT/calibration/exclude_ids/train128_ids.json")))
  assert sorted(x["id"] for x in d["eval"]) == sorted(json.load(open("RAFT/calibration/exclude_ids/pilot25_ids.json")))
  EOF
  ```
- The test set (`test1000.json`) comes from step 2.

Below, `RUN=<name>` means `mkdir -p runs/$RUN` followed by this command:
```bash
python RAFT/raft_circuitlora_train_eval.py --train-examples train128.json --eval-examples <eval file> \
  --module-manifest <manifest> --output-dir runs/$RUN --learning-rate <lr> --seed 423 \
  --trainable-parameter-tolerance 0 2>&1 | tee runs/$RUN/stdout.log
```
`--trainable-parameter-tolerance 0` makes the harness stop unless the trainable count equals the manifest's `expected_trainable_parameters` exactly. The default of 20% is far too loose.

### (1) Fix the harness bug and its evaluation code, then smoke-test
**Evaluation code first (D74), before any test-set row:** in `evaluate`, turn the KV cache back on before generating (`model.config.use_cache = True`; training turns it off at line ~201), so generation is fast and matches the notebook that scored the old baselines. If one 1,000-question evaluation still takes more than ~45 min (step 2), add batched generation too. Every row except full fine-tuning (notebook-scored, footnoted) then uses this same code.

With peft 0.17.1, `get_peft_model` crashes on **every** manifest, Martin's included, because `rank_pattern=None` is passed. The fix is two lines in `RAFT/raft_circuitlora_train_eval.py` (lines 209–210):
```diff
-                      rank_pattern=manifest.get("rank_pattern") or None,
-                      alpha_pattern=manifest.get("alpha_pattern") or None)
+                      rank_pattern=manifest.get("rank_pattern") or {},
+                      alpha_pattern=manifest.get("alpha_pattern") or {})
```
**Smoke test (this is also sweep run 1, so keep it):** `RUN=circuitlora_lr2e-4_pilot`, with eval file `pilot25.json`, manifest `RAFT/configs/circuitlora_manifest.json`, and lr `2e-4`. Check that it finishes, that `print_trainable_parameters` and `trainable_parameters` show **4,194,304**, and that `eval_metrics.json` has `n == 25`.

### (2) Build the ~1,000-question test set and time one evaluation
**How the old 200 were chosen** (`RAFT/RAFT_Expanded_Evaluation_Colab.ipynb`, cells 8–9; recorded in `RAFT/results/raft/expanded_eval_200_v1.manifest.json`):
- `load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation", streaming=True, revision="1908d6afbbead072334abe2965f91bd2709910ab").shuffle(seed=423, buffer_size=1000)`;
- walk the rows in order, skipping the 128 training and 25 pilot IDs;
- build each prompt with `construct_example`: 2 gold documents (supporting sentences plus the first 2 sentences) and 3 distractors (first 2 sentences), shuffled with `random.Random(f"423-{id}")`; prompt ends `Question: …\nEvidence:\n`; target = quoted evidence + `Final answer: <answer>`;
- keep the row only if prompt + target + EOS ≤ 1,024 tokens **and** prompt + 128 ≤ 1,024 tokens (Llama tokenizer at the pinned revision);
- stop at `N_NEW_EVAL` rows. The scan cap is `max(5000, 25 × N)`; HotpotQA validation has 7,405 questions.

**To get 1,000:** run the same notebook with these changes in cell 4:
- `N_NEW_EVAL = 1000`;
- `EVAL_VERSION = 'expanded_eval_1000_v1'`;
- `RESULTS = ROOT / 'expanded_evaluation_1000_v1'`. This matters: the old results folder would *resume* the 200 old predictions into the new metrics.

Keep the notebook's pip pins (`datasets==3.5.1` etc.), because the streaming shuffle order depends on them. The selection is deterministic, so **the first 200 rows must be exactly the old 200**. Check this before using the file:
```python
ids = [x["id"] for x in json.load(open("expanded_eval_1000_v1.json"))]
assert ids[:200] == json.load(open("RAFT/calibration/exclude_ids/test200_ids.json")) and len(set(ids)) == 1000
```
The calibration questions come from HotpotQA's *train* split, so they can't overlap the test set. Still check `set(ids) & calibration_ids == set()` once the calibration file exists. Then:
- save `ids` as `RAFT/calibration/exclude_ids/test1000_ids.json` (a JSON list, like the others);
- copy the notebook's `expanded_eval_1000_v1.manifest.json` to `RAFT/results/raft/`;
- record `shasum -a 256 expanded_eval_1000_v1.json` (= `test1000.json` below);
- NB6 picks it up automatically: `EXCLUDE_FILES` is every `.json` in `RAFT/calibration/exclude_ids/`. It must reach Drive (`code/RAFT/calibration/exclude_ids/`): push it to GitHub and ask Ethan to `sync.sh push`, or upload it there yourself.

That notebook's cell 14 also evaluates untuned, the old LoRA and full FT on the new set. Set `RUN_UNTUNED`/`MODELS` as you need; `MODELS` has an assert, edit it in your copy. Cell 4 also checks the `lora` and `full_sft` checkpoints in a fixed loop: change it to `for mode in MODELS`, or the notebook stops before building the test set if a checkpoint is gone. This is the only way to re-score full fine-tuning (the harness can't load a full model).

**Time one evaluation.** For reference, the old 200-question evaluations took 1,218 s (LoRA) and 1,462 s (untuned) **on an L4**, about 6–7 s per question. That puts 1,000 questions at roughly 1.7–2 h on an L4. Time one run on the GPU you'll actually use (the `seconds` field in `eval_metrics.json`). **If one evaluation takes more than ~45 min:**
- add batched generation to the harness's `evaluate` (left padding for generation only, same greedy settings, batch ~8–16), or
- fall back to the first 500 questions (they contain the old 200).

Whichever you pick, every row of the final table must use the same evaluation code. Note it in `notes`. If the harness's evaluation is much slower than the notebook's per question, one thing to check: the harness sets `model.config.use_cache = False` for training and never sets it back before `generate`.

### (3) Standard LoRA through the harness; untuned and full FT re-scoring
Write the 64-module rank-8 q/v manifest. It isn't in the repo yet; save it as `RAFT/configs/standard_lora_qv_r8.json`:
```bash
python - <<'EOF'
import json
mods = [f"model.layers.{i}.self_attn.{p}" for i in range(32) for p in ("q_proj", "v_proj")]
json.dump({"method": "standard_lora", "selection_source": "q_proj/v_proj in all 32 layers (RAFT baseline)",
           "target_modules": mods, "rank": 8, "alpha": 16, "dropout": 0.05,
           "expected_trainable_parameters": 4194304}, open("RAFT/configs/standard_lora_qv_r8.json", "w"), indent=2)
EOF
```
Check: 64 modules × 8 × (4096 + 4096) = 4,194,304. Then `RUN=standard_lora_s423`, eval file `test1000.json`, lr **2e-4** (its own setting).

- **Untuned:** score it **through the harness** (same evaluation code as every other row, D74): run it on `standard_lora_qv_r8.json` with `--learning-rate 0`. LoRA's B matrices start at zero and weight decay is 0, so the model is unchanged and equals the base model.
- **Full fine-tuning:** re-score the checkpoint (`RAFT_CircuitLoRA/hotpotqa_pilot_v1/full_sft/full_model`) with the notebook if it still exists. Otherwise report it on the old 200 only (40.0%).
- **Reproduction check:** on the first 200 test questions, untuned should give ~4.0% EM (same prompts, decoding and revision). The old 35.0% LoRA was trained outside the harness, so a small difference from the harness rerun is expected. Keep 4.0 / 35.0 / 40.0 as the historical numbers on the 200.

### (4) Learning-rate sweep (placement rows)
Run three runs on `circuitlora_manifest.json`, scored on `pilot25.json`: lr **2e-4** (done in step 1), **4e-4** and **8e-4** (`RUN=circuitlora_lr4e-4_pilot`, `RUN=circuitlora_lr8e-4_pilot`). Record pilot EM/F1/parse rate and the **final training loss**.

The harness doesn't save a per-step loss. `training_metrics.train_loss` in the provenance file is the mean over the whole run. The final value is the last logged loss in stdout: `grep "'loss'" runs/$RUN/stdout.log | tail -1` (logged every 2 of the 16 steps).

**Choose one rate for every placement row** (Random, CircuitLoRA, ContrastLoRA, AttrSize, -all rows). Take a higher rate only if it is clearly better; pilot noise is about ±9 points, so a few points don't count. Write down the reason. Adapters are saved in each `runs/$RUN/adapter/`. The harness has no evaluate-only mode, so to get the CircuitLoRA **test** run, rerun the chosen rate with `--eval-examples test1000.json` (`RUN=circuitlora_lora_s423`). Training takes ~2 min; the evaluation dominates.

### (5) Random ×3 and CircuitLoRA
These use the chosen rate and `test1000.json`:
- CircuitLoRA: covered by the rerun in step 4 (`RAFT/configs/circuitlora_manifest.json`, layers 0, 5–11).
- Random: R1 → module, so NB6's `manifest_random_seed600{0,1,2}.json` (16 random q/v modules, the same unit as ContrastLoRA) are the primary Random row; they wait for NB6 (step 7). Martin's `RAFT/configs/random_layers_seed{0,1,2}.json` (q/v in 8 random layers, CircuitLoRA's unit) are optional and can run now if the GPU is idle.

  Random = the mean over the 3 sets. How much they vary is part of the answer.

### (6) Calibration file → NB6
**The calibration file** feeds NB6. It is used only to label the base model's right and wrong answers and to find circuits; it is never trained on or scored.
- **Source:** HotpotQA **train** split, `distractor` config, same dataset revision. Use a streaming shuffle (seed 423 is fine) and skip every ID in `RAFT/calibration/exclude_ids/` (128 / 25 / 200 / 1000).
- **Format:** each row built with the *same* `construct_example` and token-fit checks as the test set. The prompt must be identical in format to `RAFT/calibration/raft_calibration_train32.json`, ending in `Evidence:\n`; NB6 asserts this and rewrites it to end at `Final answer:`.
- **Fields:** `id, prompt, answer, gold_titles` (a list; `construct_example` already returns it) and **`category` = HotpotQA `type`** (`bridge` / `comparison`; add `'category': row['type']`). Extra fields (`target`, `question`, `n_docs`) are fine.
- **Size (D77): a big labelled pool, a small attributed subset.** A *cell* is one (category × answer-length group): each category (HotpotQA `type`) is split at its median answer length, so there are 4 cells (bridge-short, bridge-long, comparison-short, comparison-long). Each cell needs ≥ 30 successes and ≥ 30 failures **in the labelled pool**.
  - **Labelling is cheap** (section 4 only generates up to 32 tokens, ~1 s per question), so make the pool big enough for the hardest cell: at success rate p it needs about 30 / p questions (~300 at 10%, ~600 at 5%). A pool of ~1,500 (750 per type; comparison questions are only ~20% of HotpotQA, so sample the types equally) is a reasonable start.
  - **Attribution is expensive** (~50 s per prompt on an 80 GB GPU; R2, bf16), so NB6 attributes only a balanced subset: at most `ATTR_PER_CLASS` = 40 successes and 40 failures per cell, drawn with a fixed seed (≤ 320 prompts ≈ 4.5 h). A cell short of 30/30 in the pool is dropped and flagged. The subset is saved as `outputs/nb6_raft/calibration_attributed.csv`.
  - Keep prompts at most ~700 tokens (R2 tested up to 669; memory grows with length). NB6 section 2 prints the time estimate.
- **Where it goes:** save the file to Drive as `My Drive/ContrastLoRA/raft/calibration.json`, the `CALIB_FILE` default. Commit its ID list (not the data) as `RAFT/calibration/calib_ids.json` so it is on record.

**Running NB6** (Colab; setup in §6 below):
1. Open `My Drive/ContrastLoRA/code/notebooks/NB6_raft_select.ipynb`.
2. Run the **setup cell**.
3. **Skip the R2 cell.** That's Ethan's check, and re-running it overwrites his `outputs/nb6_raft/r2_llama_check.json`.
4. Click into the config cell and use *Runtime → Run after*. Don't use "Run all", because it includes R2.

The last cell releases the GPU. NB6 stops at once with `MissingDecision` if R1 hasn't written `module_analysis` to `decisions.json`; that is Ethan's job and should be done before you start.

**Config cell values** (edit them in the Colab copy; see the note in §6 about pushes overwriting notebooks):

| Setting | Value |
|---|---|
| `MODEL_ID` | `"meta-llama/Llama-2-7b-hf"` (default) |
| `CALIB_FILE` | `f"{ROOT}/raft/calibration.json"` (default), or your path |
| `EXCLUDE_FILES` | nothing to edit: every `.json` in `code/RAFT/calibration/exclude_ids/` on Drive (put `test1000_ids.json` there, step 2). The config cell stops if the three base lists are missing. |
| `SUCCESS_RULE`, `F1_MIN` | `"f1"`, `0.5` (defaults; your call). `"exact"` is too rare (4% EM). `"soft"` is a median split (~50/50 by construction). |
| `IG_STEPS` | `5` (default; unchecked on Llama; optional check: 5 vs 20 on ~20 prompts, ≥ 80% top modules shared → 5) |
| `MODULE_SPACE`, budget, rank, dropout | set for you: q/v, 4,194,304, 32, 0.05. Don't change them. |

**What each section does and when it stops:**

| Section | Does | Gate / what to do if it stops |
|---|---|---|
| 1 Load | Reads the file, drops excluded IDs, rewrites prompts to end at `Final answer:`, makes the answer-length groups, checks context length | Stops if an exclude file is missing or a prompt doesn't end in `Evidence:` |
| 2 Load model | Loads Llama-2 for attribution (bf16 weights, fp32 compute); prints the estimated hours from R2 | If R2 showed out-of-memory: shorten distractor documents **in calibration prompts only** |
| 3 Corruption | Martin's `gold_docs` rule first (gold documents → same-length distractor text), entity swap as fallback; keeps the first rule that works for ≥ 90% | Stops if neither reaches 90%. Report it. |
| 4 Success labels | Base model answers each question greedily (32 new tokens), labelled with `SUCCESS_RULE`; prints a (category, group) table of successes / n | Stops if any group has < 30 successes or < 30 failures: add questions or merge categories. Predictions are cached in `outputs/nb6_raft/calibration_labelled.csv`. |
| 5 Attribution and signal check | EAP-IG on every question (resumes after a disconnect: re-run from the config cell), success/failure circuits, faithfulness (50 problems per circuit), stability and overlap with AttrSize | `signal_ok` = stability ≥ 0.5 and overlap ≤ 0.7 (guides). Written to the shared `decisions.json` as **`raft.signal_ok`**. If false, the run continues, but tell Ethan before training ContrastLoRA (see §7). |
| 6 Selection | Budget filler: ContrastLoRA, AttrSize, 3 Random at exactly 4,194,304 in q/v; plus ContrastLoRA-all and Random-all over all 7 module types (module unit, within half a module) | Asserts the counts |
| 7 Manifests | Writes `outputs/nb6_raft/manifest_{contrastlora, attrsize, random_seed6000, random_seed6001, random_seed6002, contrastlora_all, random_all_seed6000, random_all_seed6001, random_all_seed6002}.json` with `rank`, `alpha`, `dropout`, `expected_trainable_parameters`; logs them to W&B | A warning in each manifest's `notes` if any signal check failed |

Copy the manifests from Drive into the repo, e.g. `RAFT/configs/nb6/`, and push them. Also record the section 5 numbers (stability, overlap, faithfulness table) for the poster. They go next to Martin's CircuitLoRA faithfulness (−0.08 before, 0.18 after; bar 0.7).

### (7) Train ContrastLoRA, AttrSize, ContrastLoRA-all, Random-all
All at the chosen placement rate, on `test1000.json`, using the NB6 manifests:
- `contrastlora`;
- `attrsize` (**required**);
- `contrastlora_all`;
- `random_all_seed6000` (6001 and 6002 if there's time).

Also the 3 `random_seed600x` sets (the Random row, step 5; R1 → module).

The -all manifests hit 3.99–4.17M, not exactly 4,194,304 (D72). Tolerance 0 still works, because it checks against the manifest's own `expected_trainable_parameters`.

### (8) Martin's update rule ("M")
Run these once Martin has added M as a harness option. The flag name is his; see `HANDOFF_UPDATE_METHOD.md`.
- **ContrastLoRA + M**: NB6 `manifest_contrastlora.json`.
- **CircuitLoRA + M**: `circuitlora_manifest.json` (required, D73).
- Optional: standard LoRA + M.

M's learning rate on RAFT = your placement rate × (M's Pythia rate / 8e-4). Every M parameter counts toward the budget, so check `trainable_parameters`.

### (9) B2 gate: Pythia-1.4B on RAFT (minutes, no training)
1. Take **100 calibration-pool prompts**: the first 100 rows of your calibration file, never the 128/25/test questions. Save them as e.g. `My Drive/ContrastLoRA/raft/calibration_gate100.json`.
2. In NB6's config cell, set:
   - `MODEL_ID = "EleutherAI/pythia-1.4b-deduped"` (outputs go to `outputs/nb6_raft_pythia/`, so nothing of Llama's is overwritten);
   - `CALIB_FILE` to the gate file;
   - `SUCCESS_RULE = "f1"`, `F1_MIN = 0.5`. **Never "soft" here**, since it gives ~50/50 by construction.
3. Run the cells **one at a time** (not "Run after": a passing section 4 would continue into attribution): config cell, section 1, then section 4. Sections 2 and 3 aren't needed for labelling and can be skipped (section 3 can stop on Pythia at its 90% corruption check).
4. Section 4 prints a table of `succ` and `n` per category/group first; **read that table**. With 100 prompts most cells are short of 30/30, so they get dropped (and if all are, the cell stops with an assertion). That's expected; don't continue past section 4.
5. **Pass if total successes / total ≥ 5%.** Report the rate either way, and the calibration size needed for ≥ 30 successes and ≥ 30 failures per group (≈ 30 / p per group).

Only if B is finished and the gate passes do you run the full rows on Pythia (ROADMAP §0.4 B2):
- budget 1,048,576, all 4 module types;
- standard LoRA = rank 5 on `gpt_neox.layers.{0..23}.attention.query_key_value` = 983,040 (6% under; state it);
- harness flags `--model-id EleutherAI/pythia-1.4b-deduped --model-revision <commit>`. The default revision is Llama's. No Pythia commit is pinned anywhere in our code, so look one up (`huggingface_hub.HfApi().model_info("EleutherAI/pythia-1.4b-deduped").sha`) and record it.

---

## 3. Full run table (fill in "status")

From ROADMAP §0.4 E. Test set ~1,000; pilot 25; seed 423.

| Run | Placement (manifest) | lr | # train | # eval | Status |
|---|---|---|---|---|---|
| Untuned | — (notebook, or harness with lr 0) | — | 0 | 1 | |
| Full fine-tuning | — (re-score if the checkpoint exists, else old 200 only) | — | 0 | 1 | |
| Standard LoRA, rank 8 | `RAFT/configs/standard_lora_qv_r8.json` (64 q/v modules) | 2e-4 | 1 | 1 | |
| Learning-rate sweep 2e-4 / 4e-4 / 8e-4 | `RAFT/configs/circuitlora_manifest.json` | sweep | 3 | 3 on pilot | |
| **CircuitLoRA** | `RAFT/configs/circuitlora_manifest.json` | chosen | 1 (rerun at chosen lr) | 1 | |
| **Random ×3** | unit = layer: `RAFT/configs/random_layers_seed{0,1,2}.json`; unit = module: NB6 `manifest_random_seed600{0,1,2}.json` | chosen | 3 | 3 | |
| **ContrastLoRA** (q/v) | NB6 `manifest_contrastlora.json` | chosen | 1 | 1 | |
| **AttrSize** (q/v) | NB6 `manifest_attrsize.json` | chosen | 1 | 1 | |
| **ContrastLoRA-all** (7 module types) | NB6 `manifest_contrastlora_all.json` | chosen | 1 | 1 | |
| **Random-all** | NB6 `manifest_random_all_seed6000.json` (6001/6002 if time) | chosen | 1 | 1 | |
| **ContrastLoRA + M** | NB6 `manifest_contrastlora.json` + M | M's | 1 | 1 | |
| **CircuitLoRA + M** | `circuitlora_manifest.json` + M | M's | 1 | 1 | |
| (optional) Standard LoRA + M | 64 q/v modules + M | M's | 1 | 1 | |
| (optional) Seeds 424, 425 | ContrastLoRA and CircuitLoRA | chosen | 4 | 4 | |
| B2 gate (Pythia) | NB6 to section 4, 100 prompts | — | 0 | 0 | |

---

## 4. Fixed settings and comparisons

**Fixed for every row** (only the manifest and the learning rate change):

| | Setting |
|---|---|
| Model | `meta-llama/Llama-2-7b-hf` @ `01c7f73d771dfac7d292323805ebc428287df4f9` (harness default) |
| Seed | 423 (extra seeds 424/425 only for ContrastLoRA and CircuitLoRA, if time) |
| Budget | exactly **4,194,304** trainable parameters; q_proj/v_proj only. The -all rows are within half a module. |
| Placement rows | rank 32, alpha 64, dropout 0.05 (in the manifests); 8 whole layers or 16 modules |
| Standard LoRA | rank 8, alpha 16, dropout 0.05, all 32 layers' q/v |
| Training | 128 questions, 1 epoch, batch 1 × grad-accum 8, cosine, warmup 3%, bf16 (harness defaults) |
| Decoding | greedy, 128 new tokens, answer = text after the last `Final answer:` |
| Metrics | **exact match (primary)**, token F1, **parse rate printed next to EM** (unparsed counts as wrong). Overall and per HotpotQA `type` (bridge/comparison): join `type` by `id` from the validation split. Per-type results are descriptive only. |
| Tuning | only on the 25 pilot questions, never the test set. Score each (method, seed) once; no re-scoring after looking. |

**Comparisons fixed in advance** (C = ContrastLoRA; Random = mean of the 3 random sets):
- **Primary: C − CircuitLoRA.**
- Secondary (no multiple-comparison correction; say so on the poster):
  - C − Random;
  - C − AttrSize;
  - CircuitLoRA − Random;
  - C − standard LoRA;
  - C-all − C (does the q/v restriction hurt?);
  - C-all − Random-all;
  - C+M − C;
  - C+M − CircuitLoRA;
  - CircuitLoRA+M − CircuitLoRA (D73).

Each is reported as the EM difference with a **95% paired-bootstrap CI over test questions** (10,000 resamples, as NB4). With more seeds, give the mean over seeds and the per-seed differences. **Noise:** at 1,000 questions and one seed, a paired difference has a 95% CI of about **±3.4 points** (±7.7 on the old 200). State this minimum detectable effect on the poster.
```python
import json, numpy as np
def em(path):  # {id: em} from a run's eval_predictions.jsonl
    return {r["id"]: r["em"] for r in map(json.loads, open(path))}
def paired_bootstrap(a, b, n=10_000, seed=0):   # a, b: lists of {id: em}; several dicts are averaged (e.g. Random x3)
    ids = sorted(a[0])
    assert all(set(x) == set(ids) for x in a + b), "runs scored on different questions"
    d = np.mean([[x[i] for i in ids] for x in a], 0) - np.mean([[x[i] for i in ids] for x in b], 0)
    boots = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1) * 100
    return 100 * d.mean(), *np.percentile(boots, [2.5, 97.5])
```

---

## 5. Logging

**`RAFT/results/raft/runs_raft.csv`**: one row per (method, update rule, seed), including the sweep runs. Columns:

`method, placement_source, update, seed, manifest, n_params, lr, train_loss_final, em, f1, parse_rate, n, test_sha256, gpu, minutes, output_dir, wandb_run, notes`

- `n_params` = `trainable_parameters` from the provenance file.
- `train_loss_final` comes from stdout (step 4).
- `minutes` = training + evaluation.
- `notes` = anything unusual (evaluation code, a rerun, a decision and why).

Also commit each run's `eval_metrics.json`, `eval_predictions.jsonl`, `run_config_and_provenance.json` and `stdout.log` (not `adapter/`) under `RAFT/results/raft/runs/<RUN>/`. Ethan needs the per-question predictions for the bootstrap.

**W&B.** The harness doesn't log to W&B (`report_to="none"`), so log each finished run afterwards. Run name: `raft/{model}/{placement}/{update}/s{seed}`, e.g. `raft/llama2-7b/circuitlora/lora/s423`; add `-pilot-lr4e-4` for sweep runs.
```python
import json, wandb
p = json.load(open(f"runs/{RUN}/run_config_and_provenance.json"))
run = wandb.init(entity="ethantran-carnegie-mellon-university", project="ContrastLoRA", group="raft", name=NAME, config=p)
run.summary.update(p["evaluation_metrics"] | {"trainable_parameters": p["trainable_parameters"]})
art = wandb.Artifact(NAME.replace("/", "-"), type="predictions"); art.add_file(f"runs/{RUN}/eval_predictions.jsonl")
run.log_artifact(art); run.finish()
```
The API key comes from `WANDB_API_KEY` or `wandb login`; never put it in a file.

**Sanity checks on every run:**
- `n` in `eval_metrics.json` == the test-set size. The harness **silently drops** eval prompts with prompt + target > 1,024 tokens; the test set was built so none should drop.
- The test file's sha256 is identical across runs.
- `trainable_parameters` == 4,194,304 exactly (the -all rows: the manifest's count).
- `num_train` == 128 in the provenance file (the harness also silently drops *training* rows over 1,024 tokens; matters for Pythia's tokenizer in B2).
- No test ID appears in the training or calibration data.

**Ethan merges the poster table on Dec 1 night** from `runs_raft.csv` and the committed predictions. Push what you have before then, finished or not.

---

## 6. Setup

- **Drive.** NB6 runs from Ethan's Drive folder `My Drive/ContrastLoRA/`. It reads `code/` (lib, notebooks, the RAFT harness and `RAFT/calibration/`, pushed by Ethan's `sync.sh push`) and the shared `outputs/decisions.json`. Ethan shares the folder with you; in Drive, use *Add shortcut to My Drive* at the top level, so that `/content/drive/MyDrive/ContrastLoRA` exists in Colab. NB6 writes to `outputs/nb6_raft/`, `big/scores/raft_calib/`, `big/tmp_scores/` and `decisions.json` (`raft.signal_ok`).
- **Colab for NB6:**
  - an **80 GB GPU** (A100 80GB or H100); the setup cell stops on anything ≤ 70 GiB;
  - *Runtime version*: **Latest** (Python 3.13; the setup cell asserts it);
  - Colab **Secrets** `HF_TOKEN` (an account that has accepted the Llama-2 license) and `WANDB_API_KEY` (a member of team `ethantran-carnegie-mellon-university`), with notebook access switched on.
- **The harness runs anywhere** with a CUDA GPU (the baseline trained on an L4, ~13 GB peak) and an HF token. It doesn't need Drive.
- **Code changes go through git.** You push to GitHub (harness fix, configs, ID files, results); Ethan pulls and runs `sync.sh push` to update Drive. `sync.sh push` overwrites the notebooks on Drive with the versions built from the repo. So:
  - **close your Colab tabs before Ethan pushes**, or an open tab autosaves the old notebook over the new one;
  - the defaults need no edits for Llama (calibration file at `My Drive/ContrastLoRA/raft/calibration.json`, exclude lists by folder). If you do change a config value (e.g. `F1_MIN`), tell Ethan so it goes into the builder (`notebooks/_build_nb4_6.py`) and survives the next push.

  Never write API keys into code, notebooks or the repo. Don't run NB6 while someone else is writing `decisions.json` (e.g. Ethan's NB4).

---

## 7. Known issues and nits

| # | Issue | What to do |
|---|---|---|
| 1 | Harness: `rank_pattern/alpha_pattern ... or None` crashes peft 0.17.1 on every manifest | Step 1 fix |
| 2 | Harness: default `--trainable-parameter-tolerance 0.20` | Always pass `0` |
| 3 | Harness: always trains (no evaluate-only mode); no W&B; saves mean `train_loss`, not the final loss; doesn't record the test file's sha256 | Rerun at the chosen lr for the test run; notebook for untuned/full FT; log W&B afterwards; final loss from stdout; sha256 by hand |
| 4 | Harness: silently drops eval prompts that don't fit 1,024 tokens (prompt + target) | Check `n` every run |
| 5 | Harness: `read_rows` on a `{"train", "eval"}` dict reads `"train"` for both files | Split `raft_examples.json` (§2) |
| 6 | NB6: the Llama revision is not pinned (tokenizer and models load `main`); the harness pins `01c7f73…` | Record it. `main` should be the same weights; check that `HfApi().model_info("meta-llama/Llama-2-7b-hf").sha` equals `01c7f73…` |
| 7 | NB6: the section 4 labelling cache (`outputs/nb6_raft/calibration_labelled.csv`) is keyed on the **ID set only** | **Delete it** if you change prompts, model or `MAX_NEW_TOKENS` with the same IDs |
| 8 | NB6: section 4 labels in fp16; the harness evaluates in bf16 | Minor; labels are descriptive of the base model |
| 9 | `gold_docs` corruption replaces only the gold documents; in ~4 of 32 of Martin's pairs the answer also appears in a distractor, so the corrupted prompt still contains it | Known weakness of the shared rule; mention it if faithfulness is low |
| 10 | Faithfulness footnote: Martin's numbers use a first-answer-token metric on 32 questions; NB6 uses the whole-answer log-prob on N questions | Not directly comparable; footnote on the poster |
| 11 | The "soft" success rule is a median split (~50/50 by construction) | Never use it for the B2 gate |
| 12 | NB6 `signal_ok = false` → ROADMAP says don't present ContrastLoRA as a recommended placement on RAFT; the manifests carry a warning | Train it anyway and report it as a "weak signal / negative test" row, with the signal numbers (D74) |
| 13 | Re-running NB6's R2 cell overwrites Ethan's R2 report | Skip it |

---

## 8. First follow-up after the poster

**RAFT at ~1,000 training examples** (instead of 128). Every result so far, including the baselines, is at 128. Placement effects may change with more data. Ethan may offer to run it.
