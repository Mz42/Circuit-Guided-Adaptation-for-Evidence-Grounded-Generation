# ContrastLoRA Roadmap

*Written 2026-11-28, after the midway report. This file replaces the notebook plan in `HANDOFF.md` §3. It is meant to be read top to bottom, on its own.*

---

## 0. Status and handoff *(updated 2026-11-30; read this first)*

Ethan's part (method development on Pythia) is ending. The work passes to **Jaden** (RAFT) and **Martin** (update method). **Poster due 2026-12-02; results freeze the night of 2026-12-01.** Sections 1–11 below are the original plan and the record of how NB1–NB4 were run; this section says where things stand and what is left. Decisions: `DESIGN_LOG.md` D61–D77.

### 0.1 Who does what
| Person | Owns |
|---|---|
| **Ethan** | Pythia development and evaluation (NB1–NB4, done); the two remaining tasks R1–R2 (§0.3); the handoff notes |
| **Jaden** | RAFT: the calibration set and success rule for ContrastLoRA, running NB6 for ContrastLoRA's placement, and **all RAFT training and evaluation** (§0.4 B) |
| **Martin** | A weight-update method other than plain LoRA, possibly using circuit information: first on Pythia arithmetic (§0.4 A), then given to Jaden for RAFT. **Already done (commit `6f5cae2`, 2026-11-29):** CircuitLoRA's layer selection on RAFT (EAP-IG on Llama-2-7B, 32 calibration questions; layers 0, 5–11) and the CircuitLoRA and Random manifests; see `RAFT/results/raft/circuitlora_eap_v1/README.md`. |

### 0.2 What is done (Ethan), with outcomes
All results: `results/` (pulled from Drive); every training run: `results/runs_nb*.csv`; every decision with evidence: `results/decisions.json`.

| Notebook | Outcome |
|---|---|
| **NB1** categories | 6 Pythia arithmetic categories kept (function slope 1–10 and 11–20; add/nocarry 301–500; sub/noborrow 301–500; add/carry 1–100; sub/borrow 101–300). Llama-2 arithmetic has no room for placement to matter (random placement scores 96–100% on the add/sub and function cells), so stage 2 skips straight to RAFT (D64). |
| **NB2** signal check | Passed: "differ" stability 0.91, overlap with AttrSize 0.70 (exactly at the 0.7 guide). Circuits reproduce 89–96% of the model's behavior. ContrastLoRA's picks are mostly AttrSize's (7 of 10 modules at medium), partly by construction: "differ" only scores edges inside the top-5% circuits, which is itself a size filter (D68). |
| **NB3** tuning (validation) | Placement matters a lot (placements range 38–83 vs seed noise 0.7). Frozen recipe: whole **layers**, "differ", half-and-half mapping, no shuffled-label null, learning rate 8e-4 (small, medium) / 4e-4 (large). Layers were chosen because two late-layer-only placements failed; by average accuracy, modules were better (79.6 vs 66.9) (D69). |
| **NB4** final test (3 seeds, 2,000 problems) | Final table at the **module** unit (step 4.8, D78) below; the layer-unit run (steps 4.3–4.6) is the development record. |

**Final Pythia table: ContrastLoRA at the module unit** (NB4 step 4.8, D78; test accuracy %, mean ± SD of 3 seeds; budgets = adapters worth 1 / 2 / 5 layers at rank 32). ContrastLoRA, AttrSize and Random pick modules; CircuitLoRA always picks whole layers.

| Method | small | medium | large |
|---|---|---|---|
| **ContrastLoRA** (modules, "differ") | **81.03 ± 0.73** (1.11M) | **84.12 ± 0.55** (2.23M) | **85.88 ± 0.42** (5.24M) |
| AttrSize (modules) | 81.03 (same set as ContrastLoRA) | 82.88 ± 1.19 (2.16M) | 85.33 ± 0.13 |
| CircuitLoRA (whole layers) | 79.75 ± 0.96 (1.05M; layer 0) | 82.73 ± 0.64 (2.10M; layers 0, 4) | 83.93 ± 0.40 (layers 0, 3, 4, 5, 6) |
| Random (modules, new set per seed) | 75.33 ± 2.78 | 80.05 ± 2.25 | 83.05 ± 0.69 |

Comparisons (points, 95% paired-bootstrap CI over test problems pooled over seeds; **bold** = CI excludes 0):

| Comparison | small | medium | large |
|---|---|---|---|
| **ContrastLoRA − CircuitLoRA** (primary at medium) | +1.28 [−0.02, +2.60] | **+1.38 [+0.25, +2.52]** | **+1.95 [+0.77, +3.13]** |
| ContrastLoRA − AttrSize | same set | **+1.23 [+0.27, +2.22]** | +0.55 [−0.32, +1.42] |
| ContrastLoRA − Random | **+5.70 [+4.40, +7.02]** | **+4.07 [+3.00, +5.15]** | **+2.83 [+1.83, +3.83]** |
| CircuitLoRA − Random | **+4.42 [+2.97, +5.90]** | **+2.68 [+1.42, +3.93]** | +0.88 [−0.35, +2.10] |

All nine ContrastLoRA − CircuitLoRA per-seed differences are positive. References: untuned 23.0; LoRA rank 2 on all modules 78.38; LoRA rank 16 on all modules (12.6M) 83.87; full fine-tuning 82.62. CircuitLoRA's own mixed-rank setup (rank 32 on top 5 layers, rank 8 elsewhere; layers for both): CircuitLoRA 85.28, ContrastLoRA 83.95, Random 82.45; ContrastLoRA − CircuitLoRA **−1.33 [−2.20, −0.45]**.

Development record, NB4 at the layer unit (frozen recipe, D69): ContrastLoRA 79.75 / 84.42 / 85.08, AttrSize 74.85 / 84.42 / 84.90, CircuitLoRA as above, layer Random 71.33 / 79.97 / 82.40; ContrastLoRA − CircuitLoRA at medium +1.68 [+0.55, +2.85]. Outputs: `results/nb4_final/step4.8_module_final/` (final), `step4.3_selected/`, `step4.6_report/`, `step4.7_modules/` (layer unit, R1).

**What this supports (for the poster):**
1. Placement matters on Pythia arithmetic: random placements range 38–83 on validation against 0.7 seed noise, and ContrastLoRA beats module-level Random by 2.8–5.7 points on test at every budget.
2. Placing adapters by EAP-IG on the base model alone beats CircuitLoRA **without its preliminary fine-tune**: +1.38 at medium (primary), +1.95 at large, +1.28 at small (CI touches 0); every seed positive. No prior paper in `papers/` compares frozen-model placement against CircuitLoRA.
3. The success/failure contrast adds +1.23 over attribution size alone at medium; at large +0.55 (not significant); at small both pick the same modules. The small budget's share of the model (0.07%) is the size of default LoRA (RAFT's rank-8 q/v LoRA is 0.06% of Llama-2-7B).
4. In CircuitLoRA's own mixed-rank setup, CircuitLoRA wins by 1.33 (CI excludes 0).
5. Caveats: the module unit was adopted after NB4's layer results, by D70's rule fixed before any module result (module vs layer tied at medium, −0.30); ContrastLoRA's module sets carry 6% more parameters than CircuitLoRA's at small and medium (report `n_params`); module sets were never compared with CircuitLoRA on validation (at the layer unit the medium sets tied there, −0.2).

### 0.3 Remaining for Ethan (before handoff)
| # | Task | Status |
|---|---|---|
| **R1** | **Module-level test** (design fixed in D70 before running): ContrastLoRA "differ" and "underused" and AttrSize as **module** sets at medium and large, 3 seeds, train on train, score on test, learning rate per budget as frozen. Answers (a) ContrastLoRA vs AttrSize where they choose differently, (b) modules vs layers (module "differ" vs NB4's layer "differ"). Added as NB4 step 4.7; the run cache skips everything NB4 already trained. Reported as an analysis added after the frozen recipe. | **done** (D75): unit = module; module C − AttrSize +1.23 [+0.27, +2.22] at medium |
| **R2** | **First real run of Llama-2 EAP-IG, on real HotpotQA prompts** (stand-alone R2 section at the top of NB6; run the setup cell and the R2 cell only). The Llama-2 path in `lib/attribution.py` is written (multi-token log-prob metric, memory-saving load, circuit-edges-only storage) but has only been tested in parts with Llama's tokenizer, never on the 7B model. On ~3 RAFT-format prompts, R2 calls the same functions Jaden will use for the full run (loader → per-problem scores → circuit-edge subset → `load_scores`). It reports peak GPU memory, time per prompt, prompt length, whether the scores are finite and round-trip, whether the shares sum to ~1, and the disk size per problem. Bugs it finds are fixed by Ethan before handoff. The corruption rule used here is a placeholder; the real one is Jaden's call. | **done** (D76): passes in bf16; 42.4 GB peak, 50.4 s per prompt; fp32 OOM |
| R4 | **NB6 tooling (D71):** `MODULE_SPACE="qv"`, budget 4,194,304, unit from R1; Martin's `gold_docs` corruption as the default rule; calibration prompts ending at `Final answer:`; F1 success rule; exclude-ID files (`RAFT/calibration/exclude_ids/`); model switch for Pythia-on-RAFT (`MODEL_ID`; Pythia: 1,048,576, all 4 module types). Port of Martin's rule in `lib/data.py` (`gold_docs_corruptions`, test `tests/test_raft_pairs.py`). | built, reviewed, smoke-tested at both units; NB6 stops until R1 has written `module_analysis` |
| **R5** | **Module table, final (D78):** NB4 step 4.8. ContrastLoRA's official unit is module (D75's rule). Trains ContrastLoRA-module at small (= AttrSize-module there) and Random-module at all three budgets, 3 seeds (12 runs, step 4.3 protocol); reuses step 4.7 and step 4.3's CircuitLoRA. Reports the module table and D71's comparisons with paired bootstrap CIs: primary ContrastLoRA-module − CircuitLoRA at medium; also the mixed-rank CI. Outputs `outputs/nb4_final/step4.8_module_final/` (`summary.csv`, `comparisons.json`, `sets.json`, `acc_vs_budget.png`), decision `headline_pythia_module`. Run all on NB4: every earlier run is skipped. | **done** (D79): C − CircuitLoRA +1.38 [+0.25, +2.52] at medium; table in §0.2 |
| R3 | Handoff notes: `HANDOFF_RAFT.md` (Jaden), `HANDOFF_UPDATE_METHOD.md` (Martin), written after R1–R2. | to do |

### 0.4 Evaluation protocols: who runs what, exactly
Every method is *where the adapters go* (placement) × *how they are updated* (update rule: plain LoRA, or Martin's rule "M", name to be chosen). Every comparison holds the **trainable-parameter count fixed** (the midway report's contribution 2), and pairs methods by seed and by test question.

**Comparisons fixed in advance, the same on both tasks (D71).** C = ContrastLoRA.
- *Placement (plain LoRA):* C − Random; **C − CircuitLoRA (primary)**; C − AttrSize; CircuitLoRA − Random; C − standard LoRA (RAFT only; on Pythia the reference rows play this role). RAFT also (D72): C-all − C (does the q/v restriction hurt?); C-all − Random-all.
- *Update rule:* C + M − C; C + M − CircuitLoRA; CircuitLoRA + M − CircuitLoRA (D73). Pythia also: AttrSize + M − AttrSize; C + M − AttrSize + M.
- Each: mean over seeds, 95% paired-bootstrap CI over test questions (pooled over seeds), and the per-seed differences. One primary comparison per task; the rest are secondary, with no multiple-comparison correction (say so on the poster).

#### A. Pythia arithmetic: Martin (his update rule), building on Ethan's finished runs
| | Setting |
|---|---|
| Model and data | Pythia-1.4B-deduped; the 6 categories; `outputs/data/pythia/train.csv` (4,500), `validation.csv` (1,000), `test.csv` (2,000). Never train or tune on test. |
| Training | `lib/train.py` exactly as in NB4 (4 epochs, batch 8 × grad-accum 4, weight decay 0.01), with `RunConfig(update="<your entry in UPDATE_METHODS>")` (`lib/lora.py`; the `update` field passes it to `lora.apply`, added 2026-11-30, D73). New method names, so cached NB4 runs are untouched. Rows go to `outputs/runs_martin.csv` (D72). |
| Placements (fixed; don't re-select) | From `results/nb4_final/step4.2_freeze/sets.json` (layers) and, for module sets, `results/nb2_signal/step2.8_candidates/candidate_sets.json` (keys `contrast|differ|half|module|<budget>`, `attrsize|half|module|<budget>`; the sets R1 trains). **All three budgets (D73), medium first:** small C = CircuitLoRA = {0}, AttrSize {13}; medium C = AttrSize = {0, 13}, CircuitLoRA {0, 4}; large C {0, 11, 13, 14, 15}, AttrSize {0, 6, 11, 13, 15}, CircuitLoRA {0, 3, 4, 5, 6}. Run every distinct (placement, budget) set + M; see §0.4 E. |
| Budget | Your update's trainable parameters must equal the plain-LoRA set's count (e.g. 2,097,152 for the medium layer sets) to within half a module; adjust your rank (or equivalent) to hit it, and record `n_params`. **Every** trainable parameter of M counts (scales, gates, magnitude vectors included), and all of them sit in the placement's modules (D71). |
| Learning rate | Plain LoRA uses 8e-4 at medium (tuned in NB3). Your rule may need its own: try 3 rates on **validation** with the ContrastLoRA placement, 2 seeds (6 runs); keep the best (within 0.5 points, the one closer to 8e-4). **If the chosen rate is above 8e-4** (the top of plain LoRA's grid), also run plain LoRA at that rate on validation (2 seeds) and, if plain LoRA is also better there, rerun plain LoRA at that rate on the medium C and CircuitLoRA sets (3 seeds each) and use those in the medium comparisons (D71, D74), so "M beats LoRA" can't just mean "higher rate". At the small budget, reuse M's medium rate; at large, half of it (plain LoRA's large rate is half its medium rate, 4e-4 vs 8e-4). No new search (D73). |
| Test runs | Seeds 0, 1, 2 (the same as NB4, so runs pair up), on every distinct set at the three budgets (~21–24 runs, ~1–3 min each; medium first). Optional: Random + M on NB4's three random medium sets, to show whether M helps everywhere or only on good placements. |
| Which sets (R1 → module, D75) | Definition "differ". Medium and large: the module sets for C and AttrSize (`candidate_sets.json`); CircuitLoRA always whole layers. Small: the layer sets (C = CircuitLoRA = {0} vs AttrSize = {13}, where the success/failure contrast won by +4.9) **and** the C-module set (identical to AttrSize's at small), whose 3 plain-LoRA runs NB4 step 4.8 now trains (D78; reuse them, method `contrast_module`, budget small). The plain-LoRA counterpart of every other "+ M" run is the NB4 step 4.3 or 4.7 run with the same set and seed. |
| Comparisons fixed in advance | The shared list above (update-rule part), plus C + M − AttrSize + M (does the success/failure idea still matter under M?). Reuse NB4's `paired_bootstrap` over the 2,000 test problems. |
| Getting M to RAFT | Deliver M as an option of the RAFT harness (`RAFT/raft_circuitlora_train_eval.py`; it builds adapters with peft directly and does not import `lib/lora.py`) **by Dec 1 noon**, so Jaden can run C + M. On RAFT, M's rate = the RAFT placement rate × (M's Pythia rate / 8e-4). |
| Reported | Test accuracy overall and per category, `n_params`, minutes, GPU; rows appended to `outputs/runs_martin.csv` and logged to W&B. The plain-LoRA numbers to compare against are in §0.2 (ContrastLoRA 84.42, CircuitLoRA 82.73 at medium). |

#### B. RAFT HotpotQA: Jaden (all training and evaluation), with placements from Martin and NB6
**Order of work (D71; the runs that don't need NB6 start first, because NB6 attribution is the critical path):**
1. Fix the harness bug: `rank_pattern=... or None` → `or {}` and the same for `alpha_pattern` (`RAFT/raft_circuitlora_train_eval.py:209-210`). Without it, `get_peft_model` crashes on **every** manifest, Martin's included (peft 0.17.1). **Fix the evaluation code before any test-set row (D74):** turn the KV cache on before `generate` (training turns it off), plus batched generation if one evaluation still takes > ~45 min; untuned is scored through the harness at lr 0. Then smoke-test one manifest end to end.
2. Build the ~1,000-question test set; time one evaluation.
3. Standard LoRA through the harness; learning-rate sweep; Random ×3; CircuitLoRA.
4. Calibration file → NB6 → ContrastLoRA and AttrSize.
5. ContrastLoRA + M, once Martin's harness option works.
6. B2 gate.

| | Setting |
|---|---|
| Model and data | Llama-2-7B; 128 training questions; 25-question pilot set (smoke tests and the learning-rate sweep only); **test set of ~1,000 questions** (D71): the old 200 (`expanded_eval_200_v1`) plus ~800 new ones chosen by the same rule (HotpotQA validation, streaming shuffle; excluding the 128/25 IDs and every calibration ID; prompt + target must fit 1,024 tokens). Score each (method, seed) once; no re-scoring after looking. Check `n` equals the test-set size in every metrics file (the harness silently drops prompts over `max_seq_len`). **If one evaluation takes more than ~45 min**, add batched generation to the harness or fall back to 500 questions. |
| Budget and modules | 4,194,304 trainable parameters for every method; **q_proj/v_proj only** (except the D72 "-all" pair: all 7 module types, within half a module) (the module space of the baseline LoRA and of Martin's CircuitLoRA files). Placement methods use rank 32, alpha 64, dropout 0.05 (Martin's manifests); standard LoRA is rank 8 in every layer (same count). Every manifest should hit the count exactly (q/v modules at rank 32: 262,144 each); check `trainable_parameters` in each run's output, since the harness's default tolerance is 20%. |
| Training | The harness settings of the standard-LoRA baseline (epochs 1, grad-accum 8, prompt format, decoding: greedy, 128 new tokens) for every method; only the manifest and the learning rate change. |
| Learning rate | Standard LoRA: 2e-4 (its own setting). **Placement rows:** sweep 2e-4 / 4e-4 / 8e-4 on the CircuitLoRA manifest (3 runs), scored on the 25 pilot questions plus final training loss; use one rate for every placement row (Random, CircuitLoRA, ContrastLoRA, AttrSize); take a higher rate only if it is clearly better (pilot noise is about ±9 points). Log the final training loss of every run. |
| Seeds | **Seed 423** for every row (the seed of the existing baselines and the harness default). Random: run all 3 random manifests (how much random placements vary is part of the answer). Extra seeds (424, 425) only for ContrastLoRA and CircuitLoRA, if time allows. |

| Row | Placement source | Status |
|---|---|---|
| 1 Untuned | — | done on the 200 (4.0% exact match); re-score on the full test set |
| 2 Standard LoRA (rank 8, q/v, all 32 layers) | a 64-module rank-8 manifest | 35.0% on the 200, trained **outside** the harness; **retrain through the harness** (~2 min) and score on the full test set |
| 3 Full fine-tuning | — | 40.0% on the 200; re-score on the full test set if its checkpoint exists, otherwise report it on the 200 only |
| 4 Random | unit = layer: `RAFT/configs/random_layers_seed{0,1,2}.json` (Martin); unit = module: NB6's 3 module-level random manifests | to train |
| 5 CircuitLoRA (q/v in layers 0, 5–11) | `RAFT/configs/circuitlora_manifest.json` (Martin) | to train |
| 6 ContrastLoRA | NB6 manifest (q/v; unit = R1's recommendation: 8 whole layers or 16 modules) | NB6, then train |
| 7 AttrSize | NB6 manifest (`attrsize`) | **required** (D71); NB6, then train |
| 8 ContrastLoRA + M, CircuitLoRA + M (D73) | rows 6 and 5 manifests, Martin's update rule (harness option); optional: standard LoRA + M | after Martin's rule works |
| 9 ContrastLoRA-all, Random-all (D72) | NB6 `manifest_contrastlora_all.json`, `manifest_random_all_seed6000.json`: all 7 module types, module unit, 4.19M within half a module | NB6, then train |

| | Setting |
|---|---|
| Metrics | Exact match (primary), token F1, and **parse rate printed next to exact match** (unparsed answers count as wrong, so a placement that changes the output format moves exact match); overall, and per HotpotQA `type` (bridge vs comparison; join `type` by `id`, descriptive only). |
| Comparisons fixed in advance | The shared list above (§0.4, top). Primary: ContrastLoRA − CircuitLoRA. If NB6's signal check fails, ContrastLoRA is still trained and reported as a weak-signal row (D74). Random = the mean over the 3 random sets. Each with a paired bootstrap over the test questions. Noise: on 1,000 questions at one seed, a paired difference has a 95% CI of about ±3.4 points (on the old 200, about ±7.7); state the minimum detectable effect on the poster. |
| Logging | `RAFT/results/raft/runs_raft.csv`, one row per (method, update rule, seed): manifest, `n_params`, learning rate, final training loss, exact match, F1, parse rate, n, GPU, minutes. W&B run name `raft/{model}/{placement}/{update}/s{seed}` in project `ContrastLoRA` (team `ethantran-carnegie-mellon-university`). Ethan merges the final poster table on Dec 1 night. |
| Also reported | NB6's signal check (stability, overlap with AttrSize) and the faithfulness of ContrastLoRA's success/failure circuits, next to Martin's CircuitLoRA faithfulness (−0.08 before, 0.18 after; CircuitLoRA's bar is 0.7). Low faithfulness means a weak placement signal for both methods. Footnote: the two are not directly comparable (Martin: first-answer-token metric, 32 questions; NB6: whole-answer metric, N questions). |

#### B2. RAFT HotpotQA on Pythia-1.4B: Jaden, gate only for the poster (D71)
**Gate** (minutes): base Pythia-1.4B on 100 calibration-pool prompts (never the 128/25/test questions) in the same format NB6 uses (ending at `Final answer:`), labelled with the **F1 rule** (an absolute rule; NB6's "soft" rule gives ~50/50 by construction and must not be used here). Pass if ≥ 5% are successes; also report the calibration size needed for ≥ 30 successes and ≥ 30 failures per group (about 30 / success rate per group). Report the result either way.

Only if B is finished and the gate passes, run the same rows and comparisons as B on Pythia, with these differences:
| | Pythia-1.4B setting |
|---|---|
| Budget | 1,048,576 trainable parameters (0.07% of the model, the same share as RAFT's 4.19M on Llama-2; Pythia's "small" budget = one whole layer at rank 32) |
| Module space | Pythia has fused attention (`query_key_value`) with no separate q/v, so use all 4 Pythia module types for every placement method |
| Standard LoRA baseline | One uniform rank on `query_key_value` in all 24 layers: rank 5 = 983,040 (6% under the budget; state it) |
| Full fine-tuning, untuned | New runs |
| Harness | No code change: `--model-id EleutherAI/pythia-1.4b-deduped --model-revision <Pythia commit>` (the default revision is Llama's) |
| CircuitLoRA | Martin's `RAFT/circuit_analysis/` notebook is hard-coded to Llama (32 layers, q/v), so it needs porting; or `scoring.circuitlora_layer_ranking`. "After" model: Pythia standard LoRA |
| ContrastLoRA, AttrSize, Random | NB6 with `MODEL_ID` set to Pythia (R4) |
| Learning rate, seeds | Same procedure as B |

#### C. Pythia: Ethan (finishing)
NB4 (done), R1 module test, R2 Llama check, R4 NB6 tooling (§0.3), Pythia poster panels, merging the final poster table.

#### D. Coverage matrix (every cell has an owner)
| Task / model | Placement | Plain LoRA | Martin's update (M) |
|---|---|---|---|
| Arithmetic / Pythia | Random | Ethan, done | Martin (optional) |
| | CircuitLoRA | Ethan, done | **Martin** |
| | AttrSize | Ethan, done (+ R1 modules) | **Martin** |
| | ContrastLoRA | Ethan, done (+ R1 modules) | **Martin** |
| | References (untuned, LoRA r2/r16, full FT) | Ethan, done | — |
| RAFT / Llama-2 | Untuned, full FT | Jaden (re-score on the full test set) | — |
| | Standard LoRA | Jaden (retrain through the harness) | — |
| | Random | placement Martin (done) or NB6; train Jaden | — |
| | CircuitLoRA | placement Martin (done); train Jaden | **Jaden** (D73) |
| | ContrastLoRA | placement Jaden via NB6; train Jaden | **Jaden** (Martin's harness option) |
| | AttrSize | **Jaden via NB6 (required)** | — |
| | ContrastLoRA-all, Random-all (D72) | Jaden via NB6 | — |
| RAFT / Pythia | gate | Jaden (tooling: Ethan's R4) | — |
| | all rows of RAFT / Llama-2 | Jaden, only if B is done and the gate passes | — |
| Arithmetic / Llama-2 | — | dropped (no room for placement, D64/D70) | — |

#### E. Every remaining run (who, model, task, set, seeds)
C = ContrastLoRA ("differ"), M = Martin's update rule. "Eval" = scoring a model without new training. Plain-LoRA counterparts of every "+ M" run already exist (NB4 / R1), paired by seed.

**Pythia-1.4B, arithmetic (test 2,000; validation 1,000)**
| Who | Run | Placement (set) | Budget | Seeds | Scored on | # |
|---|---|---|---|---|---|---|
| Ethan (R1) | C-module, plain | `contrast\|differ\|half\|module` | medium, large | 0–2 | test | 6 |
| Ethan (R1) | C-module "underused", plain | `contrast\|underused\|half\|module` | medium, large | 0–2 | test | 6 |
| Ethan (R1) | AttrSize-module, plain | `attrsize\|half\|module` | medium, large | 0–2 | test | 6 |
| Martin | C + M, learning-rate search (3 rates) | C, layers {0, 13} | medium | 0, 1 | validation | 6 |
| Martin | plain LoRA at M's rate (only if M's rate > 8e-4) | C, layers {0, 13} | medium | 0, 1 | validation | 2 |
| Martin | **C + M**, **AttrSize + M**, **CircuitLoRA + M** | C-module, AttrSize-module (R1 → module, D75); CircuitLoRA {0, 4} | medium (first) | 0–2 | test | 9 |
| Martin | **C + M**, **AttrSize + M** | layer sets: C = CircuitLoRA = {0}; AttrSize {13} | small | 0–2 | test | 6 |
| Martin | **C-module + M** and its plain-LoRA run (D75) | `contrast\|differ\|half\|module\|small` (= AttrSize's module set at small) | small | 0–2 | test | 6 |
| Martin | **C + M**, **AttrSize + M**, **CircuitLoRA + M** | C-module, AttrSize-module; CircuitLoRA {0, 3, 4, 5, 6} | large | 0–2 | test | 9 |
| Martin (only if D74 applies) | plain LoRA at M's rate | C-module, CircuitLoRA | medium | 0–2 | test | 6 |
| Martin (optional) | Random + M | NB4's 3 random medium sets | medium | as NB4 | test | 3 |

**Llama-2-7B, RAFT HotpotQA (test ~1,000; pilot 25; seed 423)**
| Who | Run | Placement (manifest) | # train | # eval |
|---|---|---|---|---|
| Jaden | Untuned | — | 0 | 1 |
| Jaden | Full fine-tuning | — (re-score if the checkpoint exists, else the old 200 only) | 0 | 1 |
| Jaden | Standard LoRA, rank 8, lr 2e-4 | all 32 layers' q/v (64 modules) | 1 | 1 |
| Jaden | Learning-rate sweep, 2e-4 / 4e-4 / 8e-4 | CircuitLoRA | 3 | 3 on the pilot set; the harness has no evaluate-only mode, so the CircuitLoRA test run reruns the chosen rate (~2 min of training) |
| Jaden | **CircuitLoRA** | `RAFT/configs/circuitlora_manifest.json` | 1 (rerun at the chosen rate) | 1 |
| Jaden | **Random ×3** | unit = layer: `RAFT/configs/random_layers_seed{0,1,2}.json`; unit = module: NB6 `manifest_random_seed600{0,1,2}.json` | 3 | 3 |
| Jaden | **ContrastLoRA** (q/v) | NB6 `manifest_contrastlora.json` | 1 | 1 |
| Jaden | **AttrSize** (q/v) | NB6 `manifest_attrsize.json` | 1 | 1 |
| Jaden | **ContrastLoRA-all** (all 7 module types, D72) | NB6 `manifest_contrastlora_all.json` | 1 | 1 |
| Jaden | **Random-all** (D72) | NB6 `manifest_random_all_seed6000.json` (the other two if time) | 1 | 1 |
| Jaden | **ContrastLoRA + M** | NB6 `manifest_contrastlora.json` + Martin's harness option | 1 | 1 |
| Jaden | **CircuitLoRA + M** (D73) | Martin's manifest + M | 1 | 1 |
| Jaden (optional) | Standard LoRA + M (M without placement) | q/v in all 32 layers + M | 1 | 1 |
| Jaden (optional) | Seeds 424, 425 for ContrastLoRA and CircuitLoRA | as above | 4 | 4 |

Required: ~13 trainings and ~13 test evaluations (evaluation on ~1,000 questions is the main cost). No-training work: NB6 (labelling, attribution, signal check, faithfulness), Ethan's R2.

**Pythia-1.4B, RAFT (Jaden):** the gate only (base Pythia on 100 calibration-pool prompts, F1 rule; no training). The full B rows only if B is done and the gate passes (§0.4 B2).

### 0.5 Already done for you vs what you decide
**Jaden (RAFT).** *Done:* the library: EAP-IG with the multi-token Llama-2 metric (`attribution.py`), circuits, contrast and AttrSize scores (`scoring.py`), the budget filler and manifests in your harness's format, stating rank, alpha and dropout so they override its rank-8 default (`budget.py`, `select.py`); the NB6 skeleton (§9) with each section's decision rule; R2's Llama check. *Set for you (D71):* module space q/v, budget 4,194,304, unit from R1; Martin's `gold_docs` corruption as the default rule (the same rule as CircuitLoRA); calibration prompts ending at `Final answer:` (Martin's `to_attr_prompt`); the F1 success rule as the default; exclude-ID files in `RAFT/calibration/exclude_ids/`. *You decide:* the calibration set (HotpotQA training questions, none from the 128/25/test sets; the 32-example set gives about 1 exact-match success, too few) and its `category` column; the F1 threshold; what to do if long prompts don't fit in memory (R2's result, §9 item 2). *Known bug in your harness, fix first:* `rank_pattern ... or None` → `or {}` (§0.4 B step 1).

*What NB6 does for you, section by section* (it takes you from a calibration file to manifests your harness trains; everything after that is in your harness):
| NB6 section | What it does | Your input |
|---|---|---|
| R2 (top) | First real run of Llama-2 EAP-IG on 3 RAFT prompts: memory, time, numeric checks (Ethan runs it before handoff) | none |
| Config | Your settings in one cell | `MODEL_ID` (Llama-2 or Pythia), calibration file path, excluded-ID lists (add the new test IDs), `SUCCESS_RULE` / F1 threshold, `IG_STEPS` |
| 1 Load calibration | Reads the file (JSON or CSV: `id, prompt, answer, gold_titles, category`), drops any question in the exclude lists, rewrites each RAFT prompt to end at `Final answer:`, splits each category into short- and long-answer groups, checks the context length | the file |
| 2 Long-prompt check | Memory and time per prompt on your file, and the projected hours for the full set | — |
| 3 Corruption rule | Makes a same-length "twin" of each question: Martin's `gold_docs` rule first (both gold documents replaced by same-length distractor text; the answer stays the same), the whole-word entity swap as fallback; keeps the first that works for ≥ 90% | confirm |
| 4 Success labels | Base Llama-2 answers every calibration question (cheap); marks right or wrong under `SUCCESS_RULE`; drops cells short of 30 right / 30 wrong; keeps at most 40 right + 40 wrong per cell for attribution (D77) | the rule, the pool size |
| 5 Attribution and signal check | EAP-IG on every question → success and failure circuits → ContrastLoRA and AttrSize module scores → stability and overlap with AttrSize (guides 0.5 / 0.7) | — |
| 6 Selection | Budget filler picks ContrastLoRA, AttrSize and 3 matched Random sets at exactly 4,194,304 parameters (q/v; 8 whole layers or 16 modules, per R1) | — |
| 7 Manifests | JSON files your harness reads: modules, rank, alpha, dropout 0.05, expected parameter count | — |

*Not in NB6:* CircuitLoRA on RAFT (**done by Martin**, commit `6f5cae2`: manifests in `RAFT/configs/`), all training and evaluation (yours, §0.4 B), and Martin's update method on RAFT.

*Why these NB6 defaults:* `MODULE_SPACE = "qv"` is the module space of Martin's CircuitLoRA and Random files and of the LoRA baseline, and Martin's corruption rule gives both methods the same corruption rule (not identical pairs: NB6 draws distractor text from the whole calibration set). Note: Martin's 32 calibration questions come from the 128 training questions (allowed for CircuitLoRA's selection); ContrastLoRA needs many more questions with both right and wrong answers, so build a larger set from HotpotQA's training split as described below.

*Suggested tests for the Llama-2 knobs* (yours to run; in order of importance; only the last needs training decisions):
1. **Success rule:** count right and wrong answers under each candidate rule on the calibration set (minutes, no training). Use the rule that gives ≥ 30 of each per group.
2. **Signal check** (NB6 section 5, comes with the attribution run): stability and overlap with AttrSize for "differ" and "underused". If ContrastLoRA overlaps AttrSize heavily on RAFT too, say so; it was the main finding on Pythia.
3. **IG steps:** 5 vs 20 on ~20 prompts, compare the top modules (≥ 80% shared → 5 steps). Long prompts may need more steps than arithmetic did.
4. **Learning rate:** the 3-rate sweep in §0.4 B (pilot set + training loss), one rate for every placement row.

*Pythia on RAFT:* the gate only, for the poster (§0.4 B2). Pythia would give a second model with our recipe and EAP-IG already proven on it and ~10× cheaper attribution; the full rows run only if B is finished.

*Calibration set and categories (suggestion).* Calibration questions are used only to label the base model's right and wrong answers and to find circuits; they are never trained on or scored. Draw them from HotpotQA's own training split (~90k questions), excluding the 128/25/test IDs, not from the 128 training examples. Categories can come from HotpotQA's built-in fields: `type` (bridge vs comparison) to start, adding `level` (easy/medium/hard) only if each category still gets ≥ 30 right and ≥ 30 wrong per answer-length group. Other options: answer type (yes/no, entity, number). Size: at a success rate p, each group needs about 30 / p questions (e.g. ~150 at 20%, ~750 at 4%), so pick the success rule first, then size the set using the per-prompt time from R2.

*Suggested skeleton for the RAFT evaluation notebook* (one place for every run, so the comparisons don't get mixed up):
| Section | Contents |
|---|---|
| 0. Fixed settings | Model, budget 4,194,304, learning rates (standard LoRA 2e-4; placement rows from the sweep), epochs, seed 423, the frozen ~1,000 test IDs (old 200 as a subset), decoding settings, metrics (exact match, token F1, parse rate). Nothing below changes these. |
| 1. Methods table | One row per method: name, placement source (standard q/v, Random, CircuitLoRA, ContrastLoRA), update rule (LoRA or Martin's), manifest path, expected parameter count. Every later cell loops over this table; adding a method means adding a row. |
| 2. Sanity checks | Each manifest loads in the harness; trainable parameters match the budget exactly; no test ID appears in training or calibration data; the test file's sha256 and `n` are the same for every run. |
| 3. Baselines | Untuned (re-score), standard LoRA (retrain through the harness), full fine-tuning (re-score if the checkpoint exists, else the 200 only). The old 4.0 / 35.0 / 40.0 stay as the historical numbers on the 200. |
| 4. Placement runs, plain LoRA | Learning-rate sweep, then Random ×3, CircuitLoRA, ContrastLoRA, AttrSize. |
| 5. Update-method runs | ContrastLoRA + M (CircuitLoRA + M if time), once Martin's update is a harness option. |
| 6. Evaluation | Every model on the same test questions with the same decoding; overall and per `type`; parse rate next to exact match. |
| 7. Comparisons fixed in advance | The shared list (§0.4, top); primary ContrastLoRA − CircuitLoRA. Each with a paired bootstrap over the test questions (95% CI about ±3.4 points at 1,000 questions, one seed). |
| 8. Results | One table (method × metric) plus a row per run in `RAFT/results/raft/runs_raft.csv` (§0.4 B, Logging); W&B `raft/{model}/{placement}/{update}/s{seed}`. |
| (optional) Pythia block | The same sections for Pythia-1.4B, after the gate above. |
Rule: any tuning uses the 25-question pilot set, never the test questions.

**Martin (update method).** *Done:* a Pythia test bed (6 categories, fixed train/validation/test sets, ~3 min per run) with every comparison row already measured (§0.2); the swap point: add your adapter to `UPDATE_METHODS` in `lib/lora.py` and `train.py` runs it with the same budget accounting, caching and W&B logging; circuit information you may use: per-module scores for every definition and mapping (`results/nb2_signal/step2.8_candidates/module_scores.csv`), the frozen placements and manifests (`results/nb4_final/step4.2_freeze/`), the success and failure circuits (recomputed with `scoring.circuits` from the per-problem scores in `big/scores/nb2_signal_calib_ig5/` on Drive; `big/circuits/nb4/` holds CircuitLoRA's before/after circuits). *You decide:* the update rule and how circuit information enters it (e.g. ranks proportional to module scores, per-head adapters, initialization from circuit directions); its name; how its parameters are counted so it matches the budget.

### 0.6 Schedule and fallback
| When | Ethan | Jaden | Martin |
|---|---|---|---|
| Nov 30 | R1, R2, R4, then handoff notes | Harness fix; test set + eval timing; standard LoRA, lr sweep, Random, CircuitLoRA; calibration set | Update rule in `lora.py`; first Pythia runs |
| Dec 1 | Pythia poster panels; support; merge the poster table (night) | NB6 attribution → ContrastLoRA, AttrSize; B2 gate | Pythia "+ M" runs; M as a harness option by noon |
| Dec 1 night | **Results freeze** | ContrastLoRA + M on RAFT if ready | |
| Dec 2 | Poster | Poster | Poster |

**Fallback (decided in advance, graded, D71):** the poster shows the Pythia results (complete) and every RAFT row finished at the freeze, with its CI; rows not finished are listed as "in progress".

**Cut (D70):** Notebook 5 (Llama-2 arithmetic). Where its parts went: the Llama-2 arithmetic data and signal check are dropped (no room for placement on Llama arithmetic, D64); choosing the success rule moves to Jaden on HotpotQA (§0.5); the first real Llama-2 EAP-IG run is R2. What is lost: a clean check, on arithmetic, that the success/failure signal looks the same on Llama-2 as on Pythia; that question is now answered on RAFT itself. Also cut: the exploratory re-analyses (a size-relative "differ" score, more shuffles for the null); mixed-rank runs on RAFT; extra seeds.

---

## 1. What we are testing

**The idea.** LoRA adds small trainable adapters to a frozen model. *Where* those adapters go (their *placement*) is a choice. CircuitLoRA chooses placement by fine-tuning the model once, finding the model's *circuit* (the small set of internal connections that does the task) before and after that fine-tune, and putting extra adapter capacity in the layers whose connections changed most.

**ContrastLoRA** (our method) skips that preliminary fine-tune. It looks only at the base model and compares two groups of problems: the ones the base model gets right (*successes*) and the ones it gets wrong (*failures*). Connections that behave differently on failures than on successes are treated as *weak points*. Adapters go on the modules attached to the weak points.

**The question.** At the same number of trainable parameters, does ContrastLoRA's placement train a better model than:
- **CircuitLoRA's placement** (the method we improve on);
- **AttrSize**: our method with the success/failure comparison removed. It places adapters on the connections that matter most overall. If ContrastLoRA doesn't beat AttrSize, the success/failure idea adds nothing;
- **Random placement**: the floor. If nothing beats random, placement does not matter in this setting.

**Terms used throughout.**
- **Edge:** a connection between two components (an attention head or an MLP) in the model's computation graph. EAP-IG gives every edge a score for how much it contributes to the answer.
- **Module:** a weight matrix that can hold a LoRA adapter (e.g. the attention output projection of layer 5). An edge leaves one module (its *source*) and enters another (its *destination*).
- **Budget:** the number of trainable adapter parameters. Every method gets the same budget (to within half a module, see `budget.py`), so placement is the only difference. We use three budgets, defined the same way on both models as the adapters for **1, 2 and 5 full layers at rank 32** (rank 32 is used for every chosen location): on Pythia **small ≈ 1.05M, medium ≈ 2.10M, large ≈ 5.24M** parameters; on Llama-2 **≈ 2.50M / 5.00M / 12.49M**. Defining budgets in layers' worth means whole-layer placements always fit exactly.
- **Category:** a group of similar problems (e.g. "addition with carry, operands 100–300"). Circuits are found separately for each category, because different kinds of problems may use different paths through the model.
- **Calibration set:** problems used only to find circuits and choose placement. They are never used for training or scoring.

**The plan in three stages.**
1. **Pythia-1.4B.** Develop ContrastLoRA on arithmetic and compare it with CircuitLoRA on CircuitLoRA's own model and tasks. This is **main evaluation 1**. Pythia is cheap (~5 min per training run), and our CircuitLoRA replication was done on it.
2. **Llama-2-7B arithmetic.** Check that the method still works on the model RAFT uses. Only a few choices that depend on the model are re-made; everything else is carried over unchanged.
3. **Llama-2-7B on RAFT (HotpotQA).** This is **main evaluation 2**, owned by Jaden. We provide the ContrastLoRA pipeline: the library, Llama-2 EAP-IG (checked on HotpotQA prompts in R2, since stage 2 was dropped), a notebook skeleton and the frozen recipe.

**Who else depends on this work.** Martin is working out *how* to update the chosen locations (an update method other than plain LoRA, possibly using circuit information); Jaden integrates circuit-guided placement into RAFT (§0.1). That work takes our placements as its input. Every experiment in this roadmap uses plain LoRA, so the two lines of work stay separate until they are combined. What we hand over:
- **After Notebook 2:** every candidate module set at each budget, plus the module scores (in case the update method uses them, e.g. to set ranks).
- **After Notebook 3:** the frozen ContrastLoRA sets: the ones Notebook 4 trains.
- **Anytime:** `lora.py` and `train.py`, written so that another update method can replace plain LoRA without other changes.

**The data sets, and why these sizes.** Arithmetic problems are generated, so we can make as many as we need. Every Pythia problem belongs to exactly one of six sets, generated once with fixed seeds, with no problem in two sets. Each set except calibration has an equal share per category. Every step below says which set it uses.

| Set | Size | Used for | Never used for | Why this size |
|---|---|---|---|---|
| **Screen-eval** | 500 per candidate category | Notebook 1 only: estimating accuracy per category to choose categories | Anything after Notebook 1 | About ±2 points per category, small enough next to the 3-point gap rule in step 1.3. Cheap, because it is inference only. |
| **Screen-train** | 4,500 total over the categories being screened | Notebook 1 only: the screening training runs | Anything after Notebook 1 | Same total as the real training set, kept apart so the real sets are untouched until the categories are fixed. Spread over more categories, each gets fewer problems than it will later (e.g. ~190 vs ~560), so screen accuracy runs somewhat low; step 3.1 re-checks at the real size. |
| **Calibration** | Grows until every answer-size group in every category has ≥ 30 successes and ≥ 30 failures; capped at 2,000 per category and ~8,000 in total | Labelling base-model successes/failures, EAP-IG, circuits, choosing placements (Notebook 2), and finding CircuitLoRA's circuits (Notebook 4, on a ~1,000-problem subsample) | Training or scoring any model | 30 per group is a common minimum for averages to be reasonably stable. The caps bound attribution time. |
| **Train** | 4,500 total | Every training run in Notebooks 3 and 4, including CircuitLoRA's own preliminary fine-tune | Scoring | CircuitLoRA's own size per task (5,000 problems, 90/10 split) and our replication's. Keeps one run at ~5 min, which matters across ~100 runs. |
| **Validation** | 1,000 total | Every Notebook 3 decision: learning rate, pilot, definition, mapping | Final numbers | Accuracy measured on 1,000 problems is uncertain by about ±1.3 points (one standard error at ~80% accuracy). The 1.5-point tie rule in Notebook 3 is set at that noise level. A larger set would slow ~40 development evaluations. |
| **Test** | 2,000 total | Notebook 4 only, once, after the recipe is frozen | Any decision | About ±0.9 points of noise. The replication's 500-problem test set added ±1.8 points, as large as the differences we are looking for. |

Two consequences:
- **Per-category results are descriptive only.** With 8 categories, a category has 250 test problems (about ±2.5 points), so only the overall comparison is a real test.
- **Llama-2** reuses Pythia's two screen sets in Notebook 1 and gets its own calibration, train, validation and test sets in Notebook 5, with the same structure and validation/test sizes. Its training set has the per-category size at which step 1.5 found the gap (D53).

**Decisions are recorded as we go.** Every choice a notebook makes is written to one file, `decisions.json`, together with the evidence. Later notebooks read their settings from that file. So when a result comes in, nothing has to be re-coded: the next notebook simply picks up the new value. Each notebook applies its decision rules automatically, so it can run overnight. If a check fails badly (a *gate*), the notebook stops and says why. **All thresholds in this roadmap are rough guides set in advance.** Results may call for adjusting them; when that happens, the change and its reason are logged in `decisions.json` and `DESIGN_LOG.md`.

---

## 2. Setup: getting code from this repo to Colab

### 2.1 How it works
- **Code** (the shared library and the notebooks) is written and edited **here, in the repo**.
- A one-line command copies the code into **Google Drive**.
- **Colab** opens the notebooks from Drive, imports the library from Drive, and writes every result to Drive.
- The same command copies the **small results** (decisions, tables, figures) back into the repo, so they can be read and discussed locally. **Large files** (attribution scores, model checkpoints) stay on Drive only. Model downloads are cached on Colab's local disk (`/content/hf_cache`), not on Drive.

No commits are needed to move code. Git is only for sharing with the team when you choose to.

### 2.2 One-time setup (~10 minutes)
1. **Install Google Drive for Desktop** (it isn't installed on this Mac yet): https://www.google.com/drive/download/. Sign in with the Google account Colab uses. Drive then appears at `~/Library/CloudStorage/GoogleDrive-<your account>/My Drive/`.
2. **Create the project folder in Drive:** `My Drive/ContrastLoRA/`.
3. **Colab secrets** (key icon in Colab's left sidebar; set once, available in every notebook):
   - `HF_TOKEN`: a Hugging Face token whose account has been granted access to `meta-llama/Llama-2-7b-hf`.
   - `WANDB_API_KEY`: your Weights & Biases key, from https://wandb.ai/authorize. Turn on **Notebook access** for both secrets. Keys live only in Colab secrets: never in a notebook, the repo or Drive.
   - *Only if you run anything locally* (e.g. step 1.2 on your Mac): run `wandb login` once in a terminal; it stores the key in `~/.netrc`, outside the repo.
4. **Sync script.** Create `Update_Placement/sync.sh` (written during setup):
   ```bash
   #!/bin/bash
   # ./sync.sh push   → copy lib/ and notebooks/ to Drive
   # ./sync.sh pull   → copy small results (and notebooks edited in Colab) back
   set -e
   HERE="$(cd "$(dirname "$0")" && pwd)"
   DRIVE="$(ls -d "$HOME"/Library/CloudStorage/GoogleDrive-*/My\ Drive | head -1)/ContrastLoRA"
   case "$1" in
     push)
       rsync -a --delete "$HERE/lib/"       "$DRIVE/code/lib/"
       rsync -a -u       "$HERE/notebooks/" "$DRIVE/code/notebooks/" ;;
     pull)
       rsync -a -u "$DRIVE/code/notebooks/" "$HERE/notebooks/"
       rsync -a --include='*/' --include='*.json' --include='*.csv' --include='*.png' --include='*.md' \
             --exclude='*' "$DRIVE/outputs/" "$HERE/results/" ;;
     *) echo "usage: ./sync.sh push|pull" ;;
   esac
   ```

### 2.3 Everyday loop
1. Edit code locally. Notebooks are generated: edit `notebooks/_build_nb1_3.py` or `_build_nb4_6.py` and run it, never the `.ipynb` directly. Then **close any open Colab tabs** and run `./Update_Placement/sync.sh push`.
2. In Drive (web), open `ContrastLoRA/code/notebooks/NBx_….ipynb` → **Open with → Google Colab**. Set **Runtime → Change runtime type →** any free 80GB GPU (A100, H100, G4; D67) with **High-RAM** and **Runtime version: Latest** (Python 3.13). The setup cell stops if the GPU is under 80 GB (Colab can silently hand out an L4; D61).
3. **Run all.** The first cell mounts Drive, installs the pinned library versions from `lib/requirements.txt`, and imports the library. **On a fresh machine it restarts the runtime once** (numpy/pandas versions); when it reconnects, **Run all again**. Results go to `ContrastLoRA/outputs/`.
4. The last cell unmounts Drive and releases the GPU, so an overnight run stops billing when it finishes.
5. When it finishes (or the next morning): `./Update_Placement/sync.sh pull`. Results (json/csv/png/md) now sit in `Update_Placement/results/`; notebooks are not pulled back.

**Rules that prevent confusion:**
- **Notebook changes go into the builders.** A quick fix made inside Colab must be copied into the builder, or the next `push` overwrites it.
- **Overnight runs (Colab Pro has no background execution):** keep the tab open and the Mac awake (`caffeinate -dims` in a terminal). Check the compute-unit balance in Colab's Resources pane first: the whole plan needs ~24–28 A100-hours, far more than Pro's monthly units.
- **After a `push` that changes `lib/`,** restart the Colab runtime (**Runtime → Restart session**) so the new code is imported.
- **If Colab disconnects:** reopen the notebook and **Run all**. Finished training runs and finished attribution chunks are saved and skipped.

### 2.3b Other GPU hosts (if Colab has no 80GB GPU)
The same notebooks run on any Linux machine with an 80GB GPU and Jupyter (RunPod, Vast, Lambda, ...), with no notebook changes (D62). The setup cell tells the cases apart: **Colab** (Drive, secrets), **another host** when the env var `CONTRASTLORA_ROOT` is set (by `remote_setup.sh`'s Jupyter kernel), otherwise a **local smoke test**. On another host:
1. Mac: `./Update_Placement/sync.sh push-remote user@host:/workspace/ContrastLoRA` (extra ssh flags in `SSH_OPTS`). Same layout as Drive: `<ROOT>/code/{lib,notebooks,RAFT}`, `<ROOT>/outputs/`, `<ROOT>/big/`. Put `<ROOT>` on the host's persistent volume.
2. Host terminal, once per machine: `bash <ROOT>/code/remote_setup.sh <ROOT> ['<stop command>']`: Python 3.13 venv, pinned packages, Jupyter kernel "contrastlora (py3.13)".
3. API keys: set `HF_TOKEN` and `WANDB_API_KEY` as the host's environment variables; if missing, the setup cell asks once per kernel start (never stored).
4. Open the notebook in the host's Jupyter, choose the kernel, Run all. The last cell runs the optional stop command so billing stops.
5. Mac: `./Update_Placement/sync.sh pull-remote user@host:/workspace/ContrastLoRA` brings back the small results, as `pull` does for Drive.

### 2.4 How results are organized

Every result exists in two places, each with its own job.
- **Drive (`outputs/`) is the record.** Notebooks read their inputs from it (`decisions.json`, `runs.csv`, data, candidate sets), resume from it after a disconnect, and `sync.sh pull` copies its small files into `results/`.
- **Weights & Biases is the dashboard.** One project, `ContrastLoRA` in the team workspace `ethantran-carnegie-mellon-university` (so collaborators can see runs), for watching runs live (including overnight, from your phone) and comparing them side by side.

**W&B conventions (set once in `lib/train.py`, so every notebook follows them):**

| Field | Value | Example |
|---|---|---|
| `group` | the notebook | `nb3_dev` |
| `job_type` | the step | `step3.2_pilot` |
| `name` | notebook-step-method-budget-seed | `nb3-3.2-random07-medium-s0` |
| `tags` | model, method, budget, set used for scoring | `pythia`, `random`, `medium`, `validation` |
| `config` | the full run config; its hash is the same run ID as in `runs.csv` | |

**What gets logged:**
- **Training runs:** training loss per step; accuracy overall and per category on the set used for scoring; parameter count; minutes.
- **Steps without training** (base accuracy, attribution, signal check): one W&B run per step, logging its summary tables and figures.
- **End of each notebook:** `decisions.json` and the notebook's key outputs (e.g. `candidate_sets.json`) are uploaded as W&B artifacts, versioned, so every result can be traced to the decisions it was made under.

**Unit tests** (`tests/`) run locally with pytest and do not log to W&B.

### 2.5 Where everything lives

**In the repo (source of truth for code):**
```
Update_Placement/
  ROADMAP.md            ← this file
  DESIGN_LOG.md         ← decision history
  sync.sh
  lib/                  ← shared code (section 3)
    data.py  models.py  evaluate.py  lora.py  budget.py
    train.py  attribution.py  scoring.py  select.py  decisions.py
    requirements.txt    ← every library pinned to an exact version
  tests/                ← run locally: python -m pytest Update_Placement/tests
  notebooks/
    NB1_screen.ipynb  NB2_signal.ipynb  NB3_dev.ipynb
    NB4_final_pythia.ipynb  NB5_llama.ipynb  NB6_raft_select.ipynb
  results/              ← small outputs pulled back from Drive (same subfolders as outputs/)
```

**On Drive (what Colab sees):**
```
My Drive/ContrastLoRA/
  code/                 ← copy of lib/ and notebooks/ (written only by sync.sh push)
    lib/  notebooks/
  outputs/              ← everything Colab writes
    decisions.json      ← every decision + evidence (read by every notebook)
    runs.csv            ← one row per training run (config, parameter count, accuracy per category, minutes)
    data/pythia/  data/llama/         ← problem sets (CSV)
    nb1_screen/  nb2_signal/  nb3_dev/  nb4_final/  nb5_llama/  nb6_raft/   ← tables + figures per notebook,
                                                                          one subfolder per step (e.g. nb3_dev/step3.2_pilot/)
  big/                  ← never pulled back
    scores/  checkpoints/  tmp_scores/   (Llama attribution temp files, deleted after step 5.4)
```

**First cell of every notebook** (same everywhere; the builders generate it, shown here simplified):
```python
from google.colab import drive, userdata; drive.mount('/content/drive')
import os, sys, subprocess
ROOT = '/content/drive/MyDrive/ContrastLoRA'
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", f"{ROOT}/code/lib/requirements.txt"], check=True)
sys.path.insert(0, f'{ROOT}/code')
from lib import colab; colab.ensure_versions_or_restart({"numpy": "2.5.5", "pandas": "3.0.6"})  # restarts once on a fresh VM
# (the real cell also asserts Python 3.13 and an 80GB GPU, D61)
os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
os.environ['WANDB_API_KEY'] = userdata.get('WANDB_API_KEY')   # wandb reads it; no login prompt
os.environ['WANDB_ENTITY'] = 'ethantran-carnegie-mellon-university'   # team workspace
os.environ['WANDB_PROJECT'] = 'ContrastLoRA'
os.environ['HF_HOME'] = '/content/hf_cache'          # model downloads on local disk (Drive is slow and has a quota)
from lib import decisions, data, train, attribution   # etc.
D = decisions.load(f'{ROOT}/outputs/decisions.json')
```

---

## 3. The shared library: what each part does

Yes: I write this code. **Rule: wherever the CircuitLoRA authors (repo `Xu0615/FinetuneCircuits`, the commit our replication pinned) or the EAP-IG authors (Hanna et al., whose `eap` package that repo includes) released code, we use or adapt it and record the file and commit.** New code is limited to what no released code does: per-problem scores, the success/failure comparison, the budget filler and the decision file. Each part below is described in plain terms: what it does, why we need it, where it comes from, and which notebooks use it. Most of it **adapts code that already works** in the CircuitLoRA replication notebook (`CircuitLoRA_Replication/circuitlora_replication_Gen_Ai.ipynb`, cell 4) or in your collaborator's RAFT harness (`RAFT/raft_circuitlora_train_eval.py`). The notebooks themselves stay short: they call these functions and apply decision rules.

| File | What it does, in plain terms | Why we need it | Built from | Used by |
|---|---|---|---|---|
| `data.py` | Generates arithmetic problems for every task type, sorts them into categories, and builds the six data sets (screen-eval, screen-train, calibration, train, validation, test) with no overlap. As in the authors' generators, every answer is **a single token** for Pythia. Makes a **corrupted twin** of each problem (same number of tokens, different answer). For ContrastLoRA, one input number changes: an operand for Add/Sub, Mul/Div, LCM and Compositional; for Sequence and Function, whose numbers depend on each other, the authors' own rule (shift one of the last two terms; change the constant and recompute the given values). For CircuitLoRA's own selection, the authors' corruption for each task, unchanged (they flip + and − for Add/Sub). | Every notebook needs the same problems; EAP-IG needs clean/corrupted pairs that line up token for token. | The CircuitLoRA authors' generators (`create_math_data.py`, `create_math_mul_div.py`, `create_sequence_data.py`, `create_lcm_data.py`, `create_function_data.py`, and the compositional data in `add_sub_mul_div/`), plus the replication's `generate_addsub` | NB1–NB5 |
| `models.py` | Loads Pythia, Llama-2 (or TinyLlama) and lists every module that can hold an adapter, with its **parameter cost** at a given rank. Handles the two naming schemes (Pythia: `query_key_value`, `dense`, `dense_h_to_4h`, `dense_4h_to_h`; Llama: `q_proj` … `down_proj`). | The budget filler needs exact costs; the same code must work on both models. | Replication's `load_hf_model`; RAFT harness's module-name handling | All |
| `evaluate.py` | Runs the model on problems and checks answers (greedy decoding, exact match on the parsed number), reporting accuracy **per category**. Also computes the log-probability of the correct answer: one token on Pythia, summed over the answer's tokens on Llama-2 (which splits numbers into single digits). For a multi-token answer, the correct answer's tokens are fed in (teacher-forced) on both the clean and the corrupted run. | Success/failure labels; validation and test scores; the attribution metric. | Replication's `eval_accuracy`, extended to multi-token answers for Llama-2 | All |
| `lora.py` | Puts LoRA adapters on any list of modules at a given rank (*selected-only*), or CircuitLoRA's *mixed-rank* setup (high rank on chosen layers, low rank everywhere else). The update method is one swappable function, so the update collaborator's method can replace plain LoRA. | Every method is the same training code with a different module list. | The authors' `Circuit_LoRa/circuit_weighted_lora.py`, the replication's `build_lora_model`, PEFT | NB1, NB3–NB5; update collaborator |
| `budget.py` | **Budget filler.** Takes a ranked list of modules (or layers) and adds them from the top. When the next one would push the total past the budget, it is added only if that lands closer to the budget than stopping does. So every set misses the budget by at most half a module (~8% at the medium budget), sometimes over and sometimes under, never systematically smaller. Returns the set and its exact parameter count, which every run records. | Every method gets (almost) the same budget, with no method systematically smaller. | New (small) | NB1–NB6 |
| `train.py` | One function: train with a given config, evaluate, append a row to `runs.csv`, and log the run to W&B (section 2.4). A run that is already in `runs.csv` is skipped, so a disconnected notebook can resume. | Hundreds of runs; Colab disconnects; one dashboard for all of them. | Replication's `train`, plus caching and W&B logging | NB1, NB3–NB5 |
| `attribution.py` | Runs **EAP-IG** and returns a score **for every edge on every single problem** (not summed over the dataset). Each problem's scores are divided by the **sum of their absolute values**, so they become *shares* of its effect while keeping their sign. On Pythia, all edges are stored (~2.3 GB). On Llama-2 (~7–10× more edges), only the edges in the success and failure circuits found from all calibration data are stored per problem (~10% of edges). Saves in chunks so it can resume. | Successes and failures must be compared problem by problem. The replication summed scores over the whole dataset, which hides exactly that difference. | Replication's `load_hooked` + the CircuitLoRA authors' `eap` code (pinned commit), changed to keep per-problem scores | NB2, NB4, NB5, NB6 |
| `scoring.py` | Turns per-problem edge shares into **module scores**. For each category: build the success circuit and the failure circuit (top 5% of edges by average share, with answer-size groups weighted equally), measure how well each circuit reproduces the full model (*faithfulness*), then score modules under each candidate weak-point definition and under AttrSize. Also: a shuffled-labels null (do the scores beat what random success/failure labels give?) and bootstrap stability. CircuitLoRA's own layer choice comes from the authors' code unchanged. | This is ContrastLoRA itself. | Circuits and faithfulness: `eap` + the authors' circuit notebooks; CircuitLoRA's layer choice: `Circuit_LoRa/changecircuit_edge_keylayer.py`; the contrast itself is new | NB2, NB4, NB5, NB6 |
| `select.py` | Ranked module scores + budget → final module set (via `budget.py`). Also writes the set as a **manifest file** in the format your collaborator's RAFT harness already reads. | One path from scores to training, on both arithmetic and RAFT. Manifests always state `rank`, `alpha` and the expected parameter count, because the RAFT harness otherwise defaults to rank 8. | Manifest format from `RAFT/configs/circuitlora_manifest.example.json` | NB1–NB6 |
| `decisions.py` | Reads and writes `decisions.json`: `require(...)` stops a notebook if an earlier decision is missing; `decide(key, value, evidence)` records a decision with its evidence and date. | Lets results flow between notebooks without editing code. | New (small) | All |

**Tests** (run locally before NB1 and after any library change: `python -m pytest Update_Placement/tests`):
1. The budget filler always ends within half of one module's cost of the budget, and whole layers are never split.
2. Spreading edge scores to modules (all to the source, all to the destination, or half each) gives the right totals on a small hand-made graph.
3. Each problem's absolute shares add up to 1, and signs are kept.
4. Every corrupted problem has the same number of tokens as its clean twin and a different answer, for every task, on both tokenizers.
5. The parameter count from `models.py` matches the count reported by the training library for a few module sets.

---

## 4. Notebook 1: Which problems do we use? *(~2 A100-hours)*

**What this notebook decides.** The categories (kinds of arithmetic problems) that every later notebook uses, and whether stage 2 can use Llama-2 arithmetic.

**Why this comes first.** ContrastLoRA can only work on a category if two things hold:
- **Enough base-model successes:** we need at least 30 successes and 30 failures to compare. A category the base model almost never solves is useless.
- **Room for placement to matter:** if ordinary LoRA already gets nearly everything right, no placement can do better. Earlier checks found that Llama-2 gets ~99% on simple add/sub after LoRA. That's why harder tasks are screened too.

### Step 1.1: List the candidate categories
- **What we do:** generate problems with the CircuitLoRA authors' own generators (prompt formats and number ranges as in their code) and split each task into categories that don't overlap. As in their code, every answer is a single token for Pythia.
- **First, count each category's distinct problems** (free, runs locally). Their generators bound some spaces tightly: geometric sequences allow at most 90 problems, and LCM pairs where one number is a multiple of the other at most 450. A kept category needs roughly 1,600 distinct problems (500 screen-eval + its share of screen-train, train, validation and test) plus its calibration need. **A category below that is merged with its sibling in the same task;** if it has no sibling, it is dropped and reported. That is why Sequence and LCM are already single categories below.
- **Data:** creates **screen-eval** (500 per category) and **screen-train** (4,500 total). Neither is used after this notebook.
- **The 24 candidate categories:**

  | Task | Example prompt | Categories | Count |
  |---|---|---|---|
  | Add/Sub | `95 - 60 =` | {addition, subtraction} × {with carry/borrow, without} × larger operand {1–100, 101–300, 301–500} | 12 |
  | Mul/Div | `26 * 15 =` | {multiplication, division} × answer {< 100, ≥ 100} | 4 |
  | Sequence | `9, 18, 27, 36,` | one category (arithmetic and geometric merged) | 1 |
  | LCM | `LCM(13, 66) =` | one category (the authors' three generators merged) | 1 |
  | Function | `Function: y=5x+74. Given x=1,2,3,4, y=79,84,89,` | slope {1–10, 11–20} | 2 |
  | Compositional | `(61 - 45) * 45 =` | {+, −} inside × {×, ÷} outside | 4 |

### Step 1.2: How often does base Pythia get each category right?
- **What we test:** requirement 1 (enough successes) for each category.
- **Data:** screen-eval.
- **What we do:** run base Pythia on every screen-eval problem (no training; can run on your Mac).
- **How we decide:** keep a category if base accuracy is **at least 5%**. Then 30 successes take at most ~600 problems. This also gives each category's expected calibration need for the distinct-problem check (about 60 ÷ base accuracy of its harder half).
- **Output:** a heatmap of base accuracy by task and difficulty.

### Step 1.3: Is there room for placement to matter on Pythia?
- **What we test:** requirement 2 (room to improve) for each category that passed step 1.2, **in the setup our experiments actually use**: the whole budget on a few chosen modules.
- **Data:** train on screen-train (categories that passed step 1.2); score on screen-eval.
- **What we do:** train these models on a mix of those categories:
  - **random placement A** and **random placement B:** the medium budget (≈ 2.1M parameters) on randomly chosen modules, adapters nowhere else (learning rate 4e-4, CircuitLoRA's rate for chosen locations); the same two at the **small budget** too (D63);
  - two **ceiling** candidates, each at two learning rates (D63): **full fine-tuning** at 5e-6 and 2e-5 (CircuitLoRA's paper uses 4e-6 to 8e-6; LoRA-sized rates would wreck it), and **rank-32 LoRA on all modules** at 3e-4 and 1e-4. For each, the one rate with the best **overall** screen-eval accuracy is used (not the best rate per category, which would inflate the ceiling by noise). In CircuitLoRA's own results, full fine-tuning sometimes scores below LoRA, so the ceiling is **whichever of the two scores higher** on each category.
  
  Score all of them per category.
- **How we decide:** keep a category if, at the medium **or** the small budget, the average of A and B is **at most 90%** and the ceiling beats that average by **at least 3 points**. That means better-placed or extra capacity can still help. The budget(s) that showed room are recorded.
- **Also recorded (not used to decide):** the difference between A and B per category at both budgets, a first rough look at whether placement matters. Notebook 3's pilot makes the real decision.
- **Output:** per-category bars: base / random A and B at both budgets / full fine-tuning / rank-32 LoRA (at the chosen rates), and a table of each ceiling candidate's overall accuracy.

### Step 1.4: Choose the Pythia categories and build the dataset
- **What we do:** keep the categories that passed both checks. If there are more than 8, keep the 8 with the largest gap to the ceiling (the larger gap among the budgets that passed), covering as many task types as possible.
- **Enough distinct problems:** re-check the count from step 1.1 against each kept category's calibration need from step 1.2. If one is short, merge or drop it as in step 1.1.
- **If fewer than 2 categories pass:** fall back to simple Add/Sub up to 300, which we know from the replication meets both requirements.
- **Then build the data sets:** **calibration** (a starting pool that Notebook 2 tops up), **train** 4,500, **validation** 1,000 and **test** 2,000 in total, each with an equal share per category. None of these contains a screen problem.
- **Recorded:** the category list and the split sizes.
- **What this changes later:** every Pythia notebook uses exactly these categories and files.

### Step 1.5: The same checks on Llama-2
- **What we test:** whether stage 2 can use Llama-2 arithmetic, found out now instead of after the Pythia work.
- **What we do:**
  - **Data:** Llama-2 uses the same screen-eval and screen-train problems as Pythia.
  - **Base accuracy:** base Llama-2 accuracy per category, as in step 1.2.
  - **Training runs:** on categories with ≥ 5% base accuracy, train **one random placement** at Llama-2's medium budget (≈ 5.0M parameters, rank 32; one instead of two, because Llama-2 runs are slower) and a **rank-64 LoRA ceiling on all modules** (full fine-tuning a 7B model is too expensive for a screen) at three learning rates, 3e-4, 1e-4 and 5e-5 (D63). **Save checkpoints after 128, 500 and 2,000 training problems and at the end.** These runs then give a rough read of the gap at four training-set sizes. It is only a proxy, because a checkpoint is part-way through one schedule, not a full run on that many problems.
  - **Timing:** time each run.
- **Ceiling rate:** options 1 and 2 use the rate with the best overall final accuracy; option 3 uses, at each checkpoint, the rate with the best overall accuracy at that checkpoint, and its confirmation run uses that rate (D63).
- **How we decide:** the first of these that produces a gap (random placement ≤ 90% and the ceiling ≥ 3 points better) is used for stage 2:
  1. **harder categories** at full training size;
  2. the **small budget** (1 layer's worth, ≈ 2.5M parameters; one extra random run, the ceiling is reused);
  3. **less training data:** read off the checkpoints, then confirmed with one real run at that size before Notebook 5 relies on it. This is last because it departs from CircuitLoRA's setup. RAFT does train on only 128 examples, though. A checkpoint counts examples seen, so only one within the first epoch (no more than the eligible screen-train problems) counts as "n training problems" (D55).
- **Then check room for Notebook 5:** the categories with a gap must each have enough distinct problems (with an equal-length twin under Llama-2's tokenizer) for Notebook 5's sets; a short one is merged with a sibling or dropped, as in step 1.4 (D54). If none is left, stage 2 skips to RAFT data.
- **Recorded:**
  - whether stage 2 uses Llama-2 arithmetic, or skips straight to RAFT data;
  - which categories and setting, and Notebook 5's training problems per category: the per-category size at which the gap was found (D53);
  - the ceiling's overall accuracy per learning rate (at the end and at each checkpoint), and the rate used;
  - minutes per Llama-2 run, scaled to Notebook 5's training size, which sets how many runs Notebook 5 can afford.

---

## 5. Notebook 2: Is the success/failure signal real? *(~2.5–4.5 A100-hours with calibration capped at ~8,000 problems; good overnight run)*

**What this notebook decides.** Whether comparing successes with failures picks out a meaningful, stable set of modules, different from what AttrSize picks. It also prepares every candidate placement that Notebook 3 will train.

**Data:** the calibration set only, throughout. No model is trained or scored here.

**Why this comes before any training.** It needs no training at all, so it's the cheapest way to catch a dead end. If the selection changes every time we resample the problems, or is the same as AttrSize's, then training is pointless and we report that instead.

### Step 2.1: Label the calibration problems
- **Data:** calibration (the starting pool from step 1.4, topped up here).
- **What we do:** run base Pythia on the calibration pool and mark each problem as success or failure.
- **The comparison is made within answer-size groups.** Within a category, successes tend to have small answers and failures large ones. Comparing all successes with all failures would mostly measure "small vs large numbers". So each category is split into two answer-size groups at its median answer (small half, large half), successes and failures are compared within each group, and the results are averaged.
- **How we decide the calibration size:** keep adding fresh problems until **every answer-size group in every category has ≥ 30 successes and ≥ 30 failures**, up to 2,000 problems per category and ~8,000 in total. A group that would need more than ~1,000 problems, or still falls short, is dropped and reported. Exception: addsub/add/nocarry/301-500 gets 3,200 problems per category and a group limit of 1,600 (D65).
- **Recorded:** the calibration size and the counts per group.

### Step 2.2: Make corrupted twins
- **What we do:** for each calibration problem, change one input number (an operand; for Sequence and Function, the authors' own rule, see `data.py`). CircuitLoRA's own code flips + and − for Add/Sub instead; we don't, because base Pythia's errors are wrong values, almost never a confused operation, so an operator flip would probe a mistake the model doesn't make. EAP-IG measures each edge by how much the answer changes when that edge carries the corrupted problem's signal instead of the clean one.
- **Check:** every twin has the same number of tokens and a different answer.

### Step 2.3: Is EAP-IG accurate enough at 5 steps?
- **What we test:** EAP-IG approximates an integral in a number of steps. 5 steps is the standard and was fine for whole-dataset scores, but our per-problem scores are noisier.
- **What we do:** on 100 calibration problems, run 5 and 20 steps and compare (a) each problem's edge scores (rank correlation) and (b) AttrSize's top modules at the medium budget. The contrast scores can't be used here: they don't exist yet, and 100 problems are too few to split into successes and failures per group.
- **How we decide:** if AttrSize's top modules overlap by **≥ 80%** (with high per-problem correlation), use 5 steps. Otherwise use 20, which costs ~4× longer for step 2.4.

### Step 2.4: Score every edge on every calibration problem
- **What we do:** run EAP-IG one problem at a time. Each problem's edge scores are divided by the sum of their absolute values, turning them into shares of that problem's total effect while keeping their sign ("misleading" needs the sign). Successes have larger totals than failures, so raw scores would make every edge look weaker on failures.
- Saved in chunks; resumes after a disconnect.

### Step 2.5: Find the success and failure circuits
- **What we do:** for each category, the **success circuit** is the top 5% of edges by average share over its successes, and the **failure circuit** is the same over its failures. Each average weights the two answer-size groups equally, so a circuit doesn't just reflect the group with more successes (or failures).
- **What we check:** faithfulness (how much of the full model's behavior each circuit reproduces). Low faithfulness is reported as a warning but doesn't stop the notebook.
- **Output:** faithfulness per category, and how much the two circuits overlap.

### Step 2.6: Turn edge differences into module scores
- **The four candidate definitions of a weak point.** An edge counts as weak if it is:
  - **(0) "differ"** *(the default)*: carries a different share on successes than on failures, in either direction. This is CircuitLoRA's rule with "before vs after fine-tuning" replaced by "success vs failure";
  - **(i) "underused":** carries **more** share on successes than on failures;
  - **(ii) "misleading":** in the failure circuit only, and pushes the model **away** from the correct answer;
  - **(iii) "missing":** in the success circuit but absent from the failure circuit.
- **AttrSize** scores each edge by its average size over all problems, ignoring success/failure.
- **From edges to modules.** Each edge's score is credited to modules in one of three ways: all to its source, all to its destination, or half to each. A module's score is the sum of what it receives, because an adapter changes the whole module and so affects every edge through it. Scores are averaged over answer-size groups, then over categories with equal weight.
- **Null comparison.** Shuffle the success/failure labels 200 times and recompute. A module's real score is then expressed as how far it stands above the shuffled ones. This matters because big modules touch many edges and would collect a high score from noise alone.

### Step 2.7: Is the signal real? *(go / no-go)*
- **What we test:** whether ContrastLoRA picks a stable set, and a different one from AttrSize.
- **What we do:**
  - **Stability:** resample the calibration problems 100 times, recompute the top modules each time, and measure how much the sets agree.
  - **Difference from AttrSize:** measure how much ContrastLoRA's top modules overlap with AttrSize's.
  - **Null on or off:** compare the version with the null comparison against the one without.
- **How we decide** (these thresholds are guides, not hard cutoffs: the notebook flags borderline results and you make the call):
  - **Signal is real** if the default definition's top modules have **stability ≥ 0.5** and **overlap with AttrSize ≤ 0.7**. If the default fails but another definition passes, continue and flag it. If none passes but one misses each failed guide by ≤ 0.05, it counts as a flagged weak pass and we continue; a larger miss takes the retry path (D66).
  - **Use the null comparison** only if it changes the top modules noticeably (agreement < 0.8) **and** makes them more stable. Otherwise leave it off, since it's simpler.
- **If the signal isn't real:** retry with 20 IG steps and a larger calibration set. If it still fails, continue Notebooks 3–4 as an honest negative test ("the success/failure comparison adds nothing beyond attribution size"), and don't recommend ContrastLoRA for RAFT.

### Step 2.8: Write out every candidate placement
- **What we do:** run the budget filler for every option Notebook 3 might choose:
  - **ContrastLoRA:** each of the four definitions × each of the three edge-to-module rules × modules or whole layers × the three budgets;
  - **AttrSize:** each of the three edge-to-module rules × modules or whole layers × the three budgets (so AttrSize always matches ContrastLoRA's rule and stays "ContrastLoRA minus the contrast");
  - **Random:** a fixed set of random placements.
- **Why all of them now:** Notebook 3 then only *chooses* among ready-made sets, and Notebook 4 trains exactly what was chosen. (CircuitLoRA's sets are made in Notebook 4, the only place they are used.)
- **Output:** every set with its exact parameter count, plus a table of how much the methods' sets overlap at the medium budget.

---

## 6. Notebook 3: Make the remaining choices *(~4.5 A100-hours; good overnight run)*

**What this notebook decides.** The learning rate, whether placement matters at all, whether to place adapters on whole layers or single modules, which weak-point definition to use, and (optionally) which edge-to-module rule.
**Data:** every run trains on **train** and is scored on **validation**. The test set is kept for Notebook 4.
**The steps run in this order because each needs the previous one's answer:**
- learning rate (needed by every later run) →
- does placement matter, and layers or modules (needed to pick sets) →
- definition (uses the chosen unit) →
- mapping (uses the chosen definition).

### Step 3.1: Learning rate for each budget *(18 runs)*
- **What we test:** a fair learning rate for each budget. A rate tuned for one budget can unfairly favor or hurt another.
- **What we do:** 3 learning rates (2e-4, 4e-4, 8e-4, centered on CircuitLoRA's 4e-4) × 3 budgets × 2 random **module** placements (the unit isn't chosen until step 3.2).
- **How we decide:** for each budget, take the rate with the best average validation accuracy. If two are within 0.5 points, take the one closer to 4e-4; if 2e-4 and 8e-4 tie without 4e-4 (equally close), the more accurate one (D58).
- **What this changes later:** every method uses the same rate at a given budget, so methods differ only in placement.
- **Re-check at the real training size:** the screen trained each category on fewer problems than the real train set, so its accuracies ran low. Using these runs, any category whose validation accuracy is above 90% is flagged. Dropping it (with your OK) only means re-running steps 2.6–2.8 without it, with no new attribution.

### Step 3.2: Does placement matter? Layers or modules? *(20 runs, medium budget)*
- **What we test:**
  1. Do different placements of the same budget give noticeably different accuracy? If not, no placement method can win, and that is itself the finding. Our replication saw no difference between CircuitLoRA and random.
  2. Is placement more consequential when choosing whole layers or single modules?
- **What we do:** 20 training runs, each with the same budget (≈ 2.1M parameters):
  - **7 random layer placements** (1 seed each): each is 2 random whole layers;
  - **7 random module placements** (1 seed each): each is random modules added until the budget is reached, typically ~6–9 modules;
  - **1 placement trained with 6 seeds**, to measure how much accuracy moves from the seed alone. With only 3 seeds the seed-noise estimate is so rough that "placement matters" would pass by chance about one time in five.
- **How we decide** (rough guides):
  - **Spread** = the standard deviation of validation accuracy across the 7 placements of each unit; **seed noise** = the standard deviation across the 6 seeds. Equal counts and the standard deviation (rather than best minus worst) keep the two units comparable.
  - **Placement matters** if either unit's spread is at least **twice** the seed noise.
  - **Unit:** the one with the larger spread. **If the two spreads differ by less than the seed noise, choose modules:** they are what ContrastLoRA scores directly, and layer sets can still be built from module scores (Notebook 4 needs them for CircuitLoRA's setup).
- **Checks (reported, not used to decide):**
  - accuracy vs parameter count across all 14 placements, in case accuracy just follows the small differences in size;
  - for module placements, accuracy vs the share of parameters in MLP modules. If that explains most of the spread, module-level placement effects are partly a module-type effect, and we say so.
- **If placement doesn't matter:** repeat at the small budget (~8 runs), where placement should matter more. Still flat? Continue, but the main claim narrows to the budget sweep: "where, if anywhere, placement matters".

### Step 3.3: Which definition of "weak" works best? *(≤ 10 runs)*
- **What we test:** which of the four definitions from step 2.6 gives the best placement, and whether any beats AttrSize.
- **What we do:** train each definition's medium-budget set, plus AttrSize's, with 2 seeds, using the chosen unit and the half-and-half edge rule. Identical sets are trained once.
- **How we decide:** best average validation accuracy wins. If the winner is within 1.5 points of the default, "differ", choose "differ": it's the simplest and the closest to CircuitLoRA. **The runner-up is recorded too,** because Notebook 5 re-checks the choice on Llama-2.
- **If AttrSize beats every definition by more than 1.5 points:** continue as a negative test (same as the no-go in step 2.7).

### Step 3.4: Which edge-to-module rule? *(4 runs; first thing to cut if short on time)*
- **What we do:** the chosen definition with all-to-source and all-to-destination, 2 seeds each. Half-and-half already ran in step 3.3.
- **How we decide:** best average; within 1.5 points of half-and-half → keep half-and-half.

### Step 3.5: The frozen recipe
- The notebook ends by printing the full ContrastLoRA recipe: unit, definition, mapping, null on/off, and the learning rate per budget. **Nothing changes after this.**

---

## 7. Notebook 4: Main evaluation 1, ContrastLoRA vs CircuitLoRA on Pythia *(~6.5 A100-hours; overnight)*

**What this notebook answers.** On the test set, with 3 seeds and the same budget for every method, how does ContrastLoRA compare with CircuitLoRA, AttrSize and Random? And where does placement matter most?

**CircuitLoRA is run exactly as its authors designed it:** its own recipe, its own unit (whole layers). If Notebook 3 chose modules for ContrastLoRA, the comparison is "each method at its own granularity", and the report says so.

**Data:** every run trains on **train** and is scored once on **test**. Step 4.1 also uses **calibration**.

### Step 4.1: CircuitLoRA's own choice on our data *(1 training run, ~1.5 hours)*
- **What we do:** run CircuitLoRA's recipe unchanged:
  1. fine-tune LoRA at rank 2 on **train** (its "after" model);
  2. find circuits before and after that fine-tune on a **category-balanced subsample of ~1,000 calibration problems** (the authors' scale), with the authors' metric and the authors' corruption for each task;
  3. sum edge changes by layer and rank layers (the authors' `changecircuit_edge_keylayer.py`).
- **Then:** its top **1, 2 and 5 whole layers** are its sets for the small, medium and large budgets. These hit the budgets exactly, because the budgets are defined in layers' worth.
- **Why here:** it is only needed for this notebook's comparison, and keeping it out of Notebook 2 keeps the go/no-go check free of training.

### Step 4.2: Freeze
- Print the recipe and an ID for every module set. No choices are made after this point.

### Step 4.3: Adapters only on the chosen places *(36 runs)*
- **What we test:** the cleanest comparison of placement. Adapters exist only where each method puts them.
- **What we do:**
  - **Methods:** ContrastLoRA and AttrSize (the frozen recipe's unit and edge-to-module rule), CircuitLoRA (whole layers), Random (the frozen recipe's unit).
  - **Learning rate:** the step 3.1 rate for each budget, the same for every method.
  - **Budgets:** medium first, then small and large.
  - **Seeds:** 3. Random draws a new placement for each seed.

### Step 4.4: CircuitLoRA's own setup *(9 runs)*
- **What we test:** the comparison in the exact setup CircuitLoRA was designed for: rank 32 on chosen layers, rank 8 on every other layer.
- **What we do:** CircuitLoRA's top 5 layers vs ContrastLoRA's top 5 layers (its module scores summed per layer) vs 5 random layers, 3 seeds each. Learning rates are the replication's (CircuitLoRA's): 4e-4 on the rank-32 layers, 3e-4 on the rank-8 layers.

### Step 4.5: Reference rows *(~12 runs)*
- **What we do:** untuned model; ordinary LoRA at rank 2 and rank 16 (learning rate 3e-4); full fine-tuning (learning rate 5e-6). These are the same reference rows as CircuitLoRA's own results table, so our table reads like theirs.

### Step 4.6: What we report
- **Main table:** every method's accuracy (mean ± spread over seeds) and parameter count, laid out like CircuitLoRA's Table 1, with AttrSize and ContrastLoRA added.
- **Headline comparison, fixed in advance:** ContrastLoRA minus CircuitLoRA at the medium budget, with a 95% confidence interval from resampling test problems (pooled over seeds). That interval covers test-set noise only, not seed-to-seed training noise, so the three per-seed differences are printed beside it. ContrastLoRA minus AttrSize is reported alongside as the check on the success/failure idea itself.
- **Accuracy vs budget:** one line per method. Does ContrastLoRA's advantage (if any) grow at small budgets?
- **Accuracy per category:** which kinds of problems ContrastLoRA helps. This ties back to the per-category circuits.
- **Overlap between methods' chosen modules:** are they actually choosing different places?

---

## 8. Notebook 5: Does it carry over to Llama-2? *(~8–10 A100-hours; overnight)*

> **Dropped (D70, 2026-11-30).** NB1 found no Llama-2 arithmetic gap (Path B, D64), and with the poster due 2026-12-02 the Llama-2 arithmetic steps add nothing to it. The one piece RAFT needs, a working Llama-2 EAP-IG, is checked directly on HotpotQA prompts (§0.3, R2). Kept below as the record of the plan.

**What this notebook answers.** Does the recipe frozen on Pythia still work on Llama-2-7B, the model RAFT uses? It also builds and tests the Llama-2 EAP-IG that Notebook 6 needs for RAFT.

**What is re-made on Llama-2, and why.** A few choices depend on the model or on how answers are scored:
- learning rate;
- number of IG steps and calibration size;
- the success definition;
- the weak-point definition, **only between Pythia's top two**.

Everything else (unit, edge-to-module rule, null on/off, category structure, budget rule) is carried over unchanged. That keeps "developed on Pythia" honest while catching a choice that doesn't transfer.

**Which path this notebook takes** was decided in Notebook 1 (step 1.5):
- **Path A (expected):** Llama-2 has a category with room for placement to matter. Do steps 5.1–5.8.
- **Path B:** no such category. Do only steps 5.1–5.4 (no training), which still build and test Llama-2 EAP-IG and show whether the signal looks the same as on Pythia. RAFT then uses Pythia's frozen choices (RAFT has no usable validation set for re-making them).

### Step 5.1: Data
- **What we do:** build Llama-2's own **calibration, train, validation and test** sets for the categories and setting found in step 1.5: same generator, same validation/test sizes and rules as Pythia's; the training set has, per category, the size at which step 1.5 found the gap (D53). Llama-2 splits numbers into single digits, so answers span several tokens and the attribution metric becomes the log-probability summed over the answer's tokens, with the correct answer's tokens teacher-forced on both the clean and the corrupted run. Training targets end with an end-of-sequence token so greedy decoding stops after the answer. Rank 32 and Llama-2's budgets (≈ 2.50M / 5.00M / 12.49M) apply throughout.

### Step 5.2: What counts as a success?
- **Data:** Llama-2 calibration.
- **What we test:** how to label successes when the base model rarely gets answers exactly right. RAFT has this problem badly: Llama-2 gets 4% exact match on HotpotQA.
- **How we decide:**
  - **Exact match** if it gives ≥ 30 successes and ≥ 30 failures per group within the calibration cap.
  - **Otherwise a softer rule:** the correct answer's probability is above the pool's median, or at least half the answer's digits are right.
- **What this changes later:** the rule is passed on to RAFT (Notebook 6).

### Step 5.3: Calibration size and IG steps
- Same procedure as steps 2.1–2.3, on Llama-2 calibration.
- **Attribution model:** Llama-2 loaded from its fp16 checkpoint and upcast to fp32 without TransformerLens' weight processing, so EAP-IG explains exactly the fp32 model that is labelled (5.2) and trained (D57). Notebook 6 instead loads bf16 weights, matching the RAFT harness.

### Step 5.4: Llama-2 attribution and signal check *(no training)*
- **What we do:** steps 2.4–2.7 on Llama-2 calibration. Its graph has ~7–10× more edges than Pythia's, so the success and failure circuits are found once from all calibration data, and per-problem scores are stored only for the edges in those circuits (~10% of edges). The stability check therefore holds the circuits fixed, which the report states.
- **Also run under the soft success rule** (free, no new attribution), so the soft rule is tested here before RAFT relies on it.
- **What we test:** whether Llama-2's selection is as stable as Pythia's and just as different from AttrSize. **This is the first direct evidence that the signal transfers,** and it costs no training.

### Step 5.5: CircuitLoRA on Llama-2
- **What we do:** its recipe, unchanged (fine-tune on Llama-2 train, circuits before and after on a ~1,000-problem subsample of Llama-2 calibration, top whole layers). As far as we know nobody has run CircuitLoRA on Llama-2 before.

### Step 5.6: Learning rate *(3 runs)* and definition re-check *(≤ 4 runs)*
- **What we do:**
  - **Learning rate:** 3 rates × 1 random placement.
  - **Definition re-check:** Pythia's top two definitions × 2 seeds.
  - **Data:** train on Llama-2 train; score on Llama-2 validation.
- **How we decide:** same rules as steps 3.1 and 3.3. If Pythia's winner loses on Llama-2, the runner-up is used, and we report that the best definition is model-specific even though the procedure transfers.

### Step 5.7: Test *(~15 runs)*
- **Data:** train on Llama-2 train; score once on Llama-2 test.
- **What we do:** ContrastLoRA, CircuitLoRA, AttrSize and Random × 3 seeds at the budget from step 1.5, plus an ordinary LoRA reference (and full fine-tuning if time allows).
- **Output:** the same table and headline comparison as Notebook 4, now on Llama-2.

### Step 5.8: Freeze the RAFT recipe
- **What we do:** write `raft_recipe.json` (every setting ContrastLoRA uses, including the success rule). Also write two example manifests at RAFT's budget (4.19M parameters): ContrastLoRA and a matched Random, each stating its rank, alpha, dropout 0.05 (RAFT's reference LoRA; the manifest overrides the harness, D56) and expected parameter count (the rank for RAFT is the RAFT team's call; the harness defaults to rank 8). This checks that they load in your collaborator's harness.

---

## 9. Notebook 6: ContrastLoRA on RAFT (skeleton for the RAFT collaborator)

**Owner:** Jaden (§0.5 lists what is done for him and what he decides). **Our part:** a skeleton notebook whose sections call the same library functions as Notebooks 2 and 5, plus the frozen recipe (step 5.8) and the Llama-2 EAP-IG tested in Notebook 5. On RAFT, the comparison with CircuitLoRA and the RAFT baselines runs in the RAFT pipeline.

**Sections in the skeleton (each with TODOs and the decision rule written in):**
1. **Load the calibration file:** HotpotQA *training* questions, none from the 128 training / 25 pilot / 200 test questions; one row each with `id, prompt, answer, category`. The category split is the collaborator's.
2. **Long-context check:** EAP-IG memory and time on 3 real prompts (up to 1,024 tokens vs ~30 for arithmetic). If it doesn't fit: bf16 instead of fp32, storing only circuit edges (as in step 5.4), or shorter distractor documents in calibration prompts only.
3. **Corruption rule for HotpotQA.** Candidates: replace the answer's mention in the gold paragraph with a different entity of the same token length; or swap a gold paragraph for a distractor of the same length. Keep the first that works for ≥ 90% of questions.
4. **Success labels** with the rule from step 5.2; check every category has ≥ 30 successes and ≥ 30 failures, otherwise merge categories or add questions.
5. **Attribution, circuits, scores, signal check:** the same calls as Notebook 2.
6. **Selection at 4.19M parameters,** with the rank stated in the manifest. The module space (all 7 module types, or `q_proj`/`v_proj` only, like the RAFT LoRA baseline) is a team decision.
7. **Write manifests** (ContrastLoRA + a matched Random) for `RAFT/raft_circuitlora_train_eval.py`, with dropout 0.05 like the RAFT LoRA baseline (D56).

---

## 10. Time

All estimates are A100-hours. Notebooks apply their own decision rules and stop only at a failed gate, so the long ones can run overnight.

| Notebook | A100-hours | Unattended? |
|---|---|---|
| Library + tests | 0 (local) | — |
| 1 Screen | ~2 | Mostly (Pythia part can run on your Mac) |
| 2 Signal | ~2.5–4.5 | Yes, overnight |
| 3 Choices | ~4.5 | Yes, overnight |
| 4 Main evaluation 1 | ~6.5 | Yes, overnight |
| 5 Llama-2 | ~8–10 (re-estimated after step 1.5 times a run) | Yes, overnight |
| 6 RAFT selection | not ours (RAFT collaborator; ~3–5 for attribution) | — |
| **Total (our side)** | **~23.5–27.5** | |

**If time runs short, cut in this order:**
1. step 3.4 (keep half-and-half);
2. the small and large budgets in step 4.3 (keep medium);
3. full fine-tuning and rank-2 LoRA in step 4.5;
4. AttrSize in step 5.7;
5. CircuitLoRA on Llama-2 (step 5.5).

---

## 11. Settled and still open

**Settled (2026-11-28):**
- Training size: 4,500 problems in total, split equally across categories.
- Signal thresholds: stability ≥ 0.5, overlap with AttrSize ≤ 0.7, used as guides rather than hard cutoffs.
- Headline: ContrastLoRA vs CircuitLoRA on arithmetic. On RAFT: vs CircuitLoRA and the team's RAFT baselines, run in the RAFT pipeline (outside our scope).
- After the outside review: Sequence and LCM merged into one category each (24 candidates); CircuitLoRA always uses its own recipe and unit (whole layers); rank 32 and budgets in layers' worth on both models; Llama-2 stores per-problem scores for circuit edges only; the step 1.3 ceiling is the better of full fine-tuning and rank-32 LoRA; 6 seeds for seed noise in step 3.2; plus the smaller fixes listed in `DESIGN_LOG.md` (D52).

**Still open (team, later):** *(as of 2026-11-30 these are assigned in §0.5: module space, calibration file and success rule → Jaden; the update-method interface → Martin, via `UPDATE_METHODS` in `lib/lora.py`)*
- ~~**Llama-2 with only 1–2 gap categories.**~~ **Settled 2026-11-29 (D64):** NB1 found no Llama-2 gap after the D63 retune; stage 2 is Path B (RAFT only).
- RAFT module space: all 7 module types, or `q_proj`/`v_proj` only.
- The RAFT calibration file: a handoff note plus the data file(s), format agreed with your collaborator when Notebook 6 is close.
- Interface with the update collaborator: which outputs (module sets, scores) and in what format; whether the update method plugs into `lora.py`/`train.py` or runs in its own code.
