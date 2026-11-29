# Handoff: ContrastLoRA (update placement) — from planning to execution

> **Newer: `HANDOFF_NB1_DONE.md` (2026-11-29)** — NB1 finished, D61–D64, pitfalls, and what to check before NB2. Start there.

Written 2026-11-28 and **updated against the final submitted midway report (5 pages, Nov 28)**. Read this first in a new session. It summarizes what the report commits to, what was decided, what is still open, and a notebook pipeline where each notebook's output drives the next.

## 0. Where things are

| File | What it is |
|---|---|
| **Submitted midway report** (5 pages, Nov 28) | **The team's public commitments.** Not in the repo yet; add the PDF (e.g. `papers/midway_report_submitted.pdf`). |
| `Update_Placement/DESIGN_LOG.md` | Decision history (D1–D39) and the reasoning behind each. Also open questions, the "more budget" list, literature notes and measured facts. Where it conflicts with the submitted report, **the report wins** (see §1). |
| `Update_Placement/plan/experiment_plan_short.tex/.pdf` | Condensed experiment plan. **Out of date** (see §2). Useful for the definitions and the skeleton figures and tables. |
| `Update_Placement/plan/critique_2026-11-20.md` | Outside critique of the plan, and which issues were adopted. |
| `Update_Placement/report_fix_list.md` | Fix list for the midway **draft**. Most items were fixed in the submitted version. Keep it only for the final report (citation audit, BibTeX). |
| `Update_Placement/sanity_checks/*.py` | Checks already run: base-model evaluation, failure outputs, layer bias. |
| `CircuitLoRA_Replication/` | Replication notebook and results (Pythia, Add/Sub-300). Its helpers (LoRA layers, EAP-IG wrapper, training loop) are the starting point for the new code. |
| `RAFT/` | Jaden's RAFT pipeline, results and 32-example calibration set (Llama-2-7B, HotpotQA). **Pull first:** local `main` was one commit behind. |
| `papers/` + `papers/README.md` | All cited papers. |

**Roles** (report §6): Martin runs EAP-IG and layer selection; Jaden leads RAFT training and evaluation; Ethan coordinates the matched comparisons and owns ContrastLoRA (this work).

## 1. What the submitted report commits to (this overrides older plans)

- **Framing:** arithmetic on Pythia-1.4B is for **method development and first tests**. The **main evaluation is RAFT-style HotpotQA on Llama-2-7B**. PubMedQA and Gorilla are possible extensions only.
- **Two contributions:** (1) choosing adapter locations from the base model alone, by contrasting successes with failures; (2) a matched-budget protocol, so that placement is the main difference between methods.
- **Primary target:** on HotpotQA, close part of the 5-point exact-match gap between standard LoRA (35.0%) and full fine-tuning (40.0%) **at a matched adapter budget**. Support for the hypothesis: a positive (circuit-guided − random) difference.
- **RAFT comparison:** untuned, standard LoRA, full SFT, CircuitLoRA, matched random placement, and ContrastLoRA.
- **Standard LoRA on RAFT** targets only `q_proj` and `v_proj` in all 32 blocks, at rank 8 and α = 16: **4.19M trainable parameters.** This is the matched budget on RAFT.
- **ContrastLoRA** is described only at a high level: it contrasts successes and failures, maps edge scores to source and destination modules, ranks them, and fills a matched parameter budget in rank order. The detailed §4.1 steps and §5.2 development section from the draft were **cut** from the submission. We are free to finalize the details, but we must stay consistent with that summary.
- **DoRA and AdaLoRA** are now *secondary arithmetic baselines if compute permits* (no longer a core factorial experiment).
- **RAFT calibration:** the 32 examples are for CircuitLoRA. The report says ContrastLoRA will need **a larger calibration set or a softer definition of success**.
- **Seeds:** three seeds per comparison (compute section).
- **Timeline:** calibration by Nov 27 (already passed), **training and evaluation by Dec 4**, final analysis by **Dec 11**.
- **Compute estimate:** about 42 A100-hours in total.

## 2. What is still open, and who or what decides it

### Already settled by the submitted report
PubMedQA/Gorilla scope (out); success criterion (close the LoRA–full-SFT gap; circuit − random > 0); seeds (3); DoRA/AdaLoRA status (secondary, if compute permits); RAFT budget (4.19M, matching standard LoRA).

### Decided by notebooks (write each to `decisions.json`; see §4)
| Question | Decided in | Rule |
|---|---|---|
| Arithmetic calibration size | NB01 | Every category × answer-size bin has ≥30 successes and ≥30 failures |
| Learning rate per budget | NB02 | One rate per budget, chosen on validation with Random placement |
| Does placement matter? (go/no-go) | NB02 | Spread across placements clearly larger than across seeds |
| Modules or layers | NB02 | Whichever unit gives placement more effect |
| Is the signal real? (go/no-go) | NB03 | Stable under bootstrap, and different from AttrSize's selection |
| Is the shuffled null needed? / IG steps | NB03 | Top-k with and without the null; 5 vs 20 IG steps |
| Definition of "weak" | NB04 | (0) differ / (i) underused / (ii) misleading / (iii) missing vs AttrSize, on validation; within 1.5 pp, (0) wins |
| Edge → module mapping | NB05 (optional) | Source / destination / half and half. **Default: half and half**, if there's no time to test it |

### Still team decisions
- [ ] **RAFT calibration for ContrastLoRA (critical path).** Untuned exact match is 4%, so getting ~30 successes takes ~750 calibration questions. Or use a softer definition of success (e.g. token-F1 ≥ 0.5; the untuned F1 is 7.6%, so check how many questions pass), or categories with higher success rates (comparison and yes/no questions). Decide **with Jaden now**, because it gates the ContrastLoRA row of Table 2 by Dec 4.
- [ ] **Pythia budgets.** The report doesn't specify them. "1, 2 and 5 layers' worth at rank 32" on Pythia comes to ≈ **1.05M / 2.10M / 5.24M** parameters. Per layer and per unit of rank: qkv 8,192 + dense 4,096 + 2 × 10,240 (MLP) = 32,768, so ×32 ≈ 1.05M per layer.
- [ ] **How much of the arithmetic validation fits before Dec 4** (see §3, critical path).
- [ ] **RAFT module space:** standard LoRA uses only q and v. Should ContrastLoRA on RAFT choose among all 7 module types (224 modules) or only q and v (64)? Matching the parameter budget (4.19M) is fair either way. All 7 gives placement more freedom.

- [ ] **Llama-2 with only 1–2 gap categories (Ethan, after NB1).** See ROADMAP §11: NB1 prints "REVIEW BEFORE NOTEBOOK 5"; decide before running NB5, since the room check may have sent stage 2 to Path B.
- [ ] **RAFT harness + PEFT 0.22 (for the RAFT collaborator).** `RAFT/raft_circuitlora_train_eval.py:209` passes `rank_pattern=... or None`, which crashes on single-rank manifests (all ours are single-rank). Fix: `or {}` (same for `alpha_pattern`). Their file, so not changed by us; NB5 step 5.8's own harness check already uses `or {}`.

### Where older documents are out of date
- `experiment_plan_short.pdf`: mapping moved into development (D39); budgets and learning rates follow the matched-budget protocol (parameter-matched, LR tuned per budget), not D17/D24; the DoRA factorial is now optional; seeds are 3, not 5; the main evaluation is RAFT.
- `DESIGN_LOG.md`: same caveats. Add D-entries for the report's commitments when the new session starts.

## 3. Notebook pipeline

> **Superseded 2026-11-28 by `ROADMAP.md`** (3 stages, 6 notebooks, D40–D47). Kept for history.

Each notebook: reads `decisions.json` and the artifacts it needs → asserts its prerequisites → runs → writes artifacts and its decision(s) back. A notebook never re-decides an earlier choice.

```
NB01 data ─► NB02 pilot+LR ─► NB03 attribution+signal check ─► NB04 definition ─► [NB05 mapping] ─► NB06 arithmetic validation ─► RAFT application (with Jaden/Martin)
                                                                                                                       └─► [NB07 DoRA/AdaLoRA, if compute permits]
```

**Shared code** lives in one importable module, `Update_Placement/lib/placement.py`, not copied between notebooks. It covers:
- data generation;
- LoRA on an arbitrary module list;
- the budget filler (fill P in rank order by parameter cost);
- training and evaluation (the replication's settings);
- per-example EAP-IG (keep the batch dimension; store fp16);
- circuits, scores, the shuffled null and selection.

It must support both **Pythia** (GPT-NeoX module names) and **Llama-2** (`q_proj`…`down_proj`), so RAFT can reuse it. Add unit tests for the budget filler, the edge → module mapping and normalization.

| NB | Purpose | Outputs | Decides | Compute (A100) |
|---|---|---|---|---|
| **01_data** | 10k unique Add/Sub problems (no-newline format), splits 2.5k / 4.5k / 1k / 2k, categories, answer bins, operand-swap corruptions. Label calibration problems with the base model; top up bins. | `data/*.csv`, `calib_labels.csv` | calibration size | ~0.2 h (runs locally on MPS too) |
| **02_pilot** | LR per budget (≈3 LRs × 3 budgets × 2 Random placements) + pilot at the middle budget (8 random module placements, 6 random layer placements, 1 placement × 3 seeds) | `pilot_results.csv` | LR, go/no-go, unit | ≈34 runs ≈ 2.7 h |
| **03_attribution** | EAP-IG on calibration; IG-step check; success/failure circuits + faithfulness; W(m) for 4 definitions + AttrSize; shuffled null; bootstrap stability; overlap with AttrSize; CircuitLoRA's own selection on our splits | edge/module scores, `circuitlora_layers.json`, figures | go/no-go, null on/off | ~1.5–2 h |
| **04_definition** | Each definition's set + AttrSize's, middle budget, 2 seeds, validation | `definition_results.csv` | definition | ≤10 runs ≈ 0.8 h |
| *05_mapping (optional)* | source / destination / half and half, 2 seeds, validation | `mapping_results.csv` | mapping | ~0.3 h |
| **06_validation_arith** | Test set, **3 seeds**: budget sweep (ContrastLoRA, AttrSize, CircuitLoRA, Random) + CircuitLoRA's mixed setting; the ablation if time allows | `results_arith.csv`, figures | — | ≈ 60–80 runs ≈ 5–6 h |
| **RAFT application** | Apply the frozen recipe to Llama-2/HotpotQA once calibration is solved. ContrastLoRA vs CircuitLoRA vs Random at 4.19M, 3 seeds, frozen 200-question set | Table 2 rows | — | Jaden/Martin's budget (~1 h per RAFT run) |
| *07_update (optional)* | DoRA / AdaLoRA on the arithmetic placements | `results_update.csv` | — | ~2 h |

### Critical path to Dec 4
Compute isn't the bottleneck (about 12–15 A100-hours on the arithmetic side). **Calendar time and the RAFT calibration are.** Suggested order:
1. **Now, in parallel:** decide RAFT calibration with Jaden (§2); build `lib/placement.py` with tests; NB01.
2. **NB03 before NB02** if time is short. The signal check needs no training, and it's the main early go/no-go.
3. **NB02 (LR + pilot) → NB04 (definition).** Skip NB05 and use half and half.
4. **NB06 at the middle budget first** (ContrastLoRA vs AttrSize vs CircuitLoRA vs Random, 3 seeds). Add the other budgets and CircuitLoRA's mixed setting if time allows.
5. **Hand the frozen recipe to RAFT** as soon as NB04 decides the definition. RAFT runs (~1 h each) are the longest pole.

**Gates (stop and rethink):**
- **NB03 says the selection is unstable or ≈ AttrSize:** report that the contrast adds nothing; don't spend RAFT compute on ContrastLoRA.
- **NB02 says placement doesn't matter:** retry at the smallest budget, then report the null.
- **NB04 says no definition beats AttrSize:** continue only as a negative-result test.

## 4. `decisions.json` (shared state between notebooks)
Keep it in the Drive output folder, next to the artifacts:
```json
{
  "calib_size": null,
  "budgets_params": {"1L": 1048576, "2L": 2097152, "5L": 5242880},
  "lr_per_budget": {"1L": null, "2L": null, "5L": null},
  "placement_matters": null,
  "unit": null,
  "signal_ok": null,
  "use_null": null,
  "ig_steps": 5,
  "definition": null,
  "mapping": "half",
  "seeds_validation": 3,
  "raft_budget_params": 4190000,
  "_log": []
}
```
Each notebook appends `{"nb", "key", "value", "evidence", "date"}` to `_log`, and the same decision goes into `DESIGN_LOG.md` as a new D-entry.

## 5. Working preferences (carry these over)
- Ethan makes the design decisions. Present options with trade-offs one at a time, then log the answer. Anything decided by reasoning rather than by an experiment goes on the "more budget" list.
- Keep the writing plain, and define terms before using them.
- Don't commit (per `CLAUDE.md`).
- Verify citations against `papers/`.

## 6. Suggested first prompt for the new session
> Read `Update_Placement/HANDOFF.md` (especially §1–§2), then `DESIGN_LOG.md`. The final report is due Dec 11 and training/eval by Dec 4. First help me settle the RAFT calibration question and the RAFT module space, one at a time. Then build `lib/placement.py` with tests and NB01_data.
