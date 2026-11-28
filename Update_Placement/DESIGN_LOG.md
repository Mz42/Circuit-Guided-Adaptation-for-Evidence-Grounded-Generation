# Update Placement: Design Log

> **Execution handoff (2026-11-28):** see `HANDOFF.md` for the notebook pipeline, the open team decisions and the `decisions.json` scheme.

Running record of the decisions we make, the things we flagged as worth testing, and the questions still open. It is updated as we talk.
The full written plan built from these decisions is `plan/experiment_plan.tex` (compiled: `plan/experiment_plan.pdf`). A condensed version organized as 3 preparation steps + Experiments 1–5 (one per research question), with skeletons and a "more budget" section, is `plan/experiment_plan_short.tex` — the source for the midway report. The earlier undiscussed draft (`EXPERIMENT_PLAN.md`) was deleted on 2026-11-20. Points the plan fills in without a discussed decision are listed as P1–P9 in its "Points to confirm" box.

---

## Research questions (agreed 2026-11-19)

| RQ | Question | Claim | Experiment | Planned figure/table |
|---|---|---|---|---|
| RQ1 Mechanism | Do success/failure deficits in the base model point to where fine-tuning actually changes the model? | (ii) | Weak points vs. what fine-tuning changes | Deficit vs. fine-tuning change, per layer or module |
| RQ2 Small budgets | With adapters only on the chosen spots, does deficit-based placement beat random, frozen magnitude, and CircuitLoRA? | (iii) | Sweep the adapter budget | Accuracy vs. parameter budget, one line per placement method |
| RQ3 Head-to-head | In CircuitLoRA's mixed-rank setting, do we match or beat it without the preliminary fine-tuning run? | (i)/(ii) | Final comparison on the test set | Main results table |
| RQ4 Components | How much does each component contribute? | supports all | Remove one component at a time (strategy C) | Ablation table |
| RQ5 Graph *(optional)* | Does using the graph's structure improve on raw deficit scores? | originality | Graph variants | Small table |

## Decided

| # | Decision | Date | Notes |
|---|---|---|---|
| D1 | Placement granularity goes **no finer than modules** (4 per layer, 96 in total). | 2026-11-19 | Placing per head would require changing the adapter's structure, which overlaps with partner 1's work on the update itself. |
| D2 | **Develop in the selected-only setting, confirm in CircuitLoRA's mixed-rank setting.** Run a pilot first: about 8 random placements × 1 seed, plus 1 placement × 3 seeds. Selected-only is usable only if different placements spread out more than different seeds do. | 2026-11-19 | Only the 1–2 finalists get run in the mixed-rank setting, against CircuitLoRA and random. |
| D3 | Weak-point validation uses **both** tests: compare against what ordinary fine-tuning changes, and placement usefulness. | 2026-11-19 | Placement usefulness **means the RQ2 comparisons** (2026-11-19). There is no separate per-location map; it went to the "more budget" list. |
| D4 | **Testing strategy C:** choose each component with low-noise measures, then build the full method and remove one component at a time on the test set. | 2026-11-19 | Which low-noise measures to use (A1–A3) is still open (Q7). |
| D5 | **Aim for all three claims:** (i) beat CircuitLoRA, (ii) match it without the preliminary fine-tuning run while adding understanding, (iii) win where placement matters more, e.g. small adapter budgets. | 2026-11-19 | Framing them as research questions is still to be agreed (Q10). |
| D6 | **Noise reduction uses paired seeds** (every method gets the same seeds; compare per-seed differences) **and a 2000-example test set.** Accuracy is the only reported metric. | 2026-11-19 | The other options (log-prob scoring, checks that need no training) are not used for choosing components. The "what fine-tuning changes" test stays only as RQ1. |
| D7 | Search for weak points across **all edges**, not only the extracted circuit. | 2026-11-19 | Ethan's idea: a weak point outside the circuit may be **a path the circuit missed**. Analysis: how much of the deficit falls outside the circuit, and whether the outside weak edges form connected paths (links to RQ5). |
| D8 | **One score for both jobs:** the signed per-example EAP-IG score. The circuit is the top 5% of edges by absolute score; weak points come from the signed score. | 2026-11-19 | |
| D9 | **Skip** rerunning the replication with the authors' exact settings. | 2026-11-19 | |
| D10 | **Granularity (X1) is an experiment.** In the pilot, compare random whole layers with random modules at the same budget. | 2026-11-19 | |
| D11 | **Weak-point definition (X2) is an experiment.** Compute all four definitions from the same attribution run and score each with the RQ1 test (does it line up with what ordinary fine-tuning changes?). Only the winner goes on to training-based tests. | 2026-11-19 | |
| D12 | **Keep choosing and reporting separate for RQ1.** Pick the weak-point definition using fine-tuned model #1 (seed A). Report the RQ1 result using fine-tuned model #2 (seed B). | 2026-11-19 | Otherwise RQ1 would overstate the match, because the definition was picked for matching well. |
| D13 | **Contribution metric: m(x) = log p(correct answer token)**, attributed with **operand-swap** corrupted prompts (keep the operator, change one operand). One attribution run. | 2026-11-19 | **How we ruled out the others:** the metric should compare the correct answer against the mistakes the base model actually makes (`fail_outputs.py`). (b) Correct vs. flipped-operator answer: the model gives that answer in only 0.2% of failures, so it tests a confusion the model doesn't have. (c) Correct vs. numbers within ±10: covers only about 30% of failures (median error is 24), and the window size is arbitrary. (d) KL: not signed with respect to correctness, so it can't define weak points. Operator-flip corrupted prompts were dropped for the same reason as (b). |
| D14 | **Categories: operation × carry/borrow (4 categories), defined by hand.** Calibration starts at about 2,500 examples and more are added if a category has too few successes. Attribution is computed per example, so regrouping later is free. Training never runs per category. | 2026-11-19 | Splitting by operation is well supported in the literature; splitting by carry is supported mostly in toy models (see Literature). Testing whether the carry split holds in Pythia is a small finding in itself. Optional free extra: cluster examples by their attribution vectors and compare the clusters with the hand-made categories. |
| D15 | **Edge → location mapping:** the default is half to the source's writing module and half to the destination's reading module (X3 tests the alternatives). **Score each location by summing** the weak-edge scores credited to it. | 2026-11-19 | **Why sum:** a LoRA update changes the whole module, so it affects every edge running through it. A module with many slightly weak edges is a better target than a module with one very weak edge (Ethan). This also fits the "bag of heuristics" account of arithmetic (Nikankin et al.). With the half-and-half split, sum and average give the same layer ranking. |
| D16 | **Required baselines:** Random, **Attribution size** (base-model \|score\| with no success/failure split), and CircuitLoRA. Uniform, Gradient size, and Best measured were moved to the "more budget" list. | 2026-11-19 | **Why attribution size:** it is our method minus the success/failure comparison, so it isolates the new idea. It is also essentially the selection rule of existing work (Zhang et al.'s precise SFT; IFCLoRA). Our data shows it already picks almost CircuitLoRA's layers ([0,2,3,4,6] vs [0,2,4,5,6]), so beating CircuitLoRA alone would not show novelty. It also catches the risk that weak-point scores simply track importance. |
| D17 | **Budgets are matched by number of modules**, not by parameter count. Parameter counts are reported alongside. | 2026-11-19 | At a fixed rank, an MLP module has about 2.5× the parameters of `attention.dense`, so methods can differ somewhat in parameter count at the same budget. |
| D18 | **RQ2 budget sweep:** the number of locations is the knob, with rank fixed at **32** (CircuitLoRA's rank for its chosen layers). **Three budget points: 4, 8 and 20 modules** (1, 2 and 5 layers' worth; 20 matches CircuitLoRA's 5 layers). | 2026-11-19 | Ethan: keep an eye on total compute as decisions are made (see the compute tally). |
| D19 | **Prompt format follows CircuitLoRA.** Training and evaluation use `prompt + "\n"` → answer. Calibration and attribution use the no-newline format, as CircuitLoRA's own circuit discovery does. | 2026-11-19 | Ethan: "if CircuitLoRA doesn't remove it, keep it the same." The format mismatch is CircuitLoRA's own, so we inherit it rather than add one. Base accuracy is 3.3% with the newline and 17.6% without; only the no-newline format has enough successes for the success/failure comparison. |
| D20 | **All development and testing on Pythia-1.4B, Add/Sub within 300.** No second task and no Llama-2 arithmetic. | 2026-11-20 | Reason: it is the only task checked that meets both requirements (enough base successes, and headroom after fine-tuning). It is also CircuitLoRA's main benchmark. Ethan: keep it simple; extra tasks go in the "more budget" list. |
| D21 | **One shared dataset of 10,000 unique problems** (out of 90,152 possible), generated once with a fixed seed: calibration 2,500 / train 4,500 / validation 1,000 / test 2,000. No problem appears in more than one split. | 2026-11-20 | Calibration feeds every method's scores. Train is used by every fine-tuning run. Validation is for development choices. Test is used only for the final RQ2–RQ4 numbers. Train is the same size as CircuitLoRA's. Calibration can be topped up if a category is short of successes. |
| D22 | **Graph theory (RQ5) stays optional.** Run it only if budget and time allow after RQ1–RQ4. | 2026-11-20 | |
| D23 | **Edge scores are normalized:** each edge's per-example score is divided by that example's total, giving its *share* of the effect. | 2026-11-20 | Ethan: raw points don't make sense. Successes have larger totals, so with raw scores every edge looks weaker on failures, and the biggest edges look weakest. That collapses toward the attribution-size baseline. **Known blind spot:** if a failure is a uniform weakening of the whole circuit, all shares stay the same and the failure is invisible. Report this as a limitation. |
| D24 | **Learning rate: CircuitLoRA's values, no tuning.** 3e-4 for normal adapters and 4e-4 for adapters on chosen locations. In the selected-only setting every adapter is on a chosen location, so all use 4e-4. | 2026-11-20 | CircuitLoRA states fixed values and reports no tuning. Random placements also get 4e-4 on their chosen locations, so only the location differs between methods. |
| D25 | **Categories are combined with equal weight**: the placement score is the average of the 4 category scores. | 2026-11-20 | Neutral and simple to explain. |
| D26 | **RQ4 ablation at 8 modules, 5 seeds:** (A) drop the success/failure comparison, which is the attribution-size baseline, so no extra runs; (B) score all examples as one pool instead of per category, about 5 new runs; (C) give each edge to its source layer only (CircuitLoRA's rule) instead of half and half, shared with X3. **X3 also runs at 8 modules**: half-and-half is the main 8-module run of our method from RQ2, source-only is (C), and destination-only needs about 5 new runs. | 2026-11-20 | |
| D27 | **Adopt critique group A (fix the signal before training).** (1) Also stratify successes vs failures by answer size inside each category; (2) score each module against a "shuffled success/failure labels" null (z-score), which removes the bias from rectified noise and from unequal edge counts per module; (3) **before any training**, check that the chosen set is stable under bootstrap and differs from AttrSize's (top-k overlap). If it isn't, stop and report. Also compare 5 vs 20 IG steps on 100 examples, and use trimmed means. | 2026-11-20 | External critique, issues 1, 2, 7, 12 (`plan/critique_2026-11-20.md`). Our error: half-and-half equalizes edges per **layer**, not per **module** (module counts range from 0.5 to about 9,400; verified). |
| D28 | **Critique group D goes to the "more budget" list:** gradient-size, uniform and first-k baselines, plus parameter matching. | 2026-11-20 | Ethan. D16 and D17 stand. |
| D29 | **Drop the graph-theory part (RQ5 / Exp 5).** | 2026-11-20 | Ethan. IFCLoRA already covers graph-based placement on a frozen model. Replaces D22. |
| D30 | **Basic stats only (critique group C, reduced):** name one main comparison in advance (ours vs AttrSize at the smallest budget) and report a confidence interval for it, from a paired bootstrap over test problems pooled across seeds. No extra runs, no 20 random sets, no formal tests. | 2026-11-20 | Ethan: don't need heavy statistics. |
| D31 | **Granularity first, then a usefulness map at the winning unit** (replaces Prep A and Exp 1's "fine-tuning change" selection; critique group B). (1) About 6 random module sets and 6 random layer sets, 1 seed each (12 runs). (2) Usefulness map: each layer alone × 2 seeds (48 runs), or each module alone × 1 seed + about 10 repeats (about 106 runs). The map chooses the weak-point definition and gives the go/no-go and the ceiling. | 2026-11-20 | Proposed, **awaiting Ethan's OK**. Keeps D10 (granularity is an experiment). |
| D32 | **Circuit-based method (replaces D7).** For each category, extract a **success circuit** (top 5% of edges by mean share over the base model's correct answers) and a **failure circuit** (same, over its wrong answers). Score only edges in the union of the two circuits, using the success-minus-failure difference. Mirrors CircuitLoRA, which compares before vs after circuits. | 2026-11-20 | Ethan chose option (b): circuit-based only, with no all-edges comparison row. Report the faithfulness of each circuit. |
| D33 | **No newline everywhere** (replaces D19): calibration, training and evaluation all use `prompt` → ` answer` with no trailing newline. | 2026-11-20 | Base accuracy with the newline is 0% on additions, so calibrating in the training format is impossible. Numbers are not directly comparable to the paper's; every baseline is rerun anyway. |
| D34 | **Method name: ContrastLoRA.** | 2026-11-20 | |
| D35 | **Weak-point definitions in circuit terms** (replace the old four). Edges in the success or failure circuit fall into three groups: only-success ("missing"), both ("weaker"), only-failure ("misleading"). Candidates: **(0) differ** = \|success share − failure share\| over all three groups (CircuitLoRA's rule with before/after replaced by success/failure; **default and tiebreak**); **(i) underused** = success > failure (missing + weaker); **(iii) missing** = only-success edges; **(ii) misleading** = only-failure edges with negative contribution. "Inconsistent" is dropped. | 2026-11-20 | Ethan: "this makes a lot more sense". |
| D36 | **The definition is chosen by a head-to-head on validation** (replaces the "fine-tuning change" selection; D31's usefulness map is not used). Each definition's top 8 modules, plus AttrSize's, are trained in the selected-only setting at rank 32 with 2 seeds and evaluated on validation. The highest mean wins; if within 1.5 pp, (0) wins. Identical sets are trained once. At most 10 runs. The "predicts where fine-tuning acts" analysis is kept as a descriptive result only. | 2026-11-20 | RQ1 becomes "which notion of weak gives the best placement?" |
| D37 | **Test 1 (modules vs layers): random module sets are unrestricted** (any 8 modules). Record each run's parameter count and check whether accuracy simply follows it. | 2026-11-20 | Ethan rejected matching the module-type mix. |
| D38 | **Stratify by answer size with two bins** (answer < 100 vs ≥ 100) inside each category. Compare successes vs failures within each bin, then average. Cells with fewer than 30 successes or failures after topping up calibration are dropped and reported. | 2026-11-20 | Without stratifying, in "+ no carry" 32% of successes but 2% of failures have 2-digit answers, so the contrast would mostly be small vs large numbers. Calibration is topped up as needed (likely to about 5,000 problems, +20–25 min of attribution). |
| D39 | **Development is 3 choices + 2 checks** (report §5.2, as bullets): check that placement matters; Choice 1 modules vs layers; check that the signal is real (no training); Choice 2 definition of weak; Choice 3 edge→module mapping (source / destination / half). The mapping choice **moves from Exp 4a to development** (validation, with the chosen definition, 2 seeds). Everything else is fixed by earlier decisions. | 2026-11-20 | Ethan: "there shouldn't be that many things to figure out". |

## Worth testing (flagged by Ethan)

| # | Question | Notes |
|---|---|---|
| X1 | **Granularity:** whole layers (as in CircuitLoRA) vs individual modules. | A layer-level choice may be too coarse: a random 5 of 24 layers shares about 1 layer with CircuitLoRA's 5. |
| X3 | **Where to fix a weak edge:** at its source (the module that writes), at its destination (the module that reads), or half and half. Tested at module level. | Ethan, 2026-11-19. Comparing them fairly needs **averages per possible edge**: source-only favors early layers and destination-only favors late layers. Half-and-half is balanced by construction (9,612.5 possible edges per layer). |
| X2 | **Definition of a weak point.** | Candidates: (i) contributes less on failures; (ii) contributes negatively on failures; (iii) in the circuit built from successes but missing from the one built from failures; (iv) contribution varies a lot across similar examples. |

## Open questions

| # | Question | Notes |
|---|---|---|
| Q1 | How to **test** whether a weak point is real. | **Leaning toward both:** (a) compare against what ordinary fine-tuning changes (does our base-model signal predict CircuitLoRA's fine-tuning signal?) and (b) placement usefulness (the payoff). Both must be judged against the overall goal. Also considered: a predictive test (free) and a patching/repair test (forward passes only). |
| Q2 | **Order of testing.** Settle decisions one after another instead of trying every combination. | Draft order: (1) does placement matter → (2) weak-point definition and metric → (3) granularity → (4) edge→location mapping and graph variants → (5) final test. Ethan: swapping 2 and 3 could make sense. If a comparison is close, keep both options and carry them forward. |
| ~~Q6~~ | (Settled by D2) Do we **assume placement matters**, and in which regime? | Ethan prefers to assume it does. Our replication data does not show it in CircuitLoRA's mixed-rank regime (see Facts), but the replication was not exact. Options: selected-only adapters, mixed ranks, or both. Proposal under discussion: develop in selected-only, confirm finalists in mixed. |
| ~~Q3~~ | (Settled by D13) Contribution metric c_e(x). | Depends on Q1 and X2. Options: log p(correct); correct vs. operator-flipped answer; correct vs. nearby numbers; KL. |
| ~~Q4~~ | (Settled, see D7–D9) Search for weak points inside the extracted circuit only, or across all edges? | |
| ~~Q5~~ | (Settled, see D7–D9) Should circuit identification and weak-point identification use the same score? | |

| ~~Q7~~ | (Settled by D6) **Low-noise measures for choosing components.** Ethan is unsure about them. A1: score validation log p(correct) instead of accuracy. A2: checks that need no training. A3: paired seeds and a larger test set. Proposed: let the pilot decide empirically. Background: **small gains that add up.** Ethan expects several components to each add a little accuracy, without any one of them beating CircuitLoRA alone. This means testing one decision at a time (Q2) may produce ties at every step. | Options: measures less noisy than accuracy; build the full system, then remove one component at a time; a hybrid of the two. |
| ~~Q8~~ | (Settled, see D7–D9) Rerun the replication with the authors' exact settings (80/20 split, learning rate 2e-4) to see whether the paper's 5-point gap is real? | About 15 runs. Not decided. |
| ~~Q10~~ | (Accepted, see the research question table) Turn the claims into research questions (RQ1 mechanism, RQ2 small budgets, RQ3 the CircuitLoRA setting, plus component and graph questions)? | |
| ~~Q9~~ | (Settled by D5) **What counts as success** for the project? Beat CircuitLoRA's accuracy, or match it without the preliminary fine-tuning run while adding understanding? | IFCLoRA already avoids preliminary fine-tuning, so "no fine-tuning run" alone is not novel. |

## Open: choice of task (raised 2026-11-20)

| # | Question | Notes |
|---|---|---|
| ~~Q11~~ | (Settled by D20) **Is add/sub the right development task?** A team probe found ordinary LoRA reaches about **99%** on add/sub with Llama-2-7B, which leaves no room for placement to matter. | On **Pythia-1.4B**, ordinary LoRA reaches about 81%, leaving about 19 pp of headroom, and more at small budgets. The Llama-2 replication notebook is already set to the **compositional task** `(x ± y) * z` / `(x ± y) / z` (paper Table 3; 80/20 split, 4000/1000). Options: (a) stay on Pythia add/sub; (b) switch to the compositional task or add it; (c) use Llama-2 on a harder task. The probe was **LoRA r=2** (Ethan); the compositional run on Llama-2 was not completed. **Our method has two requirements:** (1) the base model must succeed often enough to compare successes with failures, and (2) fine-tuned accuracy must stay well below 100%. See the task requirements table below. |

### Task requirements check (paper numbers are Pythia-1.4B unless noted)

| Task / model | Base accuracy | Ordinary LoRA | Requirement 1: base successes | Requirement 2: headroom |
|---|---|---|---|---|
| Add/Sub 300, Pythia-1.4B (ours) | 17.6% (no newline) | r2 73.4, r16 81.8 | Yes | Yes (~18 pp) |
| Add/Sub 300, Llama-2-7B (Ethan's probe) | ? | r2 ≈ 99% | ? | **No**, even at r=2 |
| Add/Sub 100, Pythia (paper Table 4) | 46.9% | r16 96.7 | Yes | Barely |
| Compositional `(x±y)*z`, `(x±y)/z`, Pythia (paper Table 3) | **0.9%** | r16 61.1 (CircuitLoRA 67.2, random 62.3) | **No** | Yes (~39 pp) |

## Compute tally (A100-hours, rough; about 5 min per training run)

Budget is about 50 hours. Updated as decisions are made.

| Item | Source | Runs | Estimate | Status |
|---|---|---|---|---|
| Pilot: does placement matter in the selected-only setting? + layers vs modules | D2, D10 | ~17 | ~1.5 h | planned |
| Calibration attribution (2,500 examples, one metric) + top-ups | D13, D14 | — | 2–3 h | planned |
| RQ1: two ordinary LoRA fine-tunes + attribution on each | D3, D12 | 2 | 2.5–4.5 h | planned. **The attribution on the fine-tuned models is the expensive part.** |
| RQ2: 3 budget points × (ours, attribution size, CircuitLoRA × 5 seeds + 5 random) | D16, D18 | ~60 | 5–6 h | planned |
| RQ3: mixed-rank setting, same methods | D2 | ~20 | ~2 h | planned |
| CircuitLoRA's own selection, redone on our splits and format (its fine-tune + "after" circuit) | D16 | 1 | ~1.5 h | planned |
| X3 + RQ4 at 8 modules (new runs: pooled categories, source-only, destination-only) | D26 | ~15 | ~1.5 h | planned |
| RQ5: graph variants | optional | ~10 | ~1 h | optional |
| **Total** | | | **~17–21 h** | |

## Would test with more budget (fixed by reasoning instead of experiment)

For the write-up's "with more budget we would test…" section. Each line notes what we chose and why.

| Item | What we chose | Untested alternatives | Why not tested |
|---|---|---|---|
| Placement granularity finer than modules | Modules at most (D1) | Individual attention heads (needs per-head LoRA masks) | Changes the adapter's structure, which overlaps with partner 1's work |
| Replication with the authors' exact settings | Skipped (D9) | 80/20 split and learning rate 2e-4, to see whether the paper's 5-point gap reproduces | No research question depends on it; about 15 runs |
| Low-noise measures for choosing components | Paired seeds and a 2000-example test set only (D6) | Scoring validation log p(correct) instead of accuracy; checks that need no training | Ethan's preference; accuracy stays the only reported metric |
| How to test whether a weak point is real | Compare against what fine-tuning changes, plus placement usefulness (D3) | Predicting which examples fail; patching to repair failures | Two tests are enough to cover the goal |
| Contribution metric × corrupted prompt | log p(correct) with operand swaps (D13) | The other 5 combinations. The most interesting is the CircuitLoRA-style operator flip, as a contrast showing that the choice of corrupted prompt changes which weak points are found. | Ruled out by error analysis (see D13); each run costs about 1–2 GPU-hours |
| KL-divergence metric (CircuitLoRA's) | Excluded | — | Not signed with respect to correctness, so it cannot define weak points |
| Whether success/failure matching matters | Not tested (Ethan, 2026-11-19: unclear how well the result would carry over to RAFT) | Compare weak points from coarse categories with no matching against weak points from fine categories | It would be a free re-analysis of the same attribution run; skipped because the result may not carry over |
| Scoring a location by its single weakest edge (max) instead of the sum | Sum (D15) | Max: one very weak edge marks the location as weak | Weaker reasoning (a LoRA update changes the whole module), and a single edge's score is noisy |
| Uniform baseline (same parameter count spread over every location) | Not run (D16) | — | Budget. Random covers "does the choice of location matter". The paper's LoRA r16 row plays this role in the mixed-rank setting, and our replication already has it (81.8). |
| Gradient-size baseline (rank locations by training-loss gradient size, no updates) | Not run (D16) | — | Budget. Reviewers may ask how a non-circuit signal compares. |
| Best-measured placement (ceiling) | Not run (D16) | — | Budget. It would need the per-location map below. |
| Per-location usefulness map (train each layer or module alone, then check whether weak-point scores predict which ones help) | Covered by RQ2 instead (D3) | — | 2 h at layer level, about 8 h at module level. It would be a more direct test of "weak points mark useful locations" and would also give the best-measured ceiling. |
| A second task (e.g. CircuitLoRA's compositional `(x±y)*z`) | Not run (D20) | Judge "success" per step (ask the base model `(x ± y) =` on its own) so the method works despite 0.9% base accuracy | Adds complexity; Ethan wants to keep it simple |
| Llama-2-7B arithmetic | Not run (D20) | Small budgets, or harder tasks, on the same model as RAFT | Add/sub saturates even at r=2 (about 99%); attribution on a 7B model is about 5× slower |
| Raw (unnormalized) edge scores | Normalized shares (D23) | Raw scores, which can detect a uniform weakening of the whole circuit | Raw scores mostly track edge size, which duplicates the attribution-size baseline |
| Learning-rate tuning | CircuitLoRA's fixed values (D24) | A sweep on the validation set | Following CircuitLoRA; tuning would add about 12 runs |
| Weighting categories by their share of failures | Equal weight (D25) | Failure-share weighting, which puts more weight where the base model fails most | Equal weight is more neutral |
| Operand-swap vs operator-flip corrupted prompts as an RQ4 row | Not run (D26) | A training-based comparison of the two kinds of corrupted prompt | Already ruled out by the error analysis (D13); would also need 1–2 h of extra attribution |
| Interactions between locations | Measure each location alone, then test combinations only in the final comparison | Full search over combinations of locations | Too many combinations |

## Literature notes

| Paper | What it found | Relevance to us |
|---|---|---|
| [Stolfo et al., EMNLP 2023](https://arxiv.org/abs/2305.15054) | Attention moves operand and operator information to the last token; MLPs compute the result. Holds across 4 pretrained models. | Supports operation as a category |
| [Zhang et al., ICML 2024](https://arxiv.org/abs/2409.01659) | Fewer than 5% of attention heads attend to operands and operators. Fine-tuning **only** those components ("precise SFT") improves math without hurting other tasks. | **Prior art for circuit-targeted fine-tuning.** Must cite, and must explain how our approach differs (success/failure deficits instead of "which components are important") |
| [Nikankin et al., ICLR 2025](https://arxiv.org/abs/2410.21272) | Pretrained LLMs, including Pythia, do arithmetic with a "bag of heuristics": many MLP neurons, each tied to particular number patterns. | Explains why categories overlap. Also supports the idea of weak points as missing heuristics |
| [Merullo et al., ICLR 2024](https://arxiv.org/abs/2310.08744) | About 78% of circuit heads are shared between two different tasks. | Overlap between categories is expected |
| [Quirke & Barez, ICLR 2024](https://arxiv.org/abs/2310.13121) and the [follow-up](https://arxiv.org/abs/2402.02619) | Small transformers trained from scratch handle carry with a distinct mechanism. | Supports carry as a category, but only in toy models |
| [Anthropic, "Biology of an LLM", 2025](https://transformer-circuits.pub/2025/attribution-graphs/biology.html) | In Claude 3.5 Haiku, separate paths compute the ones digit and the overall magnitude of a sum. | Fits our error analysis: the size is usually right but the digits are wrong |
| [Michaud et al., NeurIPS 2023](https://arxiv.org/abs/2303.13506) | Finds a model's discrete "skills" automatically by clustering per-example gradients. | Basis for data-driven categories (the optional clustering extra in D14) |

## Notes for the RAFT hand-off (partner 2)

- **General principle for categories:** group examples by input features that plausibly change which pathway the model uses, and that are linked to success or failure. In arithmetic: the operation, carry/borrow, and answer size.
- **Candidate RAFT categories (HotpotQA):** the built-in `type` field (bridge vs. comparison) and `level` field (easy/medium/hard); the evidence condition (oracle document present vs. distractors only); and the answer type (yes/no, entity, number).
- **Check both requirements on RAFT before applying the method:** (1) base Llama-2 answers enough RAFT questions correctly to compare successes with failures; (2) RAFT fine-tuning stays well below the accuracy ceiling. If either fails, the method does not transfer as designed.
- **Arithmetic data is unlimited** (we can generate as many problems as we need), so it can support fine categories. RAFT data is fixed, so its categories will probably have to be coarser.

## Class rubric for the experiments section

- Precise description of both the baseline and the main method, detailed enough to fully replicate. A thoughtful comparison planned. Clear reasoning and a high level of originality or interest. The section is polished.
- A detailed experiment plan with multiple skeleton tables and plots. Each figure is referenced in the prose, with its planned content and analysis goals. A clear mapping between experiments and research questions. The plan reflects thoughtful hypotheses and meaningful contrasts.

## Facts from the checks

- **RAFT baseline (collaborator commit 449026a, 2026-11-20):** Llama-2-7B on 200 HotpotQA questions: untuned **4% EM** (23% of outputs parse), LoRA 35% EM, full SFT 40% EM. The calibration set is 32 examples, which gives **about 1 base-model success**. As planned, the success/failure method **cannot run on RAFT**: requirement 1 fails. Headroom (requirement 2) is fine.

- **Dataset space:** add/sub within 300 with a ≥ b and single-token answers has **90,152 possible problems** (45,002 additions, 45,150 subtractions). The replication used 5,000 of them (4,500 train / 500 test). (`sanity_checks/`)

- **Placement made no measurable difference in the replication.** CircuitLoRA 81.2 ± 2.0, random 81.0 ± 1.6, LoRA r16 81.8 ± 2.2 (5 seeds). The 500-example test set alone adds about ±1.8 pp of noise.
- **The replication was not exact.** Data split 90/10 (from the code) vs 80/20 (paper text); our own evaluation script (none was released); learning rates 3e-4 / 4e-4 (the authors' notebook overrides both to 2e-4); warmup 50 vs 25; data generated with our own seed. In our runs the baselines score higher than the paper's (r16: 81.8 vs 78.4; random: 81.0 vs 77.5), while CircuitLoRA is similar (81.2 vs 82.7). So the gap disappeared because **the baselines got stronger**, not because CircuitLoRA got weaker.
- **The model is Pythia-1.4B:** 24 layers, each with 16 heads and one MLP, giving 231,493 edges. CircuitLoRA puts rank r_c on all 4 linear modules of each chosen layer and rank r_o on all 4 modules everywhere else.
- **CircuitLoRA's layer score is biased toward early layers.** It sums edges by source layer, and layer 0 has 19,176 possible outgoing edges while layer 23 has 17. Giving half of each edge to its source layer and half to its destination makes every layer equal (9,612.5).
- **The base-model circuit alone nearly reproduces CircuitLoRA's choice:** layers [0,2,3,4,6] vs CircuitLoRA's [0,2,4,5,6].
- **About half (48%) of the edges kept in the circuit have a negative score.** CircuitLoRA's metric is KL divergence, which has no direction toward the correct answer.
- **Base accuracy depends on the prompt format.** Without the trailing newline: 17.6% (paper: 18.3%). With `\n` (the fine-tuning format): 3.3%.
- **Base-model failures are mostly wrong values, not wrong operations.** For 98.5% of examples the model prefers the correct answer over the answer for the flipped operator.
- **Accuracy varies widely by difficulty:** from 69% (subtraction, 1-digit answer) down to 3% (addition with carry, answer of 200+).
- **What the base model outputs when it is wrong** (`fail_outputs.py`, 4120 failures, no-newline format):
  - 85.5% of failures output a number. The rest output a space token or `-`.
  - Almost never the flipped-operator answer (0.2%), and almost never a copy of an operand (under 1%).
  - Wrong numbers have the right number of digits 71.5% of the time and the right leading digit 42% of the time.
  - Median error is 24. Only 30% are within ±10. 30% are off by a multiple of 10 (a slipped digit).
  - Conclusion: failures are **near-misses in value**, not operator confusions.
- **The replication found its circuits on its own test set** (`circuit_and_test.csv`).
