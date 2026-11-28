# Midway report: fix list (draft of Nov 21)

Reviewed against the current PDF draft. Each item names what to fix and where. Items marked **[decide]** need a team decision before anyone edits; the rest are straightforward edits.

---

## 1. Cross-cutting decisions (settle these first, since many items below depend on them)

- [ ] **[decide] Which task is "main"?** The Approach says the main experiments are RAFT, but ContrastLoRA (§4.1), its development (§5.2) and the first validation (§5.5) are all arithmetic on Pythia. Suggested framing: *arithmetic on Pythia-1.4B is the development and first test; RAFT on Llama-2-7B is the main evaluation.* State this once, in the Approach.
- [ ] **[decide] Number of seeds.** Currently: §5.1 uses 5, §5.2 and §5.3 use 2, Table 3 uses 3, and Table 4 says "10 instead of 3". Pick a number for validation runs and say once that development runs use 2.
- [ ] **[decide] One success criterion.** The Intro's target is to *close part of the 5-point gap between LoRA and full fine-tuning on HotpotQA*. §4.3's target is to be *non-inferior to CircuitLoRA within δ = 2 points*. Either keep one, or present one as primary and the other as secondary.
  - §4.3 is also not achievable as written: with 3 seeds the CI is about ±7 points (Table 4's own text), so "CI above −2" can't be shown. Either loosen the criterion (e.g. a mean difference ≥ −2, reported with its CI) or plan more seeds for the primary comparison.
- [ ] **[decide] Which datasets are in scope.** The Intro and contribution bullet promise PubMedQA and Gorilla. §2.1 says they are "outside the current experimental usage", Table 3 has only HotpotQA, and Table 4 lists them as an extra-budget item. Either drop them from the Intro and contributions, or mark them as "if budget allows".
- [ ] **[decide] RAFT calibration set.** §2.2 and §5.4 use 32 calibration questions. At 4% base accuracy that gives about 1 success, so ContrastLoRA can't build a success circuit (§5.5 says this). Choose how to address it, and make §2.2, §5.4 and §5.5 agree. Options: a larger calibration set (about 750 questions for about 30 successes), a softer definition of success (e.g. token-F1 above a threshold), or categories where the base model succeeds more often.
- [ ] **[decide] The DoRA / weight-update experiment appears three times, with different details:**
  - §4.2: "same placements with LoRA and DoRA at the middle budget";
  - §5.3: "ContrastLoRA and Random with DoRA, on validation, 2 seeds";
  - §5.5: "ContrastLoRA, CircuitLoRA and Random with *the best-performing weight update*, on test".

  Merge into one description (which placements, which split, DoRA or "best"), and have the other two sections point to it.
- [ ] **[decide] Uniform and LowRankGrad.** §4.2 lists them as standard baselines. §5.3 says "if time allows". Table 4 lists "Uniform, gradient size, AdaLoRA, DoRA" as extras that need more budget, which also contradicts DoRA being a core experiment in §4.2. Pick one status for each.

---

## 2. Citation audit (checked against the PDFs in `papers/` and web sources)

### 2a. In-text attributions to fix
| Where | Current text | Problem | Fix |
|---|---|---|---|
| §3 | "Conmy et al. [2023] presents CircuitLoRA" | Wrong paper | Wang et al. [2025] |
| §3 | "Conmy et al. [2023] also introduces robustness…" | Wrong paper (verified) | Wang et al. [2025] |
| §3 | "The aim of MI … [Conmy et al., 2023]" | Weak source for a general claim | Olah et al. [2020] |
| §3 | "Circuits are a subgraph of neurons with high activations…" (no citation, wrong definition) | Contradicts the Intro | Use the Intro's definition, citing Wang et al. [2023] (IOI) |
| §3 | RAFT described as "parameter-efficient adaptation of Llama-2-7B" | Mischaracterized | RAFT trains with distractor documents and chain-of-thought answers for domain-specific RAG |
| Intro and §4 | "plain LoRA reaches about 99% on Add/Sub with Llama-2-7B" | Reads like a literature result but is our own pilot | Say "in our pilot (LoRA r=2)" |
| Intro | "most neurons in Qwen3-32B appear to have one main job [Cammarata, 2026]" | The essay says about 90% of neuron **poles**, from **preliminary** audits | "preliminary audits suggest about 90% of neuron poles in Qwen3-32B have one main job" |
| Intro and §3 | Takehi et al. numbers (0.016% of weights, 7.9% → 48.1% on MATH-500) | The 7.9 → 48.1 figures match coverage; **0.016% is not confirmed**. Note the edits were made by a proprietary model | Check 0.016% against the original post. Optionally cite the independent critique, arXiv:2611.08070 |
| Intro | Lyra [2026] cited via cryptobriefing.com | A crypto news site is a weak source | Cite the original X post (@_lyraaaa_, Oct 24, 2026), hedge it ("informal report"), or drop it |

### 2b. Bibliography entries
| Entry | Status |
|---|---|
| Biderman et al. 2023 (Pythia, ICML) | OK |
| Cammarata 2026 (Goodfire essay) | Real (Oct 15, 2026). Add the date; keep it labeled "working hypothesis" |
| Conmy et al. 2023 (ACDC, NeurIPS 36) | OK. Only the in-text uses are wrong (see 2a) |
| Hanna et al. 2024 (EAP-IG, COLM) | OK |
| Hu et al. 2022 (LoRA, ICLR) | OK |
| Jin et al. 2019 (PubMedQA, EMNLP-IJCNLP) | OK |
| Kalajdzievski 2023 (rsLoRA, arXiv:2312.03732) | OK |
| Lewis et al. 2020 (RAG, NeurIPS 33) | OK |
| Liu et al. 2024 (DoRA, ICML) | OK |
| Lyra 2026 | Real (X post, Oct 24, 2026). Replace the cryptobriefing URL with the X post, or drop it |
| Olah et al. 2020 (Zoom In, Distill) | OK |
| Patil et al. 2023 (Gorilla, arXiv:2305.15334) | OK. A published version exists; consider citing it |
| Takehi et al. 2026 (blog post) | Real (Nov 2, 2026, MIT CSAIL). See the 0.016% note in 2a |
| Touvron et al. 2023 (Llama 2) | OK |
| Wang, K. et al. 2023 (IOI, ICLR) | OK |
| Wang, S. et al. 2024 (LoRA-GA, NeurIPS 37) | OK |
| Wang, X. et al. 2025 (CircuitLoRA, ICML, PMLR 267) | OK |
| Yang et al. 2018 (HotpotQA, EMNLP) | OK |
| Zhang, Q. et al. 2023 (AdaLoRA, ICLR) | OK |
| Zhang, T. et al. 2024 (RAFT) | Venue missing: **COLM 2024** |

### 2c. Citation hygiene
- [ ] **Three "Wang et al."** (2023 IOI, 2024 LoRA-GA, 2025 CircuitLoRA) and **several "Zhang et al."** (2023 AdaLoRA, 2024 RAFT, 2024 precise SFT, 2026 IFCLoRA, the last two if added). natbib keeps them apart by year, but when two share a year (RAFT and precise SFT, both 2024) it will print 2024a/2024b. Make sure the bib keys are distinct, and name the method the first time it's cited ("RAFT [Zhang et al., 2024a]").
- [ ] Use `\citep` (parenthetical) vs `\citet` (textual) consistently. Several "Hu et al. [2022]"-style citations should be parenthetical.
- [ ] Every number from a paper should be traceable: the LoRA "10,000× / 3×" (OK, from the LoRA abstract), and the HotpotQA / PubMedQA / Gorilla counts (OK).

### 2d. Missing citations: BibTeX (author lists checked against the PDFs)
```bibtex
@article{zhang2026ifclora,
  title   = {{IFCLoRA}: Topology-Aware Rank Allocation for Parameter-Efficient Fine-Tuning},
  author  = {Zhang, Wei and Liu, Xinwu and Cheng, Yihang},
  journal = {arXiv preprint arXiv:2607.22251},
  year    = {2026}
}
@inproceedings{zhang2024arithmetic,
  title     = {Interpreting and Improving Large Language Models in Arithmetic Calculation},
  author    = {Zhang, Wei and Wan, Chaoqun and Zhang, Yonggang and Cheung, Yiu-ming and Tian, Xinmei and Shen, Xu and Ye, Jieping},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning},
  year      = {2024}
}
@inproceedings{prakash2024finetuning,
  title     = {Fine-Tuning Enhances Existing Mechanisms: A Case Study on Entity Tracking},
  author    = {Prakash, Nikhil and Rott Shaham, Tamar and Haklay, Tal and Belinkov, Yonatan and Bau, David},
  booktitle = {International Conference on Learning Representations},
  year      = {2024}
}
@inproceedings{jain2024mechanistically,
  title     = {Mechanistically Analyzing the Effects of Fine-Tuning on Procedurally Defined Tasks},
  author    = {Jain, Samyak and Kirk, Robert and Lubana, Ekdeep Singh and Dick, Robert P. and Tanaka, Hidenori and Grefenstette, Edward and Rockt{\"a}schel, Tim and Krueger, David},
  booktitle = {International Conference on Learning Representations},
  year      = {2024}
}
@inproceedings{stolfo2023mechanistic,
  title     = {A Mechanistic Interpretation of Arithmetic Reasoning in Language Models using Causal Mediation Analysis},
  author    = {Stolfo, Alessandro and Belinkov, Yonatan and Sachan, Mrinmaya},
  booktitle = {Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing},
  year      = {2023}
}
@inproceedings{nikankin2025arithmetic,
  title     = {Arithmetic Without Algorithms: Language Models Solve Math with a Bag of Heuristics},
  author    = {Nikankin, Yaniv and Reusch, Anja and Mueller, Aaron and Belinkov, Yonatan},
  booktitle = {International Conference on Learning Representations},
  year      = {2025}
}
@article{subramanian2005gsea,
  title   = {Gene Set Enrichment Analysis: A Knowledge-Based Approach for Interpreting Genome-Wide Expression Profiles},
  author  = {Subramanian, Aravind and Tamayo, Pablo and Mootha, Vamsi K. and others},
  journal = {Proceedings of the National Academy of Sciences},
  volume  = {102},
  number  = {43},
  pages   = {15545--15550},
  year    = {2005}
}
@inproceedings{syed2024attribution,
  title     = {Attribution Patching Outperforms Automated Circuit Discovery},
  author    = {Syed, Aaquib and Rager, Can and Conmy, Arthur},
  booktitle = {Proceedings of the 7th BlackboxNLP Workshop},
  year      = {2024}
}
@inproceedings{pan2024lisa,
  title     = {{LISA}: Layerwise Importance Sampling for Memory-Efficient Large Language Model Fine-Tuning},
  author    = {Pan, Rui and Liu, Xiang and Diao, Shizhe and Pi, Renjie and Zhang, Jipeng and Han, Chi and Zhang, Tong},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2024}
}
@article{gao2025sublora,
  title   = {Automatic Rank Determination for Low-Rank Adaptation via Submodular Function Maximization},
  author  = {Gao, Yihang and Tan, Vincent Y. F.},
  journal = {arXiv preprint arXiv:2507.01841},
  year    = {2025}
}
```
**Must add:** IFCLoRA, precise SFT, Prakash, Jain, and GSEA (if the permutation step stays in §4.1). **Should add:** Stolfo and Nikankin (they justify the categories). **Optional:** Syed, LISA, SubLoRA.

## 3. Things used before they are introduced

| Term | Where it's first used | Where to introduce it |
|---|---|---|
| **AttrSize** | §4.2 ("Besides Random, AttrSize, and CircuitLoRA…"), with no definition | §4.1, after the five steps: "AttrSize: the same pipeline without the success/failure contrast (one circuit per category, edges scored by mean \|c̃\|)". This is the key baseline, so define it explicitly. |
| **Random vs RandomLoRA** | RandomLoRA in §4 and §5.1 means 5 random *layers* in the mixed setting. Random in §4.2 and §5 means random *modules* filling the budget. | Define both at first use, or rename one (e.g. "RandomLoRA (CircuitLoRA's control)" vs "Random placement"). |
| **Edge, source and destination** ("the module it leaves / enters") | §4.1 step 4 and §5.2 | One sentence in §4.1, or in the Intro's circuit definition: an edge runs from one component (head or MLP), which *writes* through its output module, to a later component, which *reads* through its input module. |
| **c̄^S, c̄^F notation** | §5.2 (the "differ" definition) | §4.1 step 3: "write c̄_e^{S_C}, c̄_e^{F_C} for the mean normalized score of edge e over successes and failures". |
| **Arithmetic data splits** (calibration / train / validation / test) | §5.2 ("validation set") and §5.5 ("held-out test set") | Not described anywhere. Add one sentence to §2, or to the start of §5.2: 10,000 problems, calibration 2.5k / train 4.5k / validation 1k / test 2k, with no overlap. |
| **Prompt format for arithmetic** | Implied in §4.1 (attribution) | Not stated. Our design uses the **no-newline format** for calibration, training and evaluation (with the newline, the base model gets 0% of additions). Table 1's footnote mentions the newline, so say which format the new experiments use. |
| **HotpotQA question types** (bridge vs comparison) | §5.5 | §2.1 or §2.2: HotpotQA labels each question as bridge or comparison. |
| **"Experiment 1"** | §4.1 step 3 ("the exact definition is chosen in Experiment 1") | There is no "Experiment 1". Change to §5.2. |
| **Middle budget** | §4.2 / §5 | Defined implicitly by §4.2's three budgets. Fine, but §4.2's numbers are Llama sizes (see §4.2 below). |
| **"Strength checks", "faithfulness and stability checks"** | Abstract / Intro (change 3) | Never described in §4 or §5; the checks were cut from §5.2. Either describe them in one sentence (§4.1 or §5.2) or remove them from the Intro. |

---

## 4. Section by section

### Abstract
- [ ] Says **two** improvements (placement + update protocol). The Intro says **three** changes, and the contribution bullets list four. Align them.
- [ ] Doesn't name ContrastLoRA. Consider naming it.

### 1 Introduction
- [ ] Change (3), "checks of circuit faithfulness and stability before any circuit guides training", isn't described in §4 or §5 (see the table above).
- [ ] "Beat random and uniform placement only where the attribution signal passes our strength checks": same issue.
- [ ] Success target conflicts with §4.3 (see §1 of this list).
- [ ] PubMedQA / Gorilla promise conflicts with §2.1 and the compute tables (see §1 of this list).
- [ ] Contribution bullet 3 ("base-model-only placement…") should say *success/failure contrast*. IFCLoRA (2026) already does base-model-only placement (see Related Work below), so the contrast is the novel part.
- [ ] Sources: Lyra (an X post reported by a crypto news site) and the Cammarata essay are not peer-reviewed. Keep them only if hedged ("informal reports suggest…"), or drop them.

### 2 Dataset / Task
- [ ] §2.2 says **3 distractors**; Table 4 mentions "all **four** distractors"; §2.1 describes the standard **8**. State the pilot number once.
- [ ] §2.2 calls the frozen 200 questions "validation questions … for final model comparison". That is a **test** set. §4.2 also tunes the learning rate "on validation", and RAFT has no separate validation split described. Add one, or say tuning uses part of the training data.
- [ ] Add the arithmetic splits and format (see the table above), or point to where they are described.
- [ ] Typos: "teh", "formet", "ID's", "if reserved", "example sare", "evaluaton".

### 3 Related Work: errors and missing work (highest priority after §1)
**Factual errors:**
- [ ] "Conmy et al. [2023] presents CircuitLoRA": **wrong**. CircuitLoRA is Wang et al. [2025]. Conmy et al. is ACDC.
- [ ] "Conmy et al. [2023] also introduces robustness as a criterion for evaluating circuit stability under perturbed inputs": **misattributed (verified)**. The robustness score, the Jaccard similarity of circuits under dataset perturbations, is introduced by **Wang et al. [2025] (CircuitLoRA)**. ACDC only remarks that ACDC itself "is not robust". Change the citation to Wang et al. [2025]. It also supports Intro change (3): our stability check is CircuitLoRA's robustness idea.
- [ ] "Circuits are a subgraph of neurons with high activations for similar inputs" is inaccurate and contradicts the Intro's (correct) definition. Use the Intro's definition: a subgraph of components and edges that implements a behavior.
- [ ] "The aim of Mechanistic Interpretability … [Conmy et al., 2023]": cite Olah et al. [2020] instead.
- [ ] The EAP-IG sentence is garbled ("a method for efficient computation of circuits and faithfulness, a method for evaluating…"). Rewrite: EAP-IG scores each edge's effect on a metric using integrated gradients; *faithfulness* measures how much of the full model's behavior the circuit alone reproduces.
- [ ] RAFT (Zhang et al. [2024]) is described as studying "parameter-efficient adaptation of Llama-2-7B". RAFT is fine-tuning for domain-specific RAG with distractor documents and chain-of-thought answers, not specifically parameter-efficient. Also fix "come inference time".

**Missing work reviewers will expect:**
- [ ] **IFCLoRA** (Zhang, Liu & Cheng, 2026, arXiv:2607.22251): the **closest prior work**. It traces a frozen model on a calibration set and allocates LoRA ranks by information-flow centrality before fine-tuning. Our "base-model-only" claim must be positioned against it.
- [ ] **Precise SFT** (Zhang et al., ICML 2024, arXiv:2409.01659): fine-tunes only the arithmetic components identified in the base model, which is close to AttrSize.
- [ ] **What fine-tuning changes:** Prakash et al. (ICLR 2024, "Fine-Tuning Enhances Existing Mechanisms") and Jain et al. (ICLR 2024). Both support CircuitLoRA's premise.
- [ ] **Arithmetic mechanisms** (to justify the categories): Stolfo et al. (EMNLP 2023), Nikankin et al. (ICLR 2025, "bag of heuristics", includes Pythia).
- [ ] **Placement and rank allocation:** AdaLoRA is cited. Optionally add LISA (NeurIPS 2024) and SubLoRA (2025).
- [ ] **EAP** (Syed et al., 2024), the basis of EAP-IG. Optional.
- [ ] **GSEA** (Subramanian et al., PNAS 2005): precedent for the label-permutation normalization in §4.1 step 4.
- [ ] LoRA-GA appears in §4.2 but not in Related Work. Fine, or add one line.
- PDFs for everything above except GSEA are in `papers/` (see `papers/README.md`).

**Structure and style:**
- [ ] The Takehi et al. paragraph (a blog post) is the longest in the section. Shorten it to two sentences.
- [ ] Suggested order: MI and circuit discovery → circuit-guided fine-tuning (CircuitLoRA, precise SFT, IFCLoRA) → parameter-efficient placement and rank allocation (LoRA, AdaLoRA, DoRA, SubLoRA) → RAG and RAFT.
- [ ] Fix the sentence fragment "Llama 2-7B because it is the base model used by RAFT…".
- [ ] Citation style: several "Hu et al. [2022]"-style citations should be parenthetical (`\citep`).
- [ ] Typos: "Stand LoRA", "fune-tuning", "extermal", "paremeters", "identifed", "casually" (in the proposal).

### 4 Approach (intro paragraph)
- [ ] "Main experiments use RAFT" vs §4.1/§5 on arithmetic (see §1 of this list).
- [ ] "So on Llama we also test a selected-only setting": the selected-only setting is used on **Pythia** in §5.2/§5.5. Reword it to apply to both.

### 4.1 Module Selection
- [ ] Step 3: "Each edge in **both** circuits" should be "in **either** circuit" (the union). Edges in only one circuit matter most: they are the missing and misleading groups.
- [ ] Step 3: "chosen in Experiment 1" should be "§5.2".
- [ ] Step 3: define the c̄^S / c̄^F notation used in §5.2.
- [ ] Step 5: "pick the top k" conflicts with §4.2, which fills a **parameter budget** in rank order. Use: "rank modules … and fill the budget in rank order (§4.2)".
- [ ] Add the AttrSize definition here (see the table above).
- [ ] Categories are arithmetic-specific. Add "(for RAFT, question types; §5.5)" or make step 1 general.

### 4.2 Weight Updating on the Selected Modules
- [ ] Budgets are given in **Llama-2-7B** parameters (2.50M / 5.00M / 12.49M), but development and the first validation are on **Pythia-1.4B**. Say "1, 2 or 5 layers' worth at rank 32", with Llama numbers as an example.
- [ ] Learning rate "chosen on validation": RAFT has no validation split (see §2).
- [ ] DoRA factorial: merge with §5.3 and §5.5 (see §1 of this list).
- [ ] Uniform and LowRankGrad status (see §1 of this list).

### 4.3 Success Criterion
- [ ] Can't be met with the planned seeds (see §1 of this list).
- [ ] Specify the task (HotpotQA? arithmetic? both?) and the budget it applies to.

### 5.1 CircuitLoRA replication
- [ ] Fine. One small thing: "trails uniform LoRA by 0.6": label it "LoRA r=16" to match Table 1. "Uniform" is a different baseline in §4.2.

### 5.2 ContrastLoRA Development
- [ ] "We **therefore** put adapters only on the selected modules…": the sentence that gave the reason was cut, so "therefore" now dangles. Either restore the reason ("in our replication, CircuitLoRA's chosen layers did no better than random ones (§5.1)") or drop "therefore".
- [ ] Definitions (0)–(iii) use c̄^S, c̄^F (define them in §4.1).
- [ ] "Ties within 1.5 points go to (0)": fine.

### 5.3 Adapter Type and Circuit-Free Baselines
- [ ] Overlaps with §4.2 and §5.5 (see §1 of this list). "With the design fixed, we run two checks": these come after development but before validation. Consider merging into §5.5, or renaming §5.3 to make the order clear.
- [ ] "LowRankGrad, which ranks modules by the low-rank energy of the base model's gradient": fine, defined in §4.2.

### 5.4 RAFT
- [ ] "EAP-IG will be applied using only the 32 example training calibration set to identify critical llama-2 layers" describes **CircuitLoRA** on RAFT. ContrastLoRA on RAFT needs more successes (see §1 of this list). Make §5.4 and §5.5 agree.
- [ ] Table 2 has "Circuit-guided LoRA": specify CircuitLoRA vs ContrastLoRA (both should appear).
- [ ] Typos: "martched", "ful-SFT".

### 5.5 ContrastLoRA Validation
- [ ] Depends on the decisions in §1 of this list (seeds, the weight-update experiment, RAFT calibration).
- [ ] "Held-out test set" for arithmetic: define the split (see §2).

### 6 Plan, Human Work & AI Use
- [ ] Typos: "repsective", "scrips", "orginal".

### 7 Compute
- [ ] Table 3 counts "CircuitLoRA" and "Our method" on the "main task" as **Llama-2-7B** runs at 0.3 GPU-h each. But development and arithmetic validation run on **Pythia** (about 5 min per run), and Llama saturates on arithmetic (about 99%).
- [ ] Table 3 leaves out §5.2 development (about 26 runs), the 3-budget sweep, the ablation and the weight-update experiment. Recount: on Pythia these are cheap, about 0.08 h per run.
- [ ] Table 4: "Baselines: Uniform, gradient size, AdaLoRA, **DoRA**": DoRA is a core experiment in §4.2 and §5.3, so it shouldn't be in the extra-budget list.
- [ ] "10 seeds instead of 3": align with the seed decision.
