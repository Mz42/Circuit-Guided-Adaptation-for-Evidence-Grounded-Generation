# ContrastLoRA Implementation Plan

> **For agentic workers:** this plan is executed by parallel subagents, each owning specific files. **Read `Update_Placement/ROADMAP.md` first** (the source of truth for *what* and *why*); this file fixes *how*: file ownership, interfaces and tests. Do **not** make git commits (repo rule). Do not edit files you don't own; if an interface here is wrong, stop and report instead of changing it.

**Goal:** build `Update_Placement/lib/` (shared library with tests) and six notebooks (`Update_Placement/notebooks/NB1`–`NB6`) that carry out ROADMAP.md sections 4–9 on Colab.

**Architecture:** notebooks are thin: they call `lib` functions and apply the decision rules from ROADMAP.md, passing decisions only through `decisions.json`. All heavy logic lives in `lib`. Code adapts released code where it exists: the CircuitLoRA authors' repo `Xu0615/FinetuneCircuits` at commit `fdaeeaac63d555aa4bfcae1d4d0cf25e30b8c70f` (data generators, `eap` package, `Circuit_LoRa/circuit_weighted_lora.py`, `Circuit_LoRa/changecircuit_edge_keylayer.py`) and our replication notebook `CircuitLoRA_Replication/circuitlora_replication_Gen_Ai.ipynb` (cell 4 has working `build_lora_model`, `train`, `eval_accuracy`, `load_hooked`, `find_circuit`, `critical_layers_from_circuits`). Read those files with `gh api 'repos/Xu0615/FinetuneCircuits/contents/<path>?ref=fdaeeaac63d555aa4bfcae1d4d0cf25e30b8c70f' --jq .content | base64 -d`. Record the source file + commit in a comment above anything adapted.

**Tech stack:** Python 3.13 (Colab default runtime; D61), torch, transformers 4.57.6, transformer_lens 2.18.0, peft, pandas, numpy, scipy, wandb, pytest, nbformat. Local env: `conda activate contrastlora` (`source ~/miniconda3/etc/profile.d/conda.sh` first). Run tests from the repo root: `python -m pytest Update_Placement/tests -q`.

**Local test models** (`tests/conftest.py`): `EleutherAI/pythia-14m` (tiny GPT-NeoX, CPU-fast), Pythia-1.4B tokenizer/config (cached), `hf-internal-testing/llama-tokenizer` (same tokenizer as Llama-2, ungated). Llama-2-7B itself is never loaded locally. Tests must run on CPU in under ~2 minutes total per file; mark anything slower `@pytest.mark.slow`.

---

## 0. Already written (owned by the lead; read, don't edit)

| File | What it provides |
|---|---|
| `lib/__init__.py` | package marker |
| `lib/models.py` | `ModuleInfo(name, layer, kind, d_in, d_out)` with `.cost(rank)`; `family(model_id)` → `'neox'`/`'llama'`; `n_layers(model_id)`; `adapter_modules(model_id)` (ordered tuple); `module_index(model_id)` → `{name: ModuleInfo}`; `layer_cost(model_id, rank=32)`; `budgets(model_id, rank=32)` → `{'small','medium','large'}` (1/2/5 layers' worth). Kinds: NeoX `qkv, attn_out, mlp_in, mlp_out`; Llama `q, k, v, o, gate, up, down`. Names are full HF paths (`gpt_neox.layers.5.attention.query_key_value`, `model.layers.5.self_attn.q_proj`). |
| `lib/decisions.py` | `load(path)` → `Decisions` with `.get(key, default)`, `[key]`, `.require(*keys)` (raises `MissingDecision`), `.decide(key, value, evidence, nb)` (appends to `_log`, saves atomically). |
| `tests/conftest.py` | puts `Update_Placement/` on `sys.path`; constants `TINY_NEOX`, `PYTHIA`, `LLAMA_TOKENIZER`, `LLAMA2`. |
| `sync.sh` | Drive push/pull (ROADMAP §2). |
| `lib/requirements.txt` | pinned versions (lead writes after the env is built). |

---

## 1. Shared contracts (every agent codes against these)

### 1.1 Problem table (pandas DataFrame; saved as CSV)
One row per problem. Columns:

| Column | Type | Meaning |
|---|---|---|
| `id` | str | `sha1(f"{category}|{prompt}")[:12]`; unique across all sets |
| `task` | str | `addsub`, `muldiv`, `sequence`, `lcm`, `function`, `compositional` |
| `category` | str | e.g. `addsub/add/carry/101-300`, `muldiv/mul/ge100`, `sequence`, `lcm`, `function/slope1-10`, `compositional/add-mul` |
| `prompt` | str | authors' format, **no trailing newline or space**, e.g. `95 - 60 =` |
| `answer` | str | the integer answer as a string, e.g. `35` |
| `target` | str | the training/scoring continuation: `" " + answer` (Pythia: must be one token; Llama: add EOS at train time, not here) |
| `group` | str | `small` / `large`: split at the category's median answer (median taken over that category's full generated pool, fixed per category) |
| `corrupt_prompt`, `corrupt_answer` | str | **ContrastLoRA** corruption: one input number changed (operand for addsub/muldiv/lcm/compositional; authors' rule for sequence/function); same token count as `prompt` for the tokenizer in use; `corrupt_answer != answer` |
| `cl_corrupt_prompt`, `cl_corrupt_answer` | str | **CircuitLoRA** corruption: the authors' rule per task, unchanged (addsub flips `+`/`-`) |
| `split` | str | `screen_eval`, `screen_train`, `calibration`, `train`, `validation`, `test` |
| `success` | bool/NaN | base-model greedy exact match (filled in NB2/NB5; NaN until then) |

Before writing any of this, the data agent checks the label convention the replication's EAP-IG code uses (does the label token include the leading space?) and makes `target` consistent with it; document the finding in `data.py`'s docstring.

### 1.2 Module identifiers and units
Module = full HF path from `models.adapter_modules`. Layer = int. A *placement* is `{module_name: rank}`. Layer-unit placements expand to all modules of the chosen layers.

### 1.3 Attribution outputs (on disk, one directory per run)
```
<dir>/edges.json        # list of edge names in column order, e.g. "a0.h3->a2.h1<q>", "m4->logits"
<dir>/problem_ids.json  # list of problem ids in row order
<dir>/chunk_0000.npy    # float16 array [n_problems_in_chunk, n_edges], signed shares
<dir>/meta.json         # model_id, ig_steps, metric, normalization="abs_sum", edge_subset (null or "circuit_union"), source commit
```
**Share** = raw EAP-IG edge score ÷ (sum of |raw scores| over all edges of that problem); signs kept; `sum(abs(row)) == 1` (up to fp16). For Llama-2 (ROADMAP step 5.4), `edges.json` holds only the circuit-union subset (see 1.5).

`attribution.load_scores(dir)` → `(S: np.ndarray float32 [n_problems, n_edges], edges: list[str], ids: list[str])`.

### 1.4 Edge → module mapping (scoring.py)
Parse an edge name into `(src, dst)` endpoints (use the `eap` Graph's node naming; heads `a{L}.h{H}`, MLPs `m{L}`, `input`, `logits`, destination input type `<q>/<k>/<v>`). Endpoint → module kind:

| Endpoint | NeoX module | Llama module |
|---|---|---|
| source head in layer L | `attn_out` of L | `o` of L |
| source MLP L | `mlp_out` of L | `down` of L |
| destination head q / k / v input in layer L | `qkv` of L | `q` / `k` / `v` of L |
| destination MLP L | `mlp_in` of L | `gate` and `up` of L, half each |
| `input` (source) or `logits` (destination) | none | none |

Rules: `source` (all weight to the source module), `destination` (all to the destination), `half` (0.5 each). Weight assigned to a "none" endpoint is dropped. Result: `scipy.sparse` matrix `M` [n_edges, n_modules] (column order = `models.adapter_modules` order); module scores = `edge_scores @ M`.

### 1.5 Llama-2 circuit-only storage (attribution.py, ROADMAP M4)
One pass: for each problem, compute full per-edge shares; (a) add them into running sums per `(category, group, success)` cell (float32, in memory); (b) write the full fp16 row to a **local temp dir** (`/content/tmp_scores`, not Drive). After the pass, scoring builds the success/failure circuits from the cell sums, takes the union over categories, and `attribution.subset_scores(tmp_dir, keep_edge_idx, out_dir)` writes only those columns to Drive, then deletes the temp dir. Pythia stores all edges directly to Drive.

### 1.6 Run config and results (train.py)
```python
@dataclass
class RunConfig:
    notebook: str            # "nb3"
    step: str                # "3.2_pilot"
    method: str              # "random07", "contrast", "attrsize", "circuitlora", "lora_r16", "full_ft", ...
    model_id: str
    placement: dict[str, int] | None   # {module_name: rank}; None = full fine-tuning
    lr: float                # lr for rank-32 / selected modules
    lr_other: float | None   # lr for rank-8 "other" modules in the mixed setting (else None)
    seed: int
    budget: str | None       # "small"/"medium"/"large"/None
    train_csv: str
    eval_csv: str
    eval_split: str          # "validation" / "test" / "screen_eval"
    epochs: int = 4
    batch_size: int = 8
    grad_accum: int = 4
    warmup: int = 50
    weight_decay: float = 0.01
    max_len: int | None = None   # None = pad to the longest training example
    checkpoints_at: list[int] | None = None   # evaluate after this many training examples (NB1 step 1.5)
    tags: list[str] = field(default_factory=list)
```
`run_id = sha1(json of all fields except tags)[:12]`. `train.run(cfg, runs_csv, out_dir) -> dict` returns and appends one row to `runs_csv`: `run_id`, all config fields (placement as JSON), `n_params`, `train_loss`, `acc` (overall, %), `acc_<category>` per category, `minutes`, `checkpoint_acc` (JSON, if any). If `run_id` is already in `runs_csv`, return that row without training. Logs to W&B (env vars set by the notebook's first cell): `group=cfg.notebook`, `job_type=f"step{cfg.step}"`, `name=f"{cfg.notebook}-{cfg.step}-{cfg.method}-{cfg.budget}-s{cfg.seed}"`, `tags=[model family, method, budget, eval_split] + cfg.tags`, `config=asdict(cfg) | {"run_id": ...}`; logs training loss per step and final metrics. `WANDB_MODE=disabled` must work (tests use it).

### 1.7 Manifest (select.py) — readable by `RAFT/raft_circuitlora_train_eval.py`
```json
{"method": "contrastlora", "model_id": "...", "target_modules": ["model.layers.3.self_attn.q_proj", "..."],
 "rank": 32, "alpha": 64, "dropout": 0.0, "expected_trainable_parameters": 4190000,
 "selection_source": "...", "notes": "..."}
```

---

## 2. Phase 1: library (four agents in parallel; disjoint files)

### Agent A — `lib/data.py`, `tests/test_data.py`
Implements ROADMAP step 1.1 (categories, distinct-problem counts), the six sets (ROADMAP §1 table), corruption, answer groups.
- Port the authors' generators (`2_arithmetic_operations_100/2_arithmetic_operations_100_data/create_math_data.py`, `create_math_mul_div.py`, `create_sequence_data.py`, `create_lcm_data.py`, `create_function_data.py`; compositional from `add_sub_mul_div/4_arithmetic_data/` and `steps/combine_data.py`): same number ranges, prompt formats and single-token filter (Pythia tokenizer). Add/Sub ranges up to 500 (the paper's subtasks), with a ≥ b.
- `CATEGORIES: list[Category]` — the 24 from ROADMAP step 1.1 (`Category(name, task, params)`).
- `enumerate_space(category, tokenizer) -> int`: exact count of distinct valid problems (enumerate; all spaces are small enough).
- `generate(category, n, rng, exclude_ids=set(), tokenizer=...) -> DataFrame` (contract 1.1 columns except `split`/`success`), sampling without replacement from the enumerated space.
- `corrupt(row, tokenizer)` (ContrastLoRA) and `corrupt_circuitlora(row, tokenizer)` (authors' rule), both guaranteeing same token length and a different answer; drop the problem if impossible.
- `build_sets(categories, sizes: dict[split, int | dict[category,int]], seed, tokenizer, exclude_ids=set()) -> dict[split, DataFrame]`: disjoint, equal share per category (except calibration), fixed seed, deterministic.
- `top_up(df_calibration, category, n, seed, exclude_ids, tokenizer) -> DataFrame` for NB2's calibration loop.
- `save_sets(sets, dir)` / `load_set(dir, split)`.
- Tests: 24 categories; `enumerate_space` matches a brute-force count on 2 small categories; geometric-sequence space ≤ 90; every generated answer is single-token for Pythia (`" " + answer`); corruption has equal token length + different answer for every task under **both** Pythia and Llama tokenizers; sets are disjoint; determinism (same seed → same ids); groups split at the median.

### Agent B — `lib/budget.py`, `lib/select.py`, `tests/test_budget_select.py`
- `budget.fill_budget(ranked: list[str] | list[int], budget: int, model_id: str, rank: int = 32, unit: str = "module") -> Selection` where `Selection = dataclass(placement: dict[str,int], params: int, units: list)`. Rule (ROADMAP §3 `budget.py`): add from the top; when the next unit would cross the budget, add it only if that lands closer to the budget than stopping. Layer unit adds whole layers (all modules of the layer at `rank`).
- `budget.random_ranking(model_id, unit, seed) -> list` (deterministic permutation).
- `select.rank(scores: dict[str, float]) -> list[str]` (descending; ties broken by module order).
- `select.layer_scores(module_scores: dict[str,float], model_id) -> dict[int,float]` (sum per layer).
- `select.mixed_placement(chosen_layers: list[int], model_id, r_c=32, r_o=8) -> dict[str,int]` (CircuitLoRA's mixed-rank setup).
- `select.write_manifest(selection, path, model_id, method, alpha=None, dropout=0.0, notes="")` (contract 1.7; `alpha` defaults to `2*rank`, the replication's convention).
- `select.jaccard(a, b)` (stability); `select.shared(a, b)` = |A∩B| / max(|A|, |B|) ("overlap"/"agreement", steps 2.3, 2.7, 5.3, 5.4, NB6).
- Tests: never off by more than half a module's cost; never systematically under (property test over random rankings: mean signed error ≈ 0); layer unit hits `budgets()` exactly for 1/2/5 layers on Pythia and Llama-2; Pythia medium = 2,097,152; Llama-2 layer at rank 32 = 2,498,560; manifest round-trips and its `target_modules`/parameter count are consistent with `models.module_index`.

### Agent C — `lib/evaluate.py`, `lib/lora.py`, `lib/train.py`, `tests/test_train.py`
- `evaluate.predict(model, tok, prompts, max_new_tokens, batch_size) -> list[str]`: Pythia single-token → next-token argmax (as the replication's `eval_accuracy` with `newline=False`); multi-token → greedy generation until EOS/newline. `parse_number(text) -> int | None`.
- `evaluate.accuracy(df, preds) -> dict` (`acc` overall % and `acc_<category>`).
- `evaluate.label_success(model, tok, df) -> pd.Series[bool]`.
- `evaluate.answer_logprob(model, tok, prompts, targets) -> np.ndarray` (sum of log p over target tokens, teacher-forced).
- `lora.apply(model, placement: dict[str,int], alpha_ratio=2.0, dropout=0.0, method="lora")`: LoRA on exactly the listed modules at the listed ranks (PEFT `target_modules` + `rank_pattern`/`alpha_pattern`, or the authors' `circuit_weighted_lora.py` if simpler; check that the trainable-parameter count equals `sum(ModuleInfo.cost(r))`). `method` dispatches through a dict `UPDATE_METHODS = {"lora": ...}` so the update collaborator can add one; `placement=None` means full fine-tuning (all weights trainable).
- `train.RunConfig` and `train.run(cfg, runs_csv, out_dir)` (contract 1.6). Training as the replication's `train` (AdamW with two param groups: `lr` for rank-32/selected modules, `lr_other` for rank-8 modules; HF `Trainer`, fp16/bf16 on CUDA, warmup 50, weight decay 0.01, 4 epochs, batch 8 × accum 4), prompt format `prompt + target` with loss only on target tokens (Llama: append EOS), max_len 32 for arithmetic. Evaluation on `eval_csv` rows of `eval_split`. Optional `checkpoints_at` evaluations (callback). Frees GPU memory at the end.
- Tests (pythia-14m, CPU, `WANDB_MODE=disabled`, ~50 training rows, 1 epoch): trainable params == budget arithmetic; only listed modules get adapters; mixed placement gives two param groups with the right lrs; cached run is skipped (second call doesn't train); `runs.csv` row has the contract columns; `answer_logprob` equals a manual computation on 2 examples; `parse_number` edge cases.

### Agent D — `lib/attribution.py`, `lib/scoring.py`, `tests/test_scoring.py`, `tests/test_attribution.py`
- `attribution.ensure_eap()`: clone `Xu0615/FinetuneCircuits` at the pinned commit into `~/.cache/contrastlora/FinetuneCircuits` (Colab: `/content/FinetuneCircuits`) if missing and put it (and `Circuit_LoRa/`) on `sys.path`. Follow the replication's `load_hooked` settings (fp32, `use_split_qkv_input`, `use_attn_result`, `use_hook_mlp_in`); allow bf16 as an option for Llama-2.
- `attribution.load_hooked(model_id, hf_model=None, dtype="float32", weights_dtype="float16")` (Llama: HF weights loaded in `weights_dtype`, built without TransformerLens weight processing, then cast to `dtype`; D57).
- `attribution.per_problem_scores(hooked, df, out_dir, ig_steps=5, chunk=256, corrupt_cols=("corrupt_prompt","corrupt_answer"), metric="logprob", tmp_dir=None, cell_sums=False)`: EAP-IG with the `eap` package, but **per problem** (batch the problems for speed only if the per-problem scores can be recovered exactly; otherwise batch size 1). Metric = log p(target tokens | clean prompt), teacher-forced, on both clean and corrupted runs. Normalize (contract 1.3), write chunks, resume from existing chunks. With `cell_sums=True` also return per-`(category, group, success)` float32 sums (contract 1.5).
- `attribution.load_scores(dir)`, `attribution.subset_scores(src_dir, keep_idx, out_dir)`.
- `attribution.circuitlora_circuit(hooked, df, name, out_dir, n=1000)`: the authors' dataset-level recipe, unchanged (KL metric, `cl_corrupt_*` columns), as in the replication's `find_circuit`; returns the graph JSON path and faithfulness.
- `scoring.parse_edge(name)`, `scoring.edge_module_matrix(edges, model_id, rule)` (contract 1.4).
- `scoring.cell_means(S, meta)` → means per `(category, group, success)`; `scoring.circuits(S, meta, frac=0.05)` → `{category: {"success": idx_array, "failure": idx_array}}` with the two answer-size groups weighted equally.
- `scoring.edge_scores(definition, S, meta, circuits)` for `differ`, `underused`, `missing`, `misleading` (ROADMAP step 2.6; per category and group: `d = mean_success − mean_failure`; differ = |d| on the union of the two circuits; underused = max(0, d) on the union; missing = |d| on success-only edges; misleading = max(0, −mean_failure) on failure-only edges; average the two groups, then the categories with equal weight), and `attrsize` (mean |share| over all problems, groups and categories weighted equally, all edges).
- `scoring.module_scores(edge_scores, M) -> np.ndarray`.
- `scoring.null_z(S, meta, definition, M, n=200, seed=0)`: shuffle `success` within each (category, group) cell, recompute circuits and scores, return z-scores per module.
- `scoring.bootstrap_topk(S, meta, definition, M, model_id, budget, unit, n=100, seed=0, ..., null=False, n_null=50, ref_null_n=200) -> float` (mean Jaccard of resampled top-k vs full-data top-k, using `budget.fill_budget`).
- `scoring.faithfulness(hooked, df, edge_idx, edges)` (`eap` `evaluate_graph`/`evaluate_baseline`, our metric).
- `scoring.circuitlora_layer_ranking(before_json, after_json, model_id) -> list[int]` (adapt `Circuit_LoRa/changecircuit_edge_keylayer.py` / the replication's `critical_layers_from_circuits`).
- Tests: synthetic edge lists → mapping matrices for all three rules on both families (NeoX half-and-half gives equal totals per layer only for edges with module endpoints — assert the exact expected matrix on a hand-made 2-layer graph); shares have `sum(|row|)=1`; each definition on a hand-made 6-edge example gives the hand-computed result; null_z is ~N(0,1) when labels are random; bootstrap = 1.0 when all problems are identical. `test_attribution.py` (mark `slow`): `per_problem_scores` on pythia-14m with 4 problems runs, writes the contract files, rows normalized, and the sum of per-problem raw scores matches the `eap` batch result on the same 4 problems.

---

## 3. Phase 2: notebooks (two agents in parallel, after phase 1 passes its tests)

Each notebook is a `.ipynb` built with `nbformat` (keep a small generator script `notebooks/_build.py` owned by Agent E that both agents call, or write cells directly). Every notebook:
1. **§0 Setup** — the exact first cell in ROADMAP §2.5 (mount Drive, `pip install -r requirements.txt`, secrets → env vars, `ROOT`, `sys.path`, imports, `D = decisions.load(...)`).
2. **§0.1 Config** — constants (paths under `ROOT/outputs/<nb>/`, seeds, thresholds from ROADMAP as named constants with a comment pointing to the step).
3. **§0.2 Prerequisites** — `D.require(...)` for every upstream key; `OVERRIDE_NEGATIVE_RESULT = False` flag for gates.
4. **One markdown + code section per ROADMAP step**, titled exactly like the roadmap step ("Step 3.2: Does placement matter? Layers or modules?"), with a short markdown paragraph saying what is tested and the decision rule. Each step: computes, saves its tables/figures to `outputs/<nb>/step<x.y>_<slug>/`, logs a W&B run (non-training steps: one run with tables/figures), and calls `D.decide(...)` for its decision. Steps resume (cached runs, existing files are reused).
5. **Last section: Decisions + summary** — prints every decision made in this notebook with evidence; uploads `decisions.json` and key outputs as W&B artifacts.
6. A gate that fails calls `raise SystemExit` with the reason (unless the override flag is set), so an overnight Run-all stops cleanly.

### Agent E — `notebooks/NB1_screen.ipynb`, `NB2_signal.ipynb`, `NB3_dev.ipynb` (+ `notebooks/_build.py`)
Implements ROADMAP §4 (steps 1.1–1.5), §5 (2.1–2.8), §6 (3.1–3.5) exactly, including every threshold, learning rate, run count and decision key listed there. Decision keys: NB1 `cells`, `split_sizes`, `screen_results`, `llama_branch`, `llama_cells`, `llama_knob`, `llama_run_minutes`; NB2 `calib_size`, `ig_steps`, `use_null`, `signal_ok`, `candidate_sets_path`; NB3 `lr_per_budget`, `flagged_categories`, `placement_matters`, `unit`, `definition`, `definition_runner_up`, `mapping`, `frozen_recipe`.

### Agent F — `notebooks/NB4_final_pythia.ipynb`, `NB5_llama.ipynb`, `NB6_raft_select.ipynb`
Implements ROADMAP §7 (4.1–4.6), §8 (5.1–5.8, both paths), §9 (NB6 skeleton: sections 1–7 with TODO cells for the RAFT collaborator, using the same `lib` calls). Reads the NB1–NB3 keys above. Writes `results_arith.csv`, `results_llama.csv`, `raft_recipe.json`, manifests.

---

## 4. Phase 3: review (one agent)
A reviewer reads ROADMAP.md, this plan, `lib/` and the notebooks, runs the tests, and reports: contract mismatches between files, roadmap steps not implemented (or implemented differently), decision keys read before they are written, data-set misuse, and anything that would crash on Colab. The lead fixes or delegates.

## 5. Done when
- `python -m pytest Update_Placement/tests -q` passes (slow tests included) in the `contrastlora` env.
- Every ROADMAP step 1.1–5.8 maps to a titled notebook section, and NB6 has sections 1–7.
- A dry run of NB1 §1.1–1.2 runs locally on CPU/MPS with a tiny sample (`SMOKE = True` config flag that shrinks sizes and uses pythia-14m), so wiring errors surface before Colab.
