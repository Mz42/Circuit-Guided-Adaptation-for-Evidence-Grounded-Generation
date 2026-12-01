# Handoff: update method "M" (Martin)

*Written 2026-11-30. You don't need to have been in any of our conversations to use it. Where it disagrees with `ROADMAP.md` §0, the ROADMAP wins. Tell Ethan about the disagreement.*

**In one paragraph.** Your job is a weight-update rule other than plain LoRA. We call it **M** until you name it. It may use circuit information. First, test M on our Pythia-1.4B arithmetic test bed against plain-LoRA runs that are already finished, using the same placements (where the adapters go), the same parameter budgets and the same seeds. Then turn M into an option of the RAFT harness so Jaden can train ContrastLoRA + M and CircuitLoRA + M on Llama-2 / HotpotQA. You don't choose placements. They are frozen.

---

## 1. Goal and deadlines

| When | What |
|---|---|
| **Dec 1 (day)** | M works in `lib`'s training loop, and the Pythia "+ M" runs and comparisons are done (§5, §6) |
| **Dec 1, noon** | M is an option in the RAFT harness (`RAFT/raft_circuitlora_train_eval.py`), so Jaden can run C + M and CircuitLoRA + M (§8.3) |
| **Dec 1, night** | **Results freeze.** Ethan merges the poster table |
| **Dec 2** | Poster. **Your panel: the update method, plus RAFT faithfulness** (your CircuitLoRA circuits on RAFT: −0.08 before / 0.18 after fine-tuning, against CircuitLoRA's 0.7 bar) |

Fallback, decided in advance: the poster shows every row finished at the freeze, with its CI. Rows not finished are listed as "in progress".

## 2. What is already done for you

| Item | Where |
|---|---|
| **Pythia test bed:** Pythia-1.4B-deduped, 6 arithmetic categories, fixed splits: train 4,500 / validation 1,000 / test 2,000. Each run takes about 1–3 minutes on an A100 | Drive `outputs/data/pythia/{train,validation,test}.csv` |
| **Training loop:** `lib/train.py` (4 epochs, batch 8 × grad-accum 4, weight decay 0.01, loss on answer tokens only). It caches runs by `run_id`, counts parameters, logs to W&B and saves predictions for every test problem | `lib/train.py` |
| **Swap point:** `UPDATE_METHODS` in `lib/lora.py`. You register your class there; `RunConfig(update=...)` passes it to `lora.apply` (§8.1, done) | `lib/lora.py` |
| **Frozen placements at 3 budgets** (rank 32; small / medium / large = 1,048,576 / 2,097,152 / 5,242,880 parameters = 1 / 2 / 5 layers' worth) | `results/nb4_final/step4.2_freeze/sets.json` (on Drive: `outputs/nb4_final/step4.2_freeze/sets.json`). R1's module sets: `outputs/nb2_signal/step2.8_candidates/candidate_sets.json` |
| **Plain-LoRA results for every set** (NB4, 3 seeds, test). Predictions for each problem are saved, so your runs pair with them problem by problem | `outputs/runs_nb4.csv`, `big/checkpoints/nb4/<run_id>_preds.csv` |
| **Circuit information you may use:** per-module scores for each definition and edge-to-module rule (columns like `differ\|half\|raw`, `attrsize\|half\|z`; 96 modules); per-problem EAP-IG edge scores on the calibration set (load with `attribution.load_scores(dir)`; success/failure circuits = `scoring.circuits(S, meta)`); CircuitLoRA's before/after circuits | `results/nb2_signal/step2.8_candidates/module_scores.csv`; Drive `big/scores/nb2_signal_calib_ig5/`; Drive `big/circuits/nb4/` |

NB4 test accuracy with **plain LoRA** (%, mean of seeds 0–2). Your "+ M" rows go next to these:

| Method | small | medium | large |
|---|---|---|---|
| ContrastLoRA (C) | 79.75 (layer 0) | **84.42** (layers 0, 13) | **85.08** (0, 11, 13, 14, 15) |
| AttrSize | 74.85 (layer 13) | 84.42 (same set as C) | 84.90 (0, 6, 11, 13, 15) |
| CircuitLoRA | 79.75 (same set as C) | 82.73 (layers 0, 4) | 83.93 (0, 3, 4, 5, 6) |
| Random | 71.33 | 79.97 | 82.40 |

References: untuned 23.0; LoRA rank 2 on all modules 78.38; LoRA rank 16 on all modules (12.6M parameters) 83.87; full fine-tuning 82.62. Rates used: 8e-4 at small and medium, 4e-4 at large.

## 3. Setup and workflow

**Access (once).**
1. Ethan shares the Drive folder `ContrastLoRA` with you as editor. In Drive, use *Add shortcut to Drive* → **My Drive**, and keep the name `ContrastLoRA`, so that Colab sees `/content/drive/MyDrive/ContrastLoRA` (the path the setup cell expects).
2. In Colab, choose **Runtime → Change runtime type**: an **80 GB GPU** (A100 80GB or H100), runtime version **"Latest" (Python 3.13)**. The setup cell refuses other Python versions and GPUs under 70 GiB. If Colab gives you a smaller card: *Disconnect and delete runtime*, then reconnect.
3. Colab **Secrets** (key icon): `HF_TOKEN` and `WANDB_API_KEY`, with notebook access on. Both must exist, because the setup cell reads both. **Never put keys in code, notebooks or the repo.**
4. W&B: team `ethantran-carnegie-mellon-university`, project `ContrastLoRA` (ask Ethan for an invite). The setup cell sets both.

**Workflow (one rule: you never edit code on Drive).**
- `sync.sh` is Ethan's tool. `./sync.sh push` copies the repo's `lib/` onto Drive's `code/lib/` **with `--delete`**, so anything edited on Drive is overwritten.
- Your notebook lives in your own folder on the shared Drive: `ContrastLoRA/martin/` (create it). Start it from the skeleton in §7. **During development, M's class lives in that notebook** (Cell 3) and is registered at runtime: `lora.UPDATE_METHODS["<name>"] = YourClass`. This needs no edit to `lib`.
- Shared code changes go through **git**. You edit your clone, push a branch to GitHub, and tell Ethan. Ethan merges and runs `sync.sh push`. Three code changes are expected:
  1. The `update` field in `lib/train.py` (§8.1). **Done (Ethan, 2026-11-30)**; it reaches Drive with Ethan's next `sync.sh push`.
  2. When M is final, its class goes into `lib/lora.py`'s `UPDATE_METHODS` (yours, via git).
  3. The RAFT harness option (yours, via git; §8.3).
- At the end, also commit your notebook to the repo as `Update_Placement/notebooks/martin_update.ipynb`. The NB1–NB6 builders don't generate it.

**Pitfalls that apply to you** (from `HANDOFF_2026-11-30.md` §6):
- **The run cache keys on the config.** A run whose `run_id` is already in the runs file is returned without training. Never change the config of a run that already exists. Give new variants a new name (a new `M` string). Don't reuse an M name after changing M's code, or the cache will hand back the old results.
- **Colab pandas** reductions can return a Python float, so `.round()` crashes. Use `round(float(x), n)`.
- **GitHub and Drive are separate.** Code reaches Drive only through Ethan's `sync.sh push`. Run `git fetch` before you start.
- Never write to `outputs/decisions.json` (`D.decide`) or to `runs_nb4.csv` / `runs.csv`. Only read them.

## 4. Rules

| Rule | Detail |
|---|---|
| **Budget matched, all parameters counted** | M's trainable-parameter count must equal the plain-LoRA count of the same set to within half a module. We read "half a module" as half the smallest Pythia module at rank 32, **65,536** (Ethan to confirm). **Every** trainable parameter of M counts (scales, gates, magnitude vectors, …), because `train.py` records `n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)`. Every one of them must sit **inside the placement's modules** (D71). No new parameters elsewhere in the model. Adjust M's rank (or its equivalent) to fit. Cell 4 of the skeleton checks this before any training |
| **Placements fixed** | Use only the frozen sets (§5). Don't re-select. Definition "differ" only |
| **Learning rate** | Try **3 rates** on **validation** with the C placement at **medium**, seeds 0 and 1 (6 runs). Keep the best mean. If several rates are within 0.5 points of it, take the one closest to 8e-4 (on a log scale, as in NB3). **If the chosen rate is above 8e-4**, also run plain LoRA at that rate and at 8e-4 on validation (2 seeds each). If plain is better at M's rate, rerun plain LoRA at that rate on the **medium** C and CircuitLoRA sets (3 seeds each) and use those in the medium comparisons; small and large keep NB4's plain runs, noted as a caveat (D71, D74). The skeleton does this. So "M beats LoRA" can't just mean "higher rate". Small budget = M's medium rate. Large = half of it (plain LoRA: 4e-4 vs 8e-4). No other search (D73) |
| **Seeds** | 0, 1, 2. These are NB4's seeds, so each M run pairs with the plain run of the same set and seed |
| **Names** | New method names (the skeleton uses `"<placement>+<M>"`) and `notebook="martin_update"`, so NB4's cached runs are never touched |
| **Files** | Your runs go to `outputs/runs_martin.csv` only, never `runs_nb4.csv` or `runs.csv`. Separate files keep parallel Colab sessions from overwriting each other's file on Drive (D72). Weights and predictions go to `big/checkpoints/martin/` |
| **Never tune on test** | Rates and any M design choices are decided on validation. Test is scored once per (set, seed) |

## 5. Exact run list (ROADMAP §0.4 E, Martin's rows)

**R1 result: module** (NB4 step 4.7, D75). Module-level ContrastLoRA beat module-level AttrSize at medium, +1.23 points (95% CI [+0.27, +2.22], all 3 seeds positive), and modules tied layers (−0.3), so medium and large use the **module** sets. At small, the C and AttrSize module sets are identical, so small keeps the layer sets (where C {0} vs AttrSize {13} is ContrastLoRA's +4.9 result) **and** adds the C-module set (D75). `R1_UNIT = "module"` is already set in the skeleton.

| Run | Set(s) (key in `SETS`) | Budget | Seeds | Scored on | # |
|---|---|---|---|---|---|
| C + M, rate search (3 rates) | `contrast/medium` = layers {0, 13} | medium | 0, 1 | validation | 6 |
| Plain LoRA at M's rate and at 8e-4 (only if M's rate is > 8e-4) | `contrast/medium` | medium | 0, 1 | validation | 4 |
| **C + M, AttrSize + M, CircuitLoRA + M** | `contrast_module/medium`, `attrsize_module/medium`; `circuitlora/medium` {0, 4} (CircuitLoRA always uses whole layers) | medium (first) | 0–2 | test | 9 |
| C + M (= CircuitLoRA + M, same set), AttrSize + M | `contrast/small` {0}; `attrsize/small` {13} | small | 0–2 | test | 6 |
| C-module + M, and its plain-LoRA counterpart (NB4 has none) | `contrast_module/small` (= AttrSize's module set at small) | small | 0–2 | test | 6 |
| C + M, AttrSize + M, CircuitLoRA + M | `contrast_module/large`, `attrsize_module/large`; `circuitlora/large` {0, 3, 4, 5, 6} | large | 0–2 | test | 9 |
| Plain LoRA at M's rate (only if plain was better there on validation, D74) | `contrast_module/medium`, `circuitlora/medium` | medium | 0–2 | test | 6 |
| *Optional:* Random + M | `random/medium/s{seed}` (NB4 paired random set *s* with seed *s*) | medium | 0–2 | test | 3 |

In total: 30 test runs (36 with the D74 reruns), plus 6–10 validation runs; about 1.5–2 GPU-hours. Every other plain-LoRA counterpart already exists: NB4 step `4.3_selected` (layer sets) or `4.7_modules` (module sets), same set and seed. The skeleton finds them by comparing placements.

## 6. Comparisons you report (fixed in advance)

At each budget, wherever the two arms are different sets or different update rules:

| Comparison | Question |
|---|---|
| **C + M − C** | Does M improve on plain LoRA on our placement? |
| **C + M − CircuitLoRA** | Does our placement + M beat CircuitLoRA's own placement (plain)? |
| CircuitLoRA + M − CircuitLoRA | Does M help on CircuitLoRA's placement too? |
| AttrSize + M − AttrSize | Does M help on AttrSize's placement? |
| C + M − AttrSize + M | Does the success/failure idea still matter under M? (Pythia only) |

For each one, report: the **mean difference over seeds**; a **95% paired-bootstrap CI** over the 2,000 test problems, pooled over seeds (one resample of problems shared by all seeds, 10,000 resamples; this is NB4's `paired_bootstrap`); and the **three per-seed differences**. One rule is primary on each task (C − CircuitLoRA). All of these are secondary, with no multiple-comparison correction, and the poster says so. Where two arms are the same set (e.g. medium C = AttrSize at the layer unit), the comparison is reported as "same set".

**Getting the plain counterparts' correctness.** `train.run` writes `<out_dir>/<run_id>_preds.csv` (`id, category, answer, pred, correct`) for every run. For NB4, `out_dir` is `big/checkpoints/nb4/` on Drive, and the run IDs are in `outputs/runs_nb4.csv` (a copy is in the repo at `results/runs_nb4.csv`). Find the NB4 row with step `4.3_selected` or `4.7_modules`, the same `budget` and `seed`, and the same `placement` (a JSON string), then read its `correct` column in test-ID order. Cell 8 of the skeleton does exactly this.

Matching on the placement rather than the method name matters. When two methods chose the same set, NB4 trained it only once, under the first method's name. Medium AttrSize (layers) is stored as `contrast`, and small CircuitLoRA as `contrast`.

## 7. Code skeleton (verified)

Also in the repo as `Update_Placement/notebooks/martin_skeleton.py`, identical to the code below. Each `# %%` block is one Colab cell. Copy it into a new notebook in `ContrastLoRA/martin/`. Lines marked `# <-` are yours to change.

```python
# Martin's update-method notebook, skeleton (HANDOFF_UPDATE_METHOD.md §7). One Colab cell per "# %%" block.
# Uses the `update` field in lib/train.py (handoff §8.1). Smoke-tested locally with plain LoRA standing in for M.

# %% Cell 1: setup. Paste NB4's first code cell here VERBATIM (open NB4_final_pythia.ipynb, copy cell 1).
# It mounts Drive, reads HF_TOKEN / WANDB_API_KEY from Colab secrets, pip-installs lib/requirements.txt, sets the
# W&B team and project, and defines ROOT, FULL, D (decisions.json: read it, never call D.decide) and the lib imports.

# %% Cell 2: config
import hashlib, json
import numpy as np, pandas as pd, torch, torch.nn as nn
from transformers import AutoModelForCausalLM
SMOKE = not FULL
M = "m_smoke"          # <- your update rule's name = its key in lora.UPDATE_METHODS
R1_UNIT = "module"     # R1's result (NB4 step 4.7, D75): module sets at medium and large; small runs both (handoff §5)
MODEL_ID = "EleutherAI/pythia-14m" if SMOKE else "EleutherAI/pythia-1.4b-deduped"
SEEDS = [0] if SMOKE else [0, 1, 2]                 # the NB4 seeds, so runs pair up
EPOCHS, BOOT_N, CI_LEVEL = (1 if SMOKE else 4), 10_000, 95
NB4 = f"{ROOT}/outputs/nb4_final"
RUNS_CSV = f"{ROOT}/outputs/runs_martin.csv"        # yours only: never runs_nb4.csv or runs.csv
CKPT_DIR, NB4_CKPT = f"{ROOT}/big/checkpoints/martin", f"{ROOT}/big/checkpoints/nb4"
DATA_TAG = hashlib.sha1(json.dumps(D["cells"], sort_keys=True).encode()).hexdigest()[:8]   # as NB4
split_csv = lambda s: f"{NB4}/smoke_data/{s}.csv" if SMOKE else f"{ROOT}/{D['split_sizes']['data_dir']}/{s}.csv"

# %% Cell 3: your update rule (stand-in: plain LoRA). Signature (linear, rank, alpha, dropout) -> nn.Module.
lora.UPDATE_METHODS[M] = lora.LoRALinear            # <- replace lora.LoRALinear with your class

# %% Cell 4: the frozen sets (never re-select) + budget check before any training
SETS = {k: v["placement"] for k, v in json.load(open(f"{NB4}/step4.2_freeze/sets.json")).items()}
CANDS = json.load(open(f"{ROOT}/{D['candidate_sets_path']}"))["sets"]
SETS["contrast_module/small"] = CANDS["contrast|differ|half|module|small"]["placement"]   # = AttrSize's module set at small
for b in ("medium", "large"):                        # R1's module sets (the keys NB4 step 4.7 trains)
    SETS[f"contrast_module/{b}"] = CANDS[f"contrast|differ|half|module|{b}"]["placement"]
    SETS[f"attrsize_module/{b}"] = CANDS[f"attrsize|half|module|{b}"]["placement"]
idx = models.module_index(MODEL_ID)
HALF_MODULE = min(m.cost(32) for m in idx.values()) // 2           # 65,536 on Pythia-1.4B
for k in [k for k in SETS if not k.startswith(("random", "mixed"))]:   # every set M may train (D71: all of M's params count)
    m = lora.apply(AutoModelForCausalLM.from_pretrained(MODEL_ID), SETS[k], method=M)
    target = sum(idx[n].cost(r) for n, r in SETS[k].items())
    got = lora.n_trainable(m)
    outside = [n for n, p in m.named_parameters() if p.requires_grad and not any(n.startswith(s + ".") for s in SETS[k])]
    print(f"{k}: M has {got:,} trainable vs plain LoRA {target:,}")
    assert abs(got - target) <= HALF_MODULE, "adjust M's rank so every trainable parameter fits the budget"
    assert not outside, f"M has trainable parameters outside the placement's modules: {outside[:3]}"

# %% Cell 5: one training run (cached by run_id in RUNS_CSV; logged to W&B)
def run_m(set_key, budget, seed, lr, split="test", update=M, step="M.test"):
    cfg = train.RunConfig(notebook="martin_update", step=step, method=f"{set_key.split('/')[0]}+{update}",
                          model_id=MODEL_ID, placement=SETS[set_key], lr=float(lr), lr_other=None, seed=seed,
                          budget=budget, train_csv=split_csv("train"), eval_csv=split_csv(split), eval_split=split,
                          epochs=EPOCHS, data_tag=DATA_TAG, tags=["pythia", update], update=update)
    return train.run(cfg, RUNS_CSV, CKPT_DIR)

# %% Cell 6: learning rate on VALIDATION (C placement, medium, seeds 0-1); small = medium rate, large = half (D73)
LR_GRID = [4e-4, 8e-4, 1.6e-3]                       # <- your 3 rates
val = pd.DataFrame([run_m("contrast/medium", "medium", s, lr, "validation", step="M.lr")
                    for lr in LR_GRID for s in SEEDS[:2]])
acc = val.groupby("lr")["acc"].mean()
LR_MED = float(min(acc[acc >= acc.max() - 0.5].index, key=lambda lr: abs(np.log(lr / 8e-4))))  # within 0.5: closest to 8e-4
PLAIN_HIGH = False                                   # D71/D74: is plain LoRA also better at M's (higher) rate?
if LR_MED > 8e-4:
    plain = {lr: np.mean([run_m("contrast/medium", "medium", s, lr, "validation", update="lora", step="M.lr")["acc"]
                          for s in SEEDS[:2]]) for lr in (8e-4, LR_MED)}
    PLAIN_HIGH = plain[LR_MED] > plain[8e-4]
    print(f"plain LoRA on validation: {plain}; plain reruns at {LR_MED} on medium: {PLAIN_HIGH}")
LR = {"small": LR_MED, "medium": LR_MED, "large": LR_MED / 2}
print(acc.round(2).to_dict(), "->", LR)

# %% Cell 7: test runs (handoff §5), medium first
MOD = R1_UNIT == "module"
C = {"small": "contrast/small", **{b: f"contrast_module/{b}" if MOD else f"contrast/{b}" for b in ("medium", "large")}}
A = {"small": "attrsize/small", **{b: f"attrsize_module/{b}" if MOD else f"attrsize/{b}" for b in ("medium", "large")}}
CL = {b: f"circuitlora/{b}" for b in C}
for b in ["medium", "small", "large"]:
    keys = {k: SETS[k] for k in (C[b], A[b], CL[b])}           # a set shared by two methods is trained once
    distinct = [k for i, k in enumerate(keys) if keys[k] not in list(keys.values())[:i]]
    for s in SEEDS:
        for k in distinct:
            run_m(k, b, s, LR[b])
if MOD:   # D75: small also runs the C-module set (= AttrSize's at small); NB4 has no plain run for it, so add one
    for s in SEEDS:
        run_m("contrast_module/small", "small", s, LR["small"])
        run_m("contrast_module/small", "small", s, 8e-4, update="lora", step="M.plain_test")   # NB4's small rate
if PLAIN_HIGH:                                       # D74: plain LoRA at M's rate on the medium C and CircuitLoRA sets
    for s in SEEDS:
        for k in dict.fromkeys([C["medium"], CL["medium"]]):
            run_m(k, "medium", s, LR_MED, update="lora", step="M.plain_test")

# %% Cell 8: comparisons fixed in advance; paired bootstrap copied verbatim from NB4 (helper cell §0.3)
def paired_bootstrap(a, b, n=None, seed=0, level=None):
    n, level = n or BOOT_N, level or CI_LEVEL
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (a - b).mean(0)
    rng = np.random.default_rng(seed)
    boots = np.concatenate([d[rng.integers(0, len(d), (min(1000, n - i), len(d)))].mean(1)
                            for i in range(0, n, 1000)]) * 100
    lo, hi = np.percentile(boots, [(100 - level) / 2, 100 - (100 - level) / 2])
    return {"diff": float(100 * d.mean()), "ci_low": float(lo), "ci_high": float(hi), "ci_level": level,
            "per_seed_diff": [float(100 * (x.mean() - y.mean())) for x, y in zip(a, b)]}

nb4, mine = train.read_runs(f"{ROOT}/outputs/runs_nb4.csv"), train.read_runs(RUNS_CSV)
plain_hi = mine[(mine["update"] == "lora") & (mine.step == "M.plain_test")]   # D74 reruns (empty unless PLAIN_HIGH)
mine = mine[mine["update"] == M]                     # only this version of M
TEST_IDS = train.read_problems(split_csv("test")).query("split == 'test'")["id"].astype(str).tolist()

def correct(set_key, kind, budget, seed):
    """0/1 per test problem of the run with this exact set, budget and seed: yours (kind "M") or plain LoRA
    (NB4's, or your D74 reruns at M's rate on medium when PLAIN_HIGH)."""
    if kind == "M":
        runs, steps, ckpt = mine, ["M.test"], CKPT_DIR
    elif (PLAIN_HIGH and budget == "medium" and set_key in (C["medium"], CL["medium"])) or set_key == "contrast_module/small":
        # your own plain runs: D74 reruns at M's rate (medium C and CircuitLoRA only), D75 small module set
        runs, steps, ckpt = plain_hi, ["M.plain_test"], CKPT_DIR
    else:
        runs, steps, ckpt = nb4, ["4.3_selected", "4.7_modules"], NB4_CKPT
    r = runs[runs.step.isin(steps) & (runs.budget == budget) & (runs.seed == seed)
             & runs.placement.map(lambda p: isinstance(p, str) and json.loads(p) == SETS[set_key])]
    assert len(r), f"no {kind} run for {set_key} {budget} seed {seed}"
    p = pd.read_csv(f"{ckpt}/{r.iloc[0]['run_id']}_preds.csv", dtype={"id": str}).set_index("id")
    return p.loc[TEST_IDS, "correct"].astype(str).str.lower().isin(["true", "1"]).to_numpy(float)

RESULTS = {}
for b in ["medium", "small", "large"]:
    for name, x, y in [("C+M - C", (C[b], "M"), (C[b], "plain")), ("C+M - CircuitLoRA", (C[b], "M"), (CL[b], "plain")),
                       ("CircuitLoRA+M - CircuitLoRA", (CL[b], "M"), (CL[b], "plain")),
                       ("AttrSize+M - AttrSize", (A[b], "M"), (A[b], "plain")), ("C+M - AttrSize+M", (C[b], "M"), (A[b], "M"))]:
        same = x[1] == y[1] and SETS[x[0]] == SETS[y[0]]
        RESULTS[f"{name} @ {b}"] = "same set" if same else paired_bootstrap(
            [correct(*x, b, s) for s in SEEDS], [correct(*y, b, s) for s in SEEDS])
if MOD:   # D75: the module set at small
    RESULTS["C-module+M - C-module @ small"] = paired_bootstrap(
        [correct("contrast_module/small", "M", "small", s) for s in SEEDS],
        [correct("contrast_module/small", "plain", "small", s) for s in SEEDS])
for k, v in RESULTS.items():
    print(k, v if isinstance(v, str) else f"{v['diff']:+.2f} [{v['ci_low']:+.2f}, {v['ci_high']:+.2f}] "
          f"per seed {[round(z, 2) for z in v['per_seed_diff']]}")
os.makedirs(f"{ROOT}/outputs/martin_update", exist_ok=True)
json.dump(RESULTS, open(f"{ROOT}/outputs/martin_update/comparisons.json", "w"), indent=1)
```

Notes:
- For the optional Random + M runs, add `run_m(f"random/medium/s{s}", "medium", s, LR["medium"])` for each seed `s`.
- Comparing `"random"` keys in `correct()` works the same way.
- To try a second version of M, give it a new name (`M = "mname_v2"`). Its runs then sit beside the first version's runs in `runs_martin.csv`, and Cell 8 compares only the current one.

**How it was verified (2026-11-30, locally, CPU).**
1. NB4 was run in smoke mode (pythia-14m, tiny data) against a scratch copy of `_local_run`, as `HANDOFF_2026-11-30.md` §3 describes. Its `decisions.json` was patched to unit = layer and rates 8e-4 / 8e-4 / 4e-4.
2. The skeleton was then run top to bottom after NB4's real setup cell, against that scratch copy, with the §8.1 patch applied to a copy of `lib`. The stand-in M was plain `LoRALinear`, registered under a new name.
3. Result: the budget check passed. The rate search ran (3 runs), and the test runs ran for both R1 branches. All 5 comparisons were produced at each budget, and the sets that coincide were reported as "same set".
4. Because the stand-in is plain LoRA, every M run reproduced its NB4 counterpart exactly: identical predictions and training loss, but a different `run_id`. This shows that the pairing is right and that NB4's cache was not touched.
5. The branch "rate above 8e-4 → plain LoRA at that rate" was also exercised.
6. The smoke model scores 0%, so the numbers themselves mean nothing; only the plumbing was tested.

## 8. Adding M

### 8.1 Prerequisite: `train.py` passes the update rule (applied 2026-11-30)
`RunConfig.method` is only a **label** (`"contrast"`, `"attrsize"`, …). `train.run` used to call `lora.apply(model, cfg.placement)` with no `method=`, so every run would have used plain LoRA no matter what you registered. The fix (now in `lib/train.py`) adds a field that is left out of `run_id` when it equals `"lora"`, so every existing run keeps its ID:

```python
# lib/train.py, RunConfig (after `tags`):
    update: str = "lora"    # key of lora.UPDATE_METHODS; "lora" is left out of run_id, so earlier runs keep their IDs
# RunConfig.run_id, after d.pop("tags"):
        if d["update"] == "lora":
            d.pop("update")
# run():
    model = lora.apply(model, cfg.placement, method=cfg.update).to(dev)
```
This patch was checked on a scratch copy of `lib`:
- all 49 run IDs in `runs_nb4.csv` are reproduced unchanged;
- a run with `update != "lora"` gets a new ID;
- `tests/test_train.py` passes (22 passed).

### 8.2 The `UPDATE_METHODS` contract
`lora.apply(model, placement, alpha_ratio=2.0, dropout=0.0, method)` first freezes **every** model parameter. Then, for each `module_name: rank` in the placement (all ranks are 32 here), it replaces that `nn.Linear` with `UPDATE_METHODS[method](linear, rank, alpha, dropout)`, where alpha = 2 × rank.

Your class must:
- **Take `(linear, rank, alpha, dropout)`** and return an `nn.Module` whose `forward(x)` has the same input and output shapes as `linear`.
- **Keep `linear` frozen**, stored as an attribute. Don't re-enable its gradients.
- **Hold every trainable tensor as an `nn.Parameter` attribute** of the wrapper:
  - These are exactly what gets counted (`n_params`), what the optimizer trains (one param group at `lr`), and what is saved to `<run_id>.pt`.
  - Buffers and frozen copies are not counted. Anything trainable must be a Parameter, or the budget is wrong.
- **Fit the budget** with all its parameters. Cell 4 asserts this. If M adds parameters, lower the rank it uses internally. You may ignore the `rank` you are passed and derive your own.
- **Work in fp32 on Pythia.** `train.py` loads the model in fp32, applies M on the CPU, then moves it to the GPU and trains with fp16 autocast. On RAFT, see §8.3.

Minimal example (illustration only; LoRA plus a trainable gain per output channel):

```python
class GatedLoRALinear(lora.LoRALinear):
    """Plain LoRA + a trainable per-output-channel gate: d_out extra parameters per module."""
    def __init__(self, linear, r, alpha, dropout):
        super().__init__(linear, r, alpha, dropout)
        self.gate = nn.Parameter(torch.ones(linear.out_features))
    def forward(self, x):
        delta = self.dropout(x) @ self.lora_A.t() @ self.lora_B.t() * self.scaling
        return self.original_linear(x) + self.gate * delta

lora.UPDATE_METHODS["gated"] = GatedLoRALinear   # Cell 3; later, the same line in lib/lora.py
```
Budget arithmetic for this example on Pythia-1.4B (tolerance ±65,536):

| Budget | Gate parameters added at rank 32 | Result |
|---|---|---|
| small | +18,432 | passes |
| medium | +36,864 | passes |
| large | +92,160 | fails |

At large, rank 31 everywhere misses on the other side (−71,680), so you would have to lower the rank on only some modules. Run Cell 4 before training anything.

Other notes:
- `lora.merge` and NB4's `load_run_model` only know `LoRALinear`. To reload an M run, call `lora.apply(..., method=M)` and then `load_state_dict(torch.load(f"{CKPT_DIR}/{run_id}.pt"), strict=False)`.
- Only if you ever use the mixed-rank `lr_other`: `train.param_groups` maps each parameter to its module as `name.rsplit(".", 1)[0]`, so the parameters must be direct attributes of the wrapper. This isn't needed for your runs.

### 8.3 Delivering M to the RAFT harness (by Dec 1 noon)
`RAFT/raft_circuitlora_train_eval.py` does not import `lib`. In `main()` (around lines 205–216), it builds `LoraConfig(r=manifest rank, lora_alpha=manifest alpha, lora_dropout=0.05, target_modules=modules, rank_pattern=..., alpha_pattern=...)`, calls `get_peft_model`, and checks `trainable_parameters` against the manifest's `expected_trainable_parameters` (default tolerance 20%).

**Jaden fixes the harness bug first:** `rank_pattern=... or None` → `or {}` (and the same for `alpha_pattern`, lines 209–210). Without it, `get_peft_model` crashes on every manifest with peft 0.17.1. Build on top of his fix.

Suggested change (keep it small):
1. Add `p.add_argument("--update-method", default="lora")` (`lora` = today's peft path, unchanged).
2. If M is not `lora`:
   - Skip `LoraConfig` / `get_peft_model`.
   - Freeze all parameters, then for each name in `modules` replace the `nn.Linear` with your class `(linear, rank, alpha, dropout)`, using the manifest's rank, alpha (64 at rank 32: the same 2× ratio as Pythia) and dropout (0.05 on RAFT, versus 0 on Pythia).
   - Call `model.enable_input_require_grads()` (gradient checkpointing is on).
   - Put the class in the harness file itself. The harness is self-contained, and its folder layout on Drive (`code/RAFT`, `code/lib`) differs from the repo's. Keep it identical to the `lib/lora.py` version and say so in a comment.
   - If M is a ready-made peft option (e.g. `use_dora=True`), it can instead be one extra `LoraConfig` keyword. Then confirm that it matches what you ran on Pythia.
3. **dtype and device:**
   - Llama loads in **bf16** with `device_map="auto"`, so create M's parameters on `linear.weight.device`, **in fp32**: peft keeps plain LoRA's adapter weights in fp32 on a bf16 model (`autocast_adapter_dtype=True`), so M must too, or C+M − C would mix the update rule with a precision change.
   - Evaluation (`generate`) runs outside the Trainer's autocast, so `forward` must cast: compute in the parameters' dtype and return in `x.dtype`.
4. **Harness calls that assume peft:** `model.print_trainable_parameters()` (line ~217) exists only on a peft model; guard it on your path, and count trainable parameters after your module replacement.
   **Saving:** `model.save_pretrained(adapter)` would save the whole 7B model on the custom path. Save `{n: p for n, p in model.named_parameters() if p.requires_grad}` with `torch.save` instead.
5. **Budget:**
   - Every RAFT row is 4,194,304 parameters on q_proj/v_proj (16 modules at rank 32 = 262,144 each).
   - Print `trainable_parameters` and check it against the manifest **within half a module** yourself. The harness's 20% tolerance is far too loose.
   - Record `n_params` in `run_config_and_provenance.json` (it already records `trainable_parameters`).
6. **M's learning rate on RAFT** = the RAFT placement rate (from Jaden's 2e-4 / 4e-4 / 8e-4 sweep on the CircuitLoRA manifest) × (M's Pythia medium rate / 8e-4) (D71).
7. **Smoke test:**
   - Run one manifest end to end (`RAFT/configs/circuitlora_manifest.json`) for a few steps on the 25-question pilot set, never on test questions.
   - Then hand Jaden the exact command line.
   - Jaden runs C + M (NB6's `manifest_contrastlora.json`) and CircuitLoRA + M (your `circuitlora_manifest.json`), seed 423. Standard LoRA + M is optional.

## 9. Where results go, and who merges

| What | Where |
|---|---|
| One row per Pythia run (config, `n_params`, `train_loss`, `acc` and `acc_<category>` per category, `minutes`, `gpu`, `update`) | Drive `outputs/runs_martin.csv` |
| Weights and per-problem predictions | Drive `big/checkpoints/martin/<run_id>.pt`, `<run_id>_preds.csv` |
| Comparisons (§6) | Drive `outputs/martin_update/comparisons.json` |
| W&B (Pythia, automatic from `train.run`) | group `martin_update`, run name `martin-<step>-<placement>+<M>-<budget>-s<seed>` |
| W&B (RAFT) | `raft/{model}/{placement}/{update}/s{seed}`, rows in `RAFT/results/raft/runs_raft.csv` (Jaden logs them) |

Ethan's `sync.sh pull` copies every csv and json under Drive `outputs/` into the repo's `results/`, so nothing needs to be sent by hand. **Ethan merges the poster table on Dec 1 night.** Before that, tell him:
- M's name and a two-line description;
- the chosen rates (and the plain-LoRA check, if it ran);
- anything that deviated from this document.

## 10. Contacts and changes
- **Ethan** decides design questions (sets, budgets, rates, what counts as a parameter, what goes on the poster). Ask him whenever this document or ROADMAP §0.4 A is unclear. Don't guess.
- **Jaden** owns the RAFT harness and every RAFT run. Coordinate the harness option with him.
- **Changing the protocol:** propose the change to Ethan and wait. If he agrees, he updates `ROADMAP.md` and adds an entry to `DESIGN_LOG.md` (D-number). Don't drift from the protocol silently in code.

Further reading: `ROADMAP.md` §0 (especially §0.4 top, A, D, E; §0.5 "Martin"; §0.6), `DESIGN_LOG.md` D70–D73.
