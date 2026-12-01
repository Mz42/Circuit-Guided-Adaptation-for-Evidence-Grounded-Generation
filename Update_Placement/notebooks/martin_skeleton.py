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
