"""Builds NB4_final_pythia.ipynb, NB5_llama.ipynb and NB6_raft_select.ipynb (ROADMAP §7-9).

Edit this file and re-run it (`python notebooks/_build_nb4_6.py`); never hand-edit the notebooks.
Cells are plain strings; nothing here imports lib.
"""

import os
from textwrap import dedent

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))


def md(s):
    return nbf.v4.new_markdown_cell(dedent(s).strip())


def code(s):
    return nbf.v4.new_code_cell(dedent(s).strip())


def write(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}, "accelerator": "GPU",
                   "colab": {"gpuType": "A100", "machine_shape": "hm"}}
    nbf.write(nb, os.path.join(HERE, name))
    print("wrote", name, len(cells), "cells")


# ------------------------------------------------------------------ shared cells

SETUP = r'''
# §0 Setup: ROADMAP §2.5 "First cell" on Colab. Locally (smoke test): repo paths, no Drive/pip/secrets, W&B off.
import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules
REMOTE_ROOT = os.environ.get('CONTRASTLORA_ROOT')   # any other GPU host (RunPod, Vast, Lambda, ...): folder holding code/ and outputs/ (set by remote_setup.sh)
FULL = IN_COLAB or bool(REMOTE_ROOT)                # full-size runs; otherwise a local smoke test
if FULL:
    assert sys.version_info[:2] == (3, 13), f'Python {sys.version.split()[0]}; the pins (numpy==2.5.5) need 3.13 (Colab: Runtime version Latest; elsewhere: remote_setup.sh kernel)'
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')   # less fragmentation (Llama EAP-IG, R2); before the first torch import
    import torch
    _gpu = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    print('GPU:', _gpu.name if _gpu else None, f'{_gpu.total_memory / 2**30:.0f} GiB' if _gpu else '')
    assert _gpu and _gpu.total_memory > 70 * 2**30, ('need an 80GB GPU (A100 80GB or H100); the host may have '
        'given a smaller one (Colab: Runtime -> Disconnect and delete runtime, then reconnect)')
    if IN_COLAB:
        from google.colab import drive, userdata; drive.mount('/content/drive')
        ROOT = '/content/drive/MyDrive/ContrastLoRA'
        os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
        os.environ['WANDB_API_KEY'] = userdata.get('WANDB_API_KEY')   # wandb reads it; no login prompt
        os.environ['HF_HOME'] = '/content/hf_cache'     # local disk, not Drive (quota, slow FUSE)
    else:
        ROOT = REMOTE_ROOT
        for _k in ('HF_TOKEN', 'WANDB_API_KEY'):        # from the host's environment variables, else typed once (never stored)
            if not os.environ.get(_k):
                import getpass; os.environ[_k] = getpass.getpass(f'{_k}: ')
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", f"{ROOT}/code/lib/requirements.txt"], check=True)
    sys.path.insert(0, f'{ROOT}/code')
    from lib import colab; colab.ensure_versions_or_restart({"numpy": "2.5.5", "pandas": "3.0.6"})   # restarts once if pip changed them
    import torch
    ALLOW_TF32 = False   # fp32 kept exact; set True to speed attribution (changes scores slightly; log in DESIGN_LOG)
    torch.backends.cuda.matmul.allow_tf32 = ALLOW_TF32
    os.environ['WANDB_ENTITY'] = 'ethantran-carnegie-mellon-university'   # team workspace
    os.environ['WANDB_PROJECT'] = 'ContrastLoRA'
else:
    _here = os.path.abspath('.')
    UP = _here if os.path.isdir(os.path.join(_here, 'lib')) else os.path.dirname(_here)   # <repo>/Update_Placement
    ROOT = os.environ.get('CONTRASTLORA_LOCAL_ROOT', os.path.join(UP, '_local_run'))
    sys.path.insert(0, UP)
    os.environ['WANDB_MODE'] = 'disabled'
    os.environ.setdefault('WANDB_PROJECT', 'ContrastLoRA')
from lib import decisions, data, models, budget, select, evaluate, lora, train, attribution, scoring
D = decisions.load(f'{ROOT}/outputs/decisions.json')
'''

HELPERS = r'''
# §0.3 Helpers shared by the steps below (notebook-local glue; all heavy logic is in lib/).
from transformers import AutoModelForCausalLM, AutoTokenizer

DEV = "cuda" if torch.cuda.is_available() else "cpu"
for _d in (OUT, CKPT_DIR, PRED_DIR, CIRCUIT_DIR):
    os.makedirs(_d, exist_ok=True)

def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def sdir(step, slug):
    """Output folder of one step: outputs/<nb>/step<x.y>_<slug>/ (ROADMAP §2.5)."""
    d = f"{OUT}/step{step}_{slug}"
    os.makedirs(d, exist_ok=True)
    return d

def set_id(placement):
    """Short stable ID of a module set (its {module: rank} placement)."""
    return hashlib.sha1(json.dumps(sorted(placement.items())).encode()).hexdigest()[:8]

def layers_of(placement):
    idx = models.module_index(MODEL_ID)
    return sorted({idx[n].layer for n in placement})

def placement_of(row):
    """Placement of a runs.csv row (JSON string; NaN/'null' = full fine-tuning)."""
    p = row.get("placement")
    return json.loads(p) if isinstance(p, str) and p != "null" else None

def _jsonable(df):
    return df.map(lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v)

def log_step(step, slug, tables=None, figs=None, summary=None):
    """One W&B run for a step without training (ROADMAP §2.4): its tables, figures and summary."""
    run = train.wb_init(group=NB_DIR, job_type=f"step{step}_{slug}", name=f"{NB}-{step}-{slug}", tags=[FAMILY, slug],
                     config={"model_id": MODEL_ID, "smoke": SMOKE}, reinit="finish_previous")
    for k, df in (tables or {}).items():
        run.log({k: wandb.Table(dataframe=_jsonable(df.reset_index(drop=True)))})
    for k, path in (figs or {}).items():
        run.log({k: wandb.Image(path)})
    if summary:
        run.summary.update(summary)
    run.finish()

def tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok

def run_cfg(step, method, placement, lr, seed, budget_name, lr_other=None, eval_csv=None, eval_split=None):
    """One training run through lib.train.run (cached in runs.csv, logged to W&B). DATA_TAG (hash of the cell map
    trained on) is part of the run ID, so changed categories never reuse cached runs."""
    cfg = train.RunConfig(notebook=NB_DIR, step=step, method=method, model_id=MODEL_ID, placement=placement,
                          lr=float(lr), lr_other=None if lr_other is None else float(lr_other), seed=int(seed),
                          budget=budget_name, train_csv=TRAIN_CSV, eval_csv=eval_csv or TEST_CSV,
                          eval_split=eval_split or "test", epochs=EPOCHS, data_tag=DATA_TAG, tags=[FAMILY])
    return train.run(cfg, RUNS_CSV, CKPT_DIR)

def load_run_model(row, merge=False):
    """Base model + the LoRA weights lib.train.run saved for this run (<CKPT_DIR>/<run_id>.pt)."""
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    lora.apply(model, placement_of(row))
    state = torch.load(f"{CKPT_DIR}/{row['run_id']}.pt", map_location="cpu")
    res = model.load_state_dict(state, strict=False)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert not res.unexpected_keys and set(state) == trainable, "saved LoRA weights do not match the placement"
    return lora.merge(model) if merge else model

def correctness(row, df):
    """Per-problem 0/1 correctness of a finished run on `df`, aligned to df's rows, from the predictions
    lib.train.run saves (<CKPT_DIR>/<run_id>_preds.csv); None if that file is missing."""
    path = f"{CKPT_DIR}/{row['run_id']}_preds.csv"
    if not os.path.exists(path):
        print(f"warning: no predictions for run {row['run_id']}")
        return None
    p = pd.read_csv(path, dtype={"id": str}).set_index("id")
    return p.loc[list(df["id"]), "correct"].astype(str).str.lower().isin(["true", "1"]).to_numpy(float)

def untuned(df, name):
    """Accuracy and per-problem correctness of the untuned model on `df` (cached)."""
    path = f"{PRED_DIR}/untuned_{name}.json"
    if not os.path.exists(path):
        tok = tokenizer()
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to(DEV)
        preds = evaluate.predict(model, tok, list(df["prompt"]), evaluate.max_new_tokens_for(tok, df))
        json.dump({"ids": list(df["id"]), "preds": preds, "acc": evaluate.accuracy(df, preds),
                   "total_params": sum(p.numel() for p in model.parameters())}, open(path, "w"))
        del model
        free()
    d = json.load(open(path))
    assert d["ids"] == list(df["id"]), f"{path} was made for other problems; delete it to recompute"
    c = np.array([evaluate.parse_number(p) == int(a) for p, a in zip(d["preds"], df["answer"])], dtype=float)
    return d, c

def paired_bootstrap(a, b, n=None, seed=0, level=None):
    """a, b: [n_seeds, n_problems] 0/1 correctness, paired by seed and problem. Resamples test problems
    (one draw shared by all seeds), so the CI covers test-set noise only, pooled over seeds (ROADMAP 4.6)."""
    n, level = n or BOOT_N, level or CI_LEVEL
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (a - b).mean(0)
    rng = np.random.default_rng(seed)
    boots = np.concatenate([d[rng.integers(0, len(d), (min(1000, n - i), len(d)))].mean(1)
                            for i in range(0, n, 1000)]) * 100
    lo, hi = np.percentile(boots, [(100 - level) / 2, 100 - (100 - level) / 2])
    return {"diff": float(100 * d.mean()), "ci_low": float(lo), "ci_high": float(hi), "ci_level": level,
            "per_seed_diff": [float(100 * (x.mean() - y.mean())) for x, y in zip(a, b)]}

def compare(runs, m1, m2, budget_name, step, df):
    """m1 minus m2 at one budget: pooled-over-seeds difference with a paired bootstrap CI + per-seed differences."""
    A, B, seeds = [], [], []
    for s in sorted(set(runs["seed"])):
        r1 = runs[(runs.step == step) & (runs.method == m1) & (runs.budget == budget_name) & (runs.seed == s)]
        r2 = runs[(runs.step == step) & (runs.method == m2) & (runs.budget == budget_name) & (runs.seed == s)]
        if len(r1) and len(r2):
            c1, c2 = correctness(r1.iloc[0].to_dict(), df), correctness(r2.iloc[0].to_dict(), df)
            if c1 is not None and c2 is not None:
                A.append(c1); B.append(c2); seeds.append(int(s))
    if not A:
        return None
    return {"a": m1, "b": m2, "budget": budget_name, "seeds": seeds} | paired_bootstrap(A, B)

def summarize(runs):
    """Mean +- std over seeds per (step, method, budget), with parameter counts."""
    t = runs.groupby(["step", "method", "budget"], dropna=False).agg(
        acc_mean=("acc", "mean"), acc_std=("acc", "std"), n_params=("n_params", "mean"),
        n_seeds=("seed", "nunique")).reset_index()
    return t.round({"acc_mean": 2, "acc_std": 2})

def per_category(runs):
    cols = [c for c in runs.columns if c.startswith("acc_")]
    return runs.groupby(["step", "method", "budget"], dropna=False)[cols].mean().round(2).reset_index()
'''


RELEASE_CELL = r'''
# Release the GPU so billing stops when Run all finishes (e.g. overnight). Set False to keep the session.
RELEASE_GPU_AT_END = True
if IN_COLAB and RELEASE_GPU_AT_END:
    drive.flush_and_unmount()
    from google.colab import runtime
    runtime.unassign()
elif FULL and RELEASE_GPU_AT_END and os.environ.get('CONTRASTLORA_STOP_CMD'):   # other hosts: e.g. 'runpodctl stop pod $RUNPOD_POD_ID'
    print('stopping the machine:', os.environ['CONTRASTLORA_STOP_CMD'], flush=True)
    subprocess.run(os.environ['CONTRASTLORA_STOP_CMD'], shell=True)
'''


def summary_cells(nb, keys_files):
    return [
        md("""
        ## Decisions and summary
        Every decision this notebook recorded (with its evidence), then `decisions.json` and the key outputs
        are uploaded to W&B as a versioned artifact (ROADMAP §2.4)."""),
        code(f'''
        mine = [e for e in D.get("_log", []) if e["nb"] == NB]
        for e in mine:
            print(f"{{e['date']}}  {{e['key']}} = {{json.dumps(e['value'], default=str)[:300]}}\\n    evidence: {{e['evidence'][:400]}}")
        run = train.wb_init(group=NB_DIR, job_type="summary", name=f"{{NB}}-summary", tags=[FAMILY], reinit="finish_previous")
        art = wandb.Artifact(f"{{NB}}-outputs", type="results")
        for p in [f"{{ROOT}}/outputs/decisions.json"] + {keys_files}:
            if os.path.exists(p):   # name keeps the step folder: steps 4.7 and 4.8 both write summary.csv
                art.add_file(p, name=os.path.relpath(p, OUT) if p.startswith(OUT) else os.path.basename(p))
        run.log_artifact(art)
        run.finish()
        print("uploaded", NB, "artifact")'''),
        code(RELEASE_CELL),
    ]


# ================================================================== NB4

NB4 = [
    md("""
    # Notebook 4: Main evaluation 1, ContrastLoRA vs CircuitLoRA on Pythia
    *ROADMAP §7.* On the **test** set, with 3 seeds and the same budget for every method, how does ContrastLoRA
    compare with CircuitLoRA, AttrSize and Random, and where does placement matter most? CircuitLoRA is run exactly
    as its authors designed it (its own recipe and unit, whole layers); if Notebook 3 chose modules for ContrastLoRA
    the comparison is "each method at its own granularity". Every run trains on **train** and is scored once on
    **test**; step 4.1 also uses **calibration**. Run all: finished runs are skipped (runs.csv), so a disconnect
    only costs the run in progress."""),
    code(SETUP),
    code(r'''
    # §0.1 Config: every number from ROADMAP §7 (or §1) as a named constant. SMOKE (local) shrinks everything.
    import gc, hashlib, json, time
    import numpy as np, pandas as pd, torch, wandb
    import matplotlib.pyplot as plt
    SMOKE = not FULL                                  # local wiring test: pythia-14m, tiny sets, 1 epoch, 1 seed
    NB, NB_DIR, FAMILY = "nb4", "nb4_final", "pythia"     # §2.4 W&B group; §2.5 outputs subfolder
    MODEL_ID = "EleutherAI/pythia-14m" if SMOKE else "EleutherAI/pythia-1.4b-deduped"   # §1 stage 1
    RANK = 32                                             # §1: rank 32 at every chosen location
    BUDGETS = models.budgets(MODEL_ID, RANK)              # §1: 1 / 2 / 5 layers' worth (Pythia ~1.05M/2.10M/5.24M)
    BUDGET_ORDER = ["medium", "small", "large"]           # step 4.3: medium first, then small and large
    SEEDS = [0] if SMOKE else [0, 1, 2]                   # steps 4.3-4.5: 3 seeds
    EPOCHS = 1 if SMOKE else 4                            # plan contract 1.6 default (CircuitLoRA's 4 epochs)
    # step 4.1: CircuitLoRA's own recipe
    CL_FT_RANK = 2                                        # step 4.1: rank-2 LoRA fine-tune on train ("after" model)
    CL_FT_LR = 3e-4                                       # step 4.1: replication's LoRA rate (CircuitLoRA App. A)
    CL_FT_SEED = 42                                       # step 4.1: replication's seed for the "after" model
    CL_CALIB_N = 40 if SMOKE else 1000                    # step 4.1: category-balanced ~1,000 calibration problems
    CL_LAYERS = {"small": 1, "medium": 2, "large": 5}     # step 4.1: top 1 / 2 / 5 whole layers per budget
    # step 4.3
    METHODS_43 = ["contrast", "attrsize", "circuitlora", "random"]   # step 4.3 methods
    RANDOM_SEED_BASE = 4300                               # step 4.3: Random draws a new placement per seed (base + seed)
    # step 4.4: CircuitLoRA's own (mixed-rank) setup
    MIXED_TOP_LAYERS = 5                                  # step 4.4: top 5 layers at high rank
    MIXED_R_HIGH, MIXED_R_LOW = 32, 8                     # step 4.4: rank 32 on chosen layers, rank 8 elsewhere
    MIXED_LR_HIGH, MIXED_LR_LOW = 4e-4, 3e-4              # step 4.4: replication's (CircuitLoRA's) rates
    RANDOM_LAYER_SEED_BASE = 4400                         # step 4.4: 5 random layers, new per seed
    RANDOM_MODULE_SEED_BASE = 4800                        # step 4.8: Random-module draws a new module set per seed (base + seed)
    # step 4.5: reference rows
    REF_LORA_RANKS = [2, 16]                              # step 4.5: ordinary LoRA on all modules
    REF_LORA_LR = 3e-4                                    # step 4.5
    FULL_FT_LR = 5e-6                                     # step 4.5 (CircuitLoRA paper: 4e-6 to 8e-6)
    # step 4.6
    HEADLINE_BUDGET = "medium"                            # step 4.6: headline fixed in advance
    BOOT_N = 200 if SMOKE else 10_000                     # step 4.6: bootstrap resamples of test problems
    CI_LEVEL = 95                                         # step 4.6: 95% CI
    SMOKE_N = {"train": 64, "validation": 32, "test": 48} # SMOKE only: problems kept per split

    OUT = f"{ROOT}/outputs/{NB_DIR}"
    RUNS_CSV = f"{ROOT}/outputs/runs_{NB}.csv"                # this notebook's runs only
    CKPT_DIR = f"{ROOT}/big/checkpoints/{NB}"             # LoRA weights (lib.train.run) stay on Drive only
    CIRCUIT_DIR = f"{ROOT}/big/circuits/{NB}"
    PRED_DIR = f"{OUT}/predictions"                       # untuned-model predictions (step 4.5)
    print("SMOKE" if SMOKE else "FULL", MODEL_ID, BUDGETS)
    '''),
    code(r'''
    # §0.2 Prerequisites: decisions from Notebooks 1-3, the frozen recipe, the data sets.
    D.require("cells", "split_sizes", "calib_size", "ig_steps", "use_null", "signal_ok", "candidate_sets_path",
              "lr_per_budget", "flagged_categories", "placement_matters", "unit", "definition",
              "definition_runner_up", "mapping", "frozen_recipe")
    UNIT, DEFINITION, MAPPING = D["unit"], D["definition"], D["mapping"]
    LR_PER_BUDGET = {b: float(v) for b, v in D["lr_per_budget"].items()}
    DATA_TAG = hashlib.sha1(json.dumps(D["cells"], sort_keys=True).encode()).hexdigest()[:8]   # in every run ID
    _abs =lambda p: p if os.path.isabs(p) else os.path.join(ROOT, p)   # NB1-NB3 store paths relative to ROOT
    _flag = lambda v, k: bool(v[k]) if isinstance(v, dict) else bool(v)
    CANDS = json.load(open(_abs(D["candidate_sets_path"])))
    DATA_DIR = _abs(D["split_sizes"].get("data_dir", "outputs/data/pythia"))
    print("frozen recipe (NB3):", json.dumps(D["frozen_recipe"], indent=1, default=str))
    if D["frozen_recipe"].get("negative_test"):
        print("NOTE: NB3 found AttrSize beats every definition: this notebook runs as a negative test (ROADMAP 3.3).")
    if not _flag(D["signal_ok"], "ok"):
        print("NOTE: NB2 found no real signal: this notebook runs as an honest negative test (ROADMAP 2.7).")
    if not _flag(D["placement_matters"], "matters"):
        print("NOTE: NB3 found placement does not matter at medium: the claim narrows to the budget sweep (ROADMAP 3.2).")
    if D["flagged_categories"]:
        print("NOTE: categories flagged >90% validation accuracy in NB3:", D["flagged_categories"])

    def _split_csv(split):
        """Path of a data set; in SMOKE a small category-balanced copy."""
        if not SMOKE:
            return f"{DATA_DIR}/{split}.csv"
        df = data.load_set(DATA_DIR, split)
        df = df.groupby("category", group_keys=False).head(max(1, SMOKE_N[split] // df["category"].nunique()))
        os.makedirs(f"{OUT}/smoke_data", exist_ok=True)
        df.to_csv(f"{OUT}/smoke_data/{split}.csv", index=False)
        return f"{OUT}/smoke_data/{split}.csv"

    TRAIN_CSV, VAL_CSV, TEST_CSV = _split_csv("train"), _split_csv("validation"), _split_csv("test")
    TEST_DF = train.read_problems(TEST_CSV).query("split == 'test'").reset_index(drop=True)
    CALIB_DF = data.load_set(DATA_DIR, "calibration")
    print(f"train {len(train.read_problems(TRAIN_CSV))}, test {len(TEST_DF)}, calibration {len(CALIB_DF)}")
    '''),
    code(HELPERS),

    md("""
    ## Step 4.1: CircuitLoRA's own choice on our data
    CircuitLoRA's recipe, unchanged: (1) fine-tune LoRA at rank 2 on **train** (its "after" model); (2) find circuits
    before and after that fine-tune on a category-balanced subsample of ~1,000 **calibration** problems, with the
    authors' KL metric and the authors' corruption for each task (`cl_corrupt_prompt`); (3) sum edge changes by layer
    and rank layers (`changecircuit_edge_keylayer.py`). Its top 1, 2 and 5 whole layers are its small, medium and
    large sets (exactly on budget, since budgets are layers' worth). The rank-2 run is scored on validation, never test."""),
    code(r'''
    S41 = sdir("4.1", "circuitlora")
    res_path = f"{S41}/circuitlora_layers_{DATA_TAG}.json"   # tied to the cells trained on
    if os.path.exists(res_path):
        CL = json.load(open(res_path))
    else:
        all_r2 = {m.name: CL_FT_RANK for m in models.adapter_modules(MODEL_ID)}
        ft = run_cfg("4.1_circuitlora_ft", "circuitlora_ft_r2", all_r2, CL_FT_LR, CL_FT_SEED, None,
                     eval_csv=VAL_CSV, eval_split="validation")
        paths, faith = {}, {}
        for name in ("before", "after"):
            hf = None if name == "before" else load_run_model(ft, merge=True)
            hooked = attribution.load_hooked(MODEL_ID, hf_model=hf)
            paths[name], faith[name] = attribution.circuitlora_circuit(hooked, CALIB_DF, f"circuitlora_{name}",
                                                                       CIRCUIT_DIR, n=CL_CALIB_N)
            del hooked, hf
            free()
        ranking = scoring.circuitlora_layer_ranking(paths["before"], paths["after"], MODEL_ID)
        CL = dict(ranking=ranking, faithfulness=faith, ft_run_id=ft["run_id"], ft_val_acc=float(ft["acc"]),
                  circuits=paths, n_calib=CL_CALIB_N)
        json.dump(CL, open(res_path, "w"), indent=1)
    print("CircuitLoRA layer ranking:", CL["ranking"], "| faithfulness:", CL["faithfulness"],
          "| rank-2 validation acc:", CL["ft_val_acc"])
    D.decide("circuitlora_layers_pythia", CL["ranking"],
             f"CircuitLoRA recipe on {CL['n_calib']} calibration problems; faithfulness before/after "
             f"{CL['faithfulness']}; rank-2 fine-tune {CL['ft_run_id']} (validation acc {CL['ft_val_acc']:.1f})", nb=NB)
    log_step("4.1", "circuitlora", tables={"layer_ranking": pd.DataFrame({"rank": range(len(CL["ranking"])),
                                                                          "layer": CL["ranking"]})},
             summary={f"faithfulness_{k}": v for k, v in CL["faithfulness"].items()} | {"ft_val_acc": CL["ft_val_acc"]})
    '''),

    md("""
    ## Step 4.2: Freeze
    Every module set this notebook trains is fixed here and printed with an ID: ContrastLoRA and AttrSize from
    Notebook 2's candidate sets (the frozen recipe's unit, definition and edge-to-module rule), CircuitLoRA's top
    1/2/5 layers from step 4.1, Random (one new placement per seed, the recipe's unit), and the step 4.4 mixed-rank
    layer choices. No choices are made after this point; a re-run that would change a set stops the notebook.
    Manifests (rank, alpha, parameter count) are written for the update collaborator."""),
    code(r'''
    S42 = sdir("4.2", "freeze")

    def find_set(method, unit, budget_name, definition=None, rule=None):
        """An NB2 candidate set (step 2.8), keyed contrast|<definition>|<rule>|<unit>|<budget> or attrsize|<rule>|<unit>|<budget>."""
        key = "|".join([method] + ([definition] if method == "contrast" else []) + [rule, unit, budget_name])
        s = CANDS["sets"][key]
        assert s["params"] == sum(models.module_index(MODEL_ID)[n].cost(r) for n, r in s["placement"].items()), key
        return {k: int(v) for k, v in s["placement"].items()}

    SETS = {}
    for b in BUDGETS:
        SETS[f"contrast/{b}"] = find_set("contrast", UNIT, b, DEFINITION, MAPPING)
        SETS[f"attrsize/{b}"] = find_set("attrsize", UNIT, b, rule=MAPPING)
        cl = budget.fill_budget(CL["ranking"], BUDGETS[b], MODEL_ID, RANK, unit="layer")
        assert len(cl.units) == CL_LAYERS[b] and cl.params == BUDGETS[b], (b, cl.units, cl.params)
        SETS[f"circuitlora/{b}"] = cl.placement
        for s in SEEDS:
            SETS[f"random/{b}/s{s}"] = budget.fill_budget(budget.random_ranking(MODEL_ID, UNIT, RANDOM_SEED_BASE + s),
                                                          BUDGETS[b], MODEL_ID, RANK, UNIT).placement
    # step 4.4: top 5 layers per method, mixed ranks. ContrastLoRA's = its module scores summed per layer, i.e. the
    # layer-unit candidate set at the large budget (5 layers' worth).
    MIXED_LAYERS = {"circuitlora": CL["ranking"][:MIXED_TOP_LAYERS],
                    "contrast": layers_of(find_set("contrast", "layer", "large", DEFINITION, MAPPING))}
    assert len(MIXED_LAYERS["contrast"]) == MIXED_TOP_LAYERS
    for s in SEEDS:
        MIXED_LAYERS[f"random/s{s}"] = budget.random_ranking(MODEL_ID, "layer", RANDOM_LAYER_SEED_BASE + s)[:MIXED_TOP_LAYERS]
    for k, ls in MIXED_LAYERS.items():
        SETS[f"mixed/{k}"] = select.mixed_placement(ls, MODEL_ID, MIXED_R_HIGH, MIXED_R_LOW)

    idx = models.module_index(MODEL_ID)
    frozen = {k: {"id": set_id(p), "params": sum(idx[n].cost(r) for n, r in p.items()), "layers": layers_of(p),
                  "n_modules": len(p), "placement": p} for k, p in SETS.items()}
    sets_path = f"{S42}/sets.json"
    if os.path.exists(sets_path):
        old = {k: v["id"] for k, v in json.load(open(sets_path)).items()}
        if old != {k: v["id"] for k, v in frozen.items()}:
            raise SystemExit(f"frozen sets changed since the first run of step 4.2 ({sets_path}); refusing to continue")
    json.dump(frozen, open(sets_path, "w"), indent=1)
    for k, p in SETS.items():
        if not k.startswith("random/") and not k.startswith("mixed/random"):
            select.write_manifest(p, f"{S42}/manifests/{k.replace('/', '_')}.json", MODEL_ID, method=k.split("/")[0],
                                  notes=f"NB4 frozen set {k} ({set_id(p)})")
    table = pd.DataFrame([{"set": k, "id": v["id"], "params": v["params"], "n_modules": v["n_modules"],
                           "layers": v["layers"]} for k, v in frozen.items()])
    print("Frozen recipe:", dict(unit=UNIT, definition=DEFINITION, mapping=MAPPING, use_null=D["use_null"],
                                 lr_per_budget=LR_PER_BUDGET))
    print(table.to_string(index=False))
    D.decide("nb4_frozen_sets", {k: v["id"] for k, v in frozen.items()},
             f"sets frozen before any NB4 training; full sets in {sets_path}", nb=NB)
    log_step("4.2", "freeze", tables={"sets": table})
    '''),

    md("""
    ## Step 4.3: Adapters only on the chosen places
    The cleanest comparison of placement: adapters exist only where each method puts them. Methods: ContrastLoRA and
    AttrSize (the frozen unit and edge-to-module rule), CircuitLoRA (whole layers), Random (the frozen unit, a new
    placement per seed). Learning rate: Notebook 3's rate for each budget, the same for every method. Medium budget
    first, then small and large; 3 seeds (36 runs). Nothing is decided here; step 4.6 reports."""),
    code(r'''
    ROWS_43, done43 = [], {}   # a method whose set equals one already trained (same budget, seed) reuses that run
    for b in BUDGET_ORDER:
        for s in SEEDS:
            for m in METHODS_43:
                key = f"random/{b}/s{s}" if m == "random" else f"{m}/{b}"
                sig_ = (b, s, frozenset(SETS[key].items()))
                if sig_ in done43:
                    ROWS_43.append(dict(done43[sig_], method=m, reused_from=done43[sig_]["method"]))
                else:
                    done43[sig_] = run_cfg("4.3_selected", m, SETS[key], LR_PER_BUDGET[b], s, b)
                    ROWS_43.append(done43[sig_])
    reused = sorted({(r["method"], r["reused_from"], r["budget"]) for r in ROWS_43 if r.get("reused_from")})
    if reused:
        print("same set as another method, run reused (method, reused from, budget):", reused)
    t43 = summarize(pd.DataFrame(ROWS_43))
    t43.to_csv(f"{sdir('4.3', 'selected')}/summary.csv", index=False)
    print(t43.to_string(index=False))
    '''),

    md("""
    ## Step 4.4: CircuitLoRA's own setup
    The comparison in the exact setup CircuitLoRA was designed for: rank 32 on 5 chosen layers, rank 8 on every
    other layer. CircuitLoRA's top 5 layers vs ContrastLoRA's top 5 layers (its module scores summed per layer) vs
    5 random layers (new per seed), 3 seeds each (9 runs), at the replication's rates (4e-4 on rank-32 layers,
    3e-4 on rank-8 layers)."""),
    code(r'''
    ROWS_44 = []
    for s in SEEDS:
        for m in ["circuitlora", "contrast", "random"]:
            key = f"mixed/random/s{s}" if m == "random" else f"mixed/{m}"
            ROWS_44.append(run_cfg("4.4_mixed", f"{m}_mixed", SETS[key], MIXED_LR_HIGH, s, "mixed",
                                   lr_other=MIXED_LR_LOW))
    t44 = summarize(pd.DataFrame(ROWS_44))
    t44.to_csv(f"{sdir('4.4', 'mixed')}/summary.csv", index=False)
    print(t44.to_string(index=False))
    '''),

    md("""
    ## Step 4.5: Reference rows
    The reference rows of CircuitLoRA's own results table, so ours reads like theirs: the untuned model; ordinary
    LoRA at rank 2 and rank 16 on every module (learning rate 3e-4); full fine-tuning (learning rate 5e-6).
    3 seeds for each trained row."""),
    code(r'''
    S45 = sdir("4.5", "reference")
    U, _ = untuned(TEST_DF, "test")
    TOTAL_PARAMS = U["total_params"]
    print(f"untuned test accuracy: {U['acc']['acc']:.2f}")
    ROWS_45 = []
    for s in SEEDS:
        for r in REF_LORA_RANKS:
            ROWS_45.append(run_cfg("4.5_reference", f"lora_r{r}", {m.name: r for m in models.adapter_modules(MODEL_ID)},
                                   REF_LORA_LR, s, None))
        ROWS_45.append(run_cfg("4.5_reference", "full_ft", None, FULL_FT_LR, s, None))
    t45 = summarize(pd.DataFrame(ROWS_45))
    t45.to_csv(f"{S45}/summary.csv", index=False)
    json.dump(U["acc"], open(f"{S45}/untuned_acc.json", "w"), indent=1)
    print(t45.to_string(index=False))
    '''),

    md("""
    ## Step 4.6: What we report
    - **Main table** (`results_arith.csv`): every method's test accuracy (mean ± std over seeds) and parameter count,
      laid out like CircuitLoRA's Table 1, with AttrSize and ContrastLoRA added.
    - **Headline, fixed in advance:** ContrastLoRA minus CircuitLoRA at the medium budget, with a 95% CI from
      resampling test problems (pooled over seeds; test-set noise only), with the three per-seed differences beside
      it. ContrastLoRA minus AttrSize alongside, as the check on the success/failure idea.
    - **Accuracy vs budget**, **accuracy per category** (descriptive only), and **overlap** between methods' sets."""),
    code(r'''
    S46 = sdir("4.6", "report")
    # exactly this run's rows (steps 4.3-4.5), not every row ever appended to runs_nb4.csv: a re-run after a category
    # drop must not average in stale runs; reused runs (step 4.3) appear under each method that chose the set
    runs = pd.DataFrame(ROWS_43 + ROWS_44 + ROWS_45)

    # main table
    main = summarize(runs)
    main.insert(0, "setting", main["step"].map({"4.3_selected": "selected only", "4.4_mixed": "mixed rank (32/8)",
                                                "4.5_reference": "reference"}))
    main["params_pct"] = (100 * main["n_params"] / TOTAL_PARAMS).round(4)
    main = pd.concat([pd.DataFrame([{"setting": "reference", "step": "4.5_reference", "method": "untuned",
                                     "budget": None, "acc_mean": round(U["acc"]["acc"], 2), "acc_std": 0.0,
                                     "n_params": 0, "n_seeds": 1, "params_pct": 0.0}]), main], ignore_index=True)
    main.to_csv(f"{OUT}/results_arith.csv", index=False)
    print(main.to_string(index=False))

    # headline (fixed in advance) and the check against AttrSize
    head = {k: compare(runs, "contrast", other, HEADLINE_BUDGET, "4.3_selected", TEST_DF)
            for k, other in [("contrast_minus_circuitlora", "circuitlora"), ("contrast_minus_attrsize", "attrsize")]}
    head["budgets_other"] = {b: compare(runs, "contrast", "circuitlora", b, "4.3_selected", TEST_DF)
                             for b in BUDGETS if b != HEADLINE_BUDGET}
    json.dump(head, open(f"{S46}/headline.json", "w"), indent=1)
    for k in ("contrast_minus_circuitlora", "contrast_minus_attrsize"):
        h = head[k]
        print(f"{k} @ {HEADLINE_BUDGET}: " + ("predictions unavailable" if h is None else
              f"{h['diff']:+.2f} points, {h['ci_level']}% CI [{h['ci_low']:+.2f}, {h['ci_high']:+.2f}] (test problems, "
              f"pooled over seeds {h['seeds']}); per-seed differences {[round(x, 2) for x in h['per_seed_diff']]}"))

    # accuracy vs budget
    sel = summarize(runs[runs.step == "4.3_selected"])
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for m in METHODS_43:
        t = sel[sel.method == m].set_index("budget").reindex(["small", "medium", "large"]).dropna(subset=["acc_mean"])
        ax.errorbar([BUDGETS[b] / 1e6 for b in t.index], t["acc_mean"], yerr=t["acc_std"].fillna(0), marker="o",
                    capsize=3, label=m)
    ax.set_xlabel("budget (M trainable parameters)"); ax.set_ylabel("test accuracy (%)"); ax.legend()
    ax.set_title("Accuracy vs budget (adapters only on chosen places)")
    fig.tight_layout(); fig.savefig(f"{S46}/acc_vs_budget.png", dpi=150); plt.show()

    # per category (descriptive: ~250 test problems per category)
    cat = per_category(runs)
    cat.to_csv(f"{S46}/per_category.csv", index=False)
    print(cat[cat.step == "4.3_selected"].to_string(index=False))

    # overlap between methods' chosen modules
    ov = []
    for b in BUDGETS:
        names = {m: SETS[f"random/{b}/s{SEEDS[0]}" if m == "random" else f"{m}/{b}"] for m in METHODS_43}
        for i, m1 in enumerate(METHODS_43):
            for m2 in METHODS_43[i + 1:]:
                ov.append({"budget": b, "a": m1, "b": m2, "jaccard": round(select.jaccard(names[m1], names[m2]), 3)})
    ov.append({"budget": "mixed (top-5 layers)", "a": "contrast", "b": "circuitlora",
               "jaccard": round(select.jaccard(MIXED_LAYERS["circuitlora"], MIXED_LAYERS["contrast"]), 3)})
    ov = pd.DataFrame(ov)
    ov.to_csv(f"{S46}/overlap.csv", index=False)
    print(ov.pivot_table(index=["a", "b"], columns="budget", values="jaccard").to_string())

    h = head["contrast_minus_circuitlora"]
    D.decide("headline_pythia", head,
             "ContrastLoRA - CircuitLoRA at the medium budget on test (paired bootstrap over test problems, pooled "
             f"over seeds; per-seed differences beside it): {None if h is None else round(h['diff'], 2)}", nb=NB)
    log_step("4.6", "report", tables={"main_table": main, "per_category": cat, "overlap": ov},
             figs={"acc_vs_budget": f"{S46}/acc_vs_budget.png"},
             summary={} if h is None else {"headline_diff": h["diff"], "headline_ci_low": h["ci_low"],
                                           "headline_ci_high": h["ci_high"]})
    '''),

    md("""
    ## Step 4.7: Module-level analysis *(added after the frozen recipe, D70)*
    **An analysis added after Notebook 4's frozen recipe; it does not change the headline or any step above.** At the
    layer unit ContrastLoRA and AttrSize chose the same medium set, so their comparison was empty. Here ContrastLoRA
    ("differ" and "underused") and AttrSize are trained as **module** sets (Notebook 2's `...|half|module|<budget>`)
    at medium and large (at small, "differ" and AttrSize pick the same modules), 3 seeds, step 4.3's protocol and
    learning rates. Reported: mean ± sd; ContrastLoRA(differ, module) − AttrSize(module) and module "differ" − NB4's
    layer "differ" (`contrast`, step 4.3) with the paired bootstrap CI and per-seed differences; and the recommended
    unit for RAFT (D70): the unit with the higher medium mean, modules if within 1.5 points."""),
    code(r'''
    S47 = sdir("4.7", "modules")
    SETS47 = {}
    for b in ["medium", "large"]:   # D70: small excluded (differ and AttrSize module sets identical there)
        SETS47[f"contrast_module/{b}"] = find_set("contrast", "module", b, "differ", "half")
        SETS47[f"underused_module/{b}"] = find_set("contrast", "module", b, "underused", "half")
        SETS47[f"attrsize_module/{b}"] = find_set("attrsize", "module", b, rule="half")
    print(pd.DataFrame([{"set": k, "id": set_id(p), "n_modules": len(p), "layers": layers_of(p)}
                        for k, p in SETS47.items()]).to_string(index=False))

    ROWS_47, done47 = [], {}   # as step 4.3: an identical set (same budget, seed) is trained once and reused
    for b in ["medium", "large"]:
        for s in SEEDS:
            for m in ["contrast_module", "underused_module", "attrsize_module"]:
                sig_ = (b, s, frozenset(SETS47[f"{m}/{b}"].items()))
                if sig_ in done47:
                    ROWS_47.append(dict(done47[sig_], method=m, reused_from=done47[sig_]["method"]))
                else:
                    done47[sig_] = run_cfg("4.7_modules", m, SETS47[f"{m}/{b}"], LR_PER_BUDGET[b], s, b)
                    ROWS_47.append(done47[sig_])

    # module runs + NB4's layer "differ" runs (step 4.3, method "contrast") under one step label, so compare() pairs them
    runs47 = pd.DataFrame(ROWS_47 + [r for r in ROWS_43 if r["method"] == "contrast" and r["budget"] in ("medium", "large")])
    runs47["step"] = "4.7_modules"
    t47 = summarize(runs47)
    t47.to_csv(f"{S47}/summary.csv", index=False)
    print("(contrast = NB4's layer 'differ', step 4.3)\n" + t47.to_string(index=False))

    cmp47 = {}
    for b in ["medium", "large"]:
        for name, m1, m2, p1, p2 in [("differ_module_minus_attrsize_module", "contrast_module", "attrsize_module",
                                      SETS47[f"contrast_module/{b}"], SETS47[f"attrsize_module/{b}"]),
                                     ("differ_module_minus_differ_layer", "contrast_module", "contrast",
                                      SETS47[f"contrast_module/{b}"], SETS[f"contrast/{b}"])]:
            c = "same set" if p1 == p2 else compare(runs47, m1, m2, b, "4.7_modules", TEST_DF)
            cmp47[f"{name}/{b}"] = c
            print(f"{name} @ {b}: " + (c if isinstance(c, str) else "predictions unavailable" if c is None else
                  f"{c['diff']:+.2f} points, {c['ci_level']}% CI [{c['ci_low']:+.2f}, {c['ci_high']:+.2f}]; "
                  f"per-seed {[round(x, 2) for x in c['per_seed_diff']]}"))
    json.dump(cmp47, open(f"{S47}/comparisons.json", "w"), indent=1)

    med = t47[t47.budget == "medium"].set_index("method")["acc_mean"]
    mod_mean, lay_mean = float(med["contrast_module"]), float(med["contrast"])
    unit47 = "module" if mod_mean >= lay_mean - 1.5 else "layer"   # D70: higher medium mean, modules if within 1.5
    print(f"recommended unit for RAFT: {unit47} (medium: module 'differ' {mod_mean:.2f} vs layer 'differ' {lay_mean:.2f})")
    D.decide("module_analysis", {"recommended_unit": unit47, "medium_module_differ": mod_mean,
                                 "medium_layer_differ": lay_mean, "comparisons": cmp47},
             f"step 4.7 (added after the frozen recipe, D70; headline unchanged): module 'differ' {mod_mean:.2f} vs "
             f"layer 'differ' {lay_mean:.2f} at medium on test; rule: higher medium mean, modules if within 1.5", nb=NB)
    log_step("4.7", "modules", tables={"summary": t47}, summary={"recommended_unit": unit47})
    '''),

    md("""
    ## Step 4.8: Final Pythia table at the module unit *(D78)*
    ContrastLoRA's official unit is **module** (D75's rule, fixed before any module result). This step completes the
    module table in step 4.3's shape (four methods × three budgets × 3 seeds) and protocol (rank 32, Notebook 3's
    learning rate per budget, train on train, score once on test). New runs only: ContrastLoRA-module at **small**
    (the same set as AttrSize-module there, so it is trained once and reused) and **Random-module** at every budget
    (a new random module set per seed, the same budget filler). Reused: ContrastLoRA-module and AttrSize-module at
    medium and large (step 4.7), CircuitLoRA (step 4.3, always whole layers). Comparisons (D71's list), each with the
    paired bootstrap CI and per-seed differences: **primary ContrastLoRA-module − CircuitLoRA at medium**; secondary
    − Random-module, − AttrSize-module, CircuitLoRA − Random-module at every budget, and the mixed-rank
    ContrastLoRA − CircuitLoRA (step 4.4). The layer table (steps 4.3-4.6) stays as the development-unit result."""),
    code(r'''
    S48 = sdir("4.8", "module_final")
    SETS48 = {}
    for b in BUDGETS:
        SETS48[f"contrast_module/{b}"] = find_set("contrast", "module", b, "differ", "half")
        SETS48[f"attrsize_module/{b}"] = find_set("attrsize", "module", b, rule="half")
        for s in SEEDS:
            SETS48[f"random_module/{b}/s{s}"] = budget.fill_budget(
                budget.random_ranking(MODEL_ID, "module", RANDOM_MODULE_SEED_BASE + s), BUDGETS[b], MODEL_ID, RANK,
                "module").placement
    sets48 = {k: {"id": set_id(p), "params": sum(idx[n].cost(r) for n, r in p.items()), "layers": layers_of(p),
                  "n_modules": len(p), "placement": p} for k, p in SETS48.items()}
    sets48_path = f"{S48}/sets.json"
    if os.path.exists(sets48_path):
        old = {k: v["id"] for k, v in json.load(open(sets48_path)).items()}
        if old != {k: v["id"] for k, v in sets48.items()}:
            raise SystemExit(f"step 4.8 sets changed since its first run ({sets48_path}); refusing to continue")
    json.dump(sets48, open(sets48_path, "w"), indent=1)
    print(pd.DataFrame([{"set": k, "id": v["id"], "params": v["params"], "n_modules": v["n_modules"],
                         "layers": v["layers"]} for k, v in sets48.items()]).to_string(index=False))

    # reuse: step 4.7's module runs (medium, large) and step 4.3's CircuitLoRA runs; train only what is missing
    done48 = {(r["budget"], int(r["seed"]), frozenset(SETS47[f"{r['method']}/{r['budget']}"].items())): r
              for r in ROWS_47 if r["method"] in ("contrast_module", "attrsize_module") and not r.get("reused_from")}
    ROWS_48 = [r for r in ROWS_43 if r["method"] == "circuitlora"]
    for b in BUDGET_ORDER:
        for s in SEEDS:
            for m in ["contrast_module", "attrsize_module", "random_module"]:
                key = f"random_module/{b}/s{s}" if m == "random_module" else f"{m}/{b}"
                sig_ = (b, s, frozenset(SETS48[key].items()))
                if sig_ in done48:
                    ROWS_48.append(dict(done48[sig_], method=m,
                                        **({"reused_from": done48[sig_]["method"]} if done48[sig_]["method"] != m else {})))
                else:
                    done48[sig_] = run_cfg("4.8_module_final", m, SETS48[key], LR_PER_BUDGET[b], s, b)
                    ROWS_48.append(done48[sig_])
    runs48 = pd.DataFrame(ROWS_48)
    runs48["step"] = "4.8_module_final"          # one label so compare() pairs runs across steps
    t48 = summarize(runs48)
    t48.to_csv(f"{S48}/summary.csv", index=False)
    print("(circuitlora = step 4.3's whole-layer runs)\n" + t48.to_string(index=False))

    cmp48 = {}
    pairs48 = [("contrast_module", "circuitlora"), ("contrast_module", "random_module"),
               ("contrast_module", "attrsize_module"), ("circuitlora", "random_module")]
    set48 = lambda m, b: SETS[f"circuitlora/{b}"] if m == "circuitlora" else SETS48.get(f"{m}/{b}")   # None: random
    for b in ["medium", "small", "large"]:
        for m1, m2 in pairs48:
            p1, p2 = set48(m1, b), set48(m2, b)
            c = "same set" if p1 is not None and p1 == p2 else compare(runs48, m1, m2, b, "4.8_module_final", TEST_DF)
            cmp48[f"{m1}_minus_{m2}/{b}"] = c
    runs44 = pd.DataFrame(ROWS_44)
    cmp48["contrast_mixed_minus_circuitlora_mixed/mixed"] = compare(runs44, "contrast_mixed", "circuitlora_mixed",
                                                                    "mixed", "4.4_mixed", TEST_DF)
    for k, c in cmp48.items():
        print(f"{k}: " + (c if isinstance(c, str) else "predictions unavailable" if c is None else
              f"{c['diff']:+.2f} points, {c['ci_level']}% CI [{c['ci_low']:+.2f}, {c['ci_high']:+.2f}]; "
              f"per-seed {[round(x, 2) for x in c['per_seed_diff']]}"))
    json.dump(cmp48, open(f"{S48}/comparisons.json", "w"), indent=1)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    for m in ["contrast_module", "attrsize_module", "circuitlora", "random_module"]:
        t = t48[t48.method == m].set_index("budget").reindex(["small", "medium", "large"]).dropna(subset=["acc_mean"])
        ax.errorbar([BUDGETS[b] / 1e6 for b in t.index], t["acc_mean"], yerr=t["acc_std"].fillna(0), marker="o",
                    capsize=3, label=m)
    ax.set_xlabel("budget (M trainable parameters)"); ax.set_ylabel("test accuracy (%)"); ax.legend()
    ax.set_title("Accuracy vs budget, module unit (CircuitLoRA: layers)")
    fig.tight_layout(); fig.savefig(f"{S48}/acc_vs_budget.png", dpi=150); plt.show()

    h = cmp48["contrast_module_minus_circuitlora/medium"]
    D.decide("headline_pythia_module", cmp48,
             "D78: final Pythia table at the module unit (CircuitLoRA whole layers). Primary: ContrastLoRA-module - "
             f"CircuitLoRA at medium on test: {None if not isinstance(h, dict) else round(h['diff'], 2)}", nb=NB)
    log_step("4.8", "module_final", tables={"summary": t48}, figs={"acc_vs_budget": f"{S48}/acc_vs_budget.png"},
             summary={} if not isinstance(h, dict) else {"headline_diff": h["diff"], "headline_ci_low": h["ci_low"],
                                                         "headline_ci_high": h["ci_high"]})
    '''),
    *summary_cells("nb4", '[f"{OUT}/results_arith.csv", f"{OUT}/step4.2_freeze/sets.json", '
                          'f"{OUT}/step4.6_report/headline.json", f"{OUT}/step4.6_report/per_category.csv", '
                          'f"{OUT}/step4.7_modules/summary.csv", f"{OUT}/step4.7_modules/comparisons.json", '
                          'f"{OUT}/step4.8_module_final/summary.csv", f"{OUT}/step4.8_module_final/comparisons.json", '
                          'f"{OUT}/step4.8_module_final/sets.json"]'),
]


# ================================================================== NB5

NB5 = [
    md("""
    # Notebook 5: Does it carry over to Llama-2?
    *ROADMAP §8.* Does the recipe frozen on Pythia still work on Llama-2-7B, the model RAFT uses? It also builds and
    tests the Llama-2 EAP-IG that Notebook 6 needs. Re-made on Llama-2: learning rate, IG steps and calibration size,
    the success definition, and the weak-point definition (only between Pythia's top two). Carried over unchanged:
    unit, edge-to-module rule, null on/off, category structure, budget rule.

    **Path** (decided in Notebook 1, step 1.5): **A** = steps 5.1-5.8; **B** = steps 5.1-5.4 only (no training),
    then RAFT uses Pythia's frozen choices (step 5.8 writes them). Llama-2 answers span several tokens, so the
    attribution metric is the log-probability summed over the answer's tokens, teacher-forced on both runs."""),
    code(SETUP),
    code(r'''
    # §0.1 Config: every number from ROADMAP §8 (or §1, §5) as a named constant. SMOKE (local) uses pythia-14m
    # as a stand-in so the wiring runs on CPU; the multi-token paths are only exercised on Colab.
    import gc, hashlib, json, random, time
    import numpy as np, pandas as pd, torch, wandb
    import matplotlib.pyplot as plt
    SMOKE = not FULL
    NB, NB_DIR, FAMILY = "nb5", "nb5_llama", "llama"            # §2.4 / §2.5
    MODEL_ID = "EleutherAI/pythia-14m" if SMOKE else "meta-llama/Llama-2-7b-hf"   # §1 stage 2
    RANK = 32                                                  # §1 / step 5.1: rank 32 throughout
    BUDGETS = models.budgets(MODEL_ID, RANK)                   # step 5.1: Llama-2 ~2.50M / 5.00M / 12.49M
    EPOCHS = 1 if SMOKE else 4                                 # plan contract 1.6 default
    DATA_SEED = 5                                              # step 5.1: Llama-2's own sets (fixed seed)
    SMOKE_SIZES = {"train": 64, "validation": 32, "test": 48}  # SMOKE only
    # steps 5.2 / 5.3: calibration (same rules as 2.1)
    MIN_PER_GROUP = 3 if SMOKE else 30                         # step 5.2/2.1: >= 30 successes and >= 30 failures per group
    CALIB_START_PER_CAT = 40 if SMOKE else 250                 # step 5.1: starting pool per category (topped up in 5.2)
    CALIB_STEP = 40 if SMOKE else 250                          # step 5.2: top-up increment per short category
    CALIB_CAP_PER_CAT = 120 if SMOKE else 2000                 # step 2.1: cap per category
    CALIB_CAP_TOTAL = 400 if SMOKE else 8000                   # step 2.1: ~8,000 in total
    GROUP_MAX = 60 if SMOKE else 1000                          # step 2.1: a group needing more problems than this is dropped
    IG_CHECK_N = 10 if SMOKE else 100                          # step 5.3/2.3: problems for the 5-vs-20-step check
    IG_STEPS_LOW, IG_STEPS_HIGH = 5, 20                        # step 2.3
    IG_OVERLAP_MIN = 0.8                                       # step 2.3: AttrSize top-module overlap >= 80% -> 5 steps
    IG_RHO_MIN = 0.9                                           # step 2.3: "high" median per-problem Spearman (as NB2)
    # step 5.4 (as steps 2.4-2.7)
    ATTR_DTYPE = "float32"                                     # step 5.4: fp32 fits an 80 GB A100; "bfloat16" if OOM
    CIRCUIT_FRAC = 0.05                                        # step 2.5: top 5% of edges
    DEFS = ["differ", "underused", "missing", "misleading"]    # step 2.6
    BOOT_N_STAB = 5 if SMOKE else 100                          # step 2.7: 100 resamples (null off)
    BOOT_N_STAB_NULL, NULL_N_BOOT = (3, 3) if SMOKE else (20, 50)   # step 2.7 with the null on: lib.scoring defaults
    NULL_N = 5 if SMOKE else 200                               # step 2.6: 200 label shuffles
    STABILITY_MIN, ATTRSIZE_OVERLAP_MAX = 0.5, 0.7             # step 2.7 guides
    FAITH_N = 4 if SMOKE else 50                               # step 2.5: problems per circuit for faithfulness (cost)
    TMP_SCORES = f"{ROOT}/big/tmp_scores"                      # full-graph scores on Drive (resume after a disconnect);
                                                               # subset_scores deletes them once circuits are found
    LOCAL_TMP_SCORES = "/content/tmp_scores" if IN_COLAB else os.path.expanduser("~/contrastlora_tmp_scores")   # step 5.4 fallback if ROOT lacks space (no resume)
    # step 5.5: CircuitLoRA's recipe (as step 4.1)
    CL_FT_RANK, CL_FT_LR, CL_FT_SEED = 2, 3e-4, 42
    CL_CALIB_N = 20 if SMOKE else 1000
    CL_LAYERS = {"small": 1, "medium": 2, "large": 5}
    # step 5.6 (rules of steps 3.1 / 3.3)
    LRS = [2e-4, 4e-4, 8e-4]                                   # step 3.1: centered on CircuitLoRA's 4e-4
    LR_CENTER, LR_TIE = 4e-4, 0.5                              # step 3.1: within 0.5 points -> closer to 4e-4
    DEF_SEEDS = [0] if SMOKE else [0, 1]                       # step 5.6: 2 seeds
    DEF_TIE = 1.5                                              # step 3.3: within 1.5 points -> keep Pythia's winner
    RANDOM_SEED_BASE = 5600                                    # steps 5.6/5.7: random placements (base + seed)
    # step 5.7
    TEST_SEEDS = [0] if SMOKE else [0, 1, 2]                   # step 5.7: 3 seeds
    METHODS_57 = ["contrast", "circuitlora", "attrsize", "random"]
    REF_LORA_RANK, REF_LORA_LR = 16, 3e-4                      # step 5.7: ordinary LoRA reference (as step 4.5)
    RUN_FULL_FT, FULL_FT_LR = False, 5e-6                      # step 5.7: full fine-tuning "if time allows"
    BOOT_N, CI_LEVEL = 200 if SMOKE else 10_000, 95            # step 5.7: same headline as step 4.6
    # step 5.8
    RAFT_BUDGET = 4_190_000                                    # step 5.8: RAFT's budget (4.19M parameters)
    RAFT_DROPOUT = 0.05                                        # step 5.8: RAFT's reference LoRA dropout (D56; manifest overrides the harness)
    RAFT_MODEL_ID = "meta-llama/Llama-2-7b-hf"
    RAFT_RANK = 32                                             # step 5.8: example only; the RAFT rank is the RAFT team's call
    RAFT_HARNESS = (f"{ROOT}/code/RAFT/raft_circuitlora_train_eval.py" if FULL      # step 5.8: manifest check
                    else os.path.join(UP, "..", "RAFT", "raft_circuitlora_train_eval.py"))

    OUT = f"{ROOT}/outputs/{NB_DIR}"
    RUNS_CSV = f"{ROOT}/outputs/runs_{NB}.csv"                # this notebook's runs only
    PDATA = os.path.join(ROOT, D.get("split_sizes", {}).get("data_dir", "outputs/data/pythia"))   # Pythia's screen sets (NB1)
    LDATA = f"{ROOT}/outputs/data/{'llama_smoke' if SMOKE else 'llama'}"
    CKPT_DIR = f"{ROOT}/big/checkpoints/{NB}"
    CIRCUIT_DIR = f"{ROOT}/big/circuits/{NB}"
    SCORES_DIR = f"{ROOT}/big/scores/{'llama_smoke' if SMOKE else 'llama'}_calib"
    PRED_DIR = f"{OUT}/predictions"
    print("SMOKE" if SMOKE else "FULL", MODEL_ID, BUDGETS)
    '''),
    code(r'''
    # §0.2 Prerequisites: NB1's Llama-2 screen, NB2's settings carried over, NB3's frozen recipe.
    D.require("cells", "split_sizes", "llama_branch", "llama_cells", "llama_knob", "llama_run_minutes",
              "use_null", "signal_ok", "lr_per_budget", "unit", "definition", "definition_runner_up", "mapping",
              "frozen_recipe")
    OVERRIDE_NEGATIVE_RESULT = False
    assert os.path.exists(RAFT_HARNESS), f"step 5.8 needs the RAFT harness at {RAFT_HARNESS} (copy RAFT/ there)"
    # llama_branch (NB1 step 1.5): "arith" = Llama-2 arithmetic has room for placement to matter (path A); "raft_only" = path B.
    PATH = "A" if D["llama_branch"] == "arith" else "B"
    KNOB = D["llama_knob"] or {}                                   # {"setting", "budget", "train_size", "ceiling_lr", "train"}; None on path B
    LLAMA_BUDGET = KNOB.get("budget", "medium")                    # step 1.5 option 2: small budget
    # train problems per cell (NB1 step 1.5, D53): the per-cell size the gap was found at; older decisions files
    # without "train" fall back to the old totals
    N_TRAIN = (KNOB["train"] if "train" in KNOB else
               int(KNOB["train_size"]) if KNOB.get("setting") == "less_data" else int(D["split_sizes"]["train"]))
    # cells = merged categories {cell: [data.py categories]}. NB1 records llama_cells in that format; an older
    # list of cell names is resolved through step 1.1's cells.json (and Pythia's cells).
    if isinstance(D["llama_cells"], dict) and D["llama_cells"]:
        CELLS_L = D["llama_cells"]
    else:
        _c11 = f"{ROOT}/outputs/nb1_screen/step1.1_categories/cells.json"
        CELL_MEMBERS = (json.load(open(_c11)) if os.path.exists(_c11) else {}) | D["cells"]
        CELLS_L = {c: CELL_MEMBERS[c] for c in (D["llama_cells"] or list(D["cells"]))}
    UNIT, MAPPING, USE_NULL = D["unit"], D["mapping"], bool(D["use_null"])                             # carried over
    PY_DEF, PY_RUNNER_UP = D["definition"], D["definition_runner_up"]
    SIZES = SMOKE_SIZES if SMOKE else {"train": N_TRAIN, "validation": int(D["split_sizes"]["validation"]),
                                       "test": int(D["split_sizes"]["test"])}
    # in every run ID and in the data / scores folders: changed cells, sizes or seed never reuse cached data or runs
    DATA_TAG = hashlib.sha1(json.dumps([CELLS_L, SIZES, DATA_SEED, CALIB_START_PER_CAT], sort_keys=True).encode()).hexdigest()[:8]
    LDATA = f"{LDATA}_{DATA_TAG}"
    SCORES_DIR = f"{SCORES_DIR}_{DATA_TAG}"
    print(f"path {PATH} | knob {KNOB} -> budget {LLAMA_BUDGET} ({BUDGETS[LLAMA_BUDGET]:,} params), train {SIZES['train']}"
          f" | cells {list(CELLS_L)} | ~{D['llama_run_minutes']} min per Llama-2 run")
    D.decide("llama.path", PATH, f"from NB1 llama_branch={D['llama_branch']!r}, llama_knob={D['llama_knob']!r}", nb=NB)
    '''),
    code(HELPERS),
    code(r'''
    # §0.4 Helpers for labelling, calibration and Llama-2 scoring (steps 5.2-5.4).
    def half_digits(pred, answer):
        """Soft rule part 2 (step 5.2): at least half of the answer's digits right (aligned from the units digit)."""
        p = evaluate.parse_number(pred)
        if p is None:
            return False
        a, q = str(abs(int(answer))), str(abs(p))
        return sum(x == y for x, y in zip(reversed(a), reversed(q))) >= len(a) / 2

    def label(model, tok, df):
        """Greedy prediction, exact match, teacher-forced log p(answer), and the digit rule for every row."""
        preds = evaluate.predict(model, tok, list(df["prompt"]), evaluate.max_new_tokens_for(tok, df))
        lp = evaluate.answer_logprob(model, tok, list(df["prompt"]), list(df["target"]))
        return df.assign(pred=preds, logprob=lp,
                         success_exact=[evaluate.parse_number(p) == int(a) for p, a in zip(preds, df["answer"])],
                         digits_ok=[half_digits(p, a) for p, a in zip(preds, df["answer"])])

    def add_soft(df):
        """Soft rule (step 5.2): log p(answer) above the median of its category's pool, or >= half the digits right."""
        med = df.groupby("category")["logprob"].transform("median")
        return df.assign(success_soft=(df["logprob"] > med) | df["digits_ok"].astype(bool))

    def group_counts(df, col):
        t = df.groupby(["category", "group"])[col].agg(succ="sum", n="count").reset_index()
        return t.assign(succ=t.succ.astype(int), fail=t.n - t.succ.astype(int))

    def short_cells(df, col):
        t = group_counts(df, col)
        return t[(t.succ < MIN_PER_GROUP) | (t.fail < MIN_PER_GROUP)]

    def trim_calibration(df, col):
        """Step 2.1 rule on the labelled pool: per category, the shortest prefix (pool order = order added) in which
        every answer-size group has >= MIN_PER_GROUP successes and failures; else everything."""
        keep = []
        for _, g in df.groupby("category", sort=False):
            s, ok = g[col].to_numpy(bool), np.ones(len(g), bool)
            for grp in g["group"].unique():
                m = (g["group"] == grp).to_numpy()
                ok &= (np.cumsum(m & s) >= MIN_PER_GROUP) & (np.cumsum(m & ~s) >= MIN_PER_GROUP)
            keep.append(g.iloc[:int(np.argmax(ok)) + 1] if ok.any() else g)
        return pd.concat(keep)

    def hopeless_groups(df, col):
        """Step 2.1 rule: short groups that, at their current success rate, would need more than GROUP_MAX problems
        to reach MIN_PER_GROUP successes and failures (they are not topped up and are dropped)."""
        t = group_counts(df, col)
        p = t.succ / t.n
        with np.errstate(divide="ignore"):
            k_s = np.where(t.succ >= MIN_PER_GROUP, 0, np.where(p == 0, np.inf, (MIN_PER_GROUP - t.succ) / p))
            k_f = np.where(t.fail >= MIN_PER_GROUP, 0, np.where(p == 1, np.inf, (MIN_PER_GROUP - t.fail) / (1 - p)))
        need = np.maximum(k_s, k_f)
        return t.assign(need=need)[(need > 0) & (t.n + need > GROUP_MAX)]

    def twin_drop_share(member, k=200):
        """Share of a category's problems (valid under Pythia's tokenizer) that have no equal-length twin under
        Llama-2's tokenizer, so data.generate skips them (step 5.1 note); estimated on k problems."""
        df = data.generate(member, min(k, data.enumerate_space(member) // 2), random.Random(f"drop|{member}"))
        ok = [data.corrupt(r, TOK) is not None and data.corrupt_circuitlora(r, TOK) is not None for _, r in df.iterrows()]
        return 1 - float(np.mean(ok))

    _HOOKED = {}
    def hooked():
        """HookedTransformer for EAP-IG, loaded once (step 5.3 onwards)."""
        if "m" not in _HOOKED:
            _HOOKED["m"] = attribution.load_hooked(MODEL_ID, dtype=ATTR_DTYPE)
        return _HOOKED["m"]

    def drop_hooked():
        _HOOKED.clear()
        free()

    def selection(ms, amount, unit=None, allowed_kinds=None, rank=RANK, model_id=None):
        """Module scores (adapter_modules order) -> budget.fill_budget selection at `amount` params."""
        model_id = model_id or MODEL_ID
        unit = unit or UNIT
        mods = models.adapter_modules(model_id)
        scores = {m.name: float(s) for m, s in zip(mods, ms) if allowed_kinds is None or m.kind in allowed_kinds}
        ranked = select.rank(scores) if unit == "module" else select.rank(select.layer_scores(scores, model_id))
        return budget.fill_budget(ranked, amount, model_id, rank, unit)
    '''),

    md("""
    ## Load probe
    Loads the hooked model for EAP-IG once (the same call steps 5.3-5.5 use), prints its dtype, device and GPU
    memory, and frees it, so a memory failure shows up in minutes rather than hours into the notebook."""),
    code(r'''
    t0 = time.time()
    _probe = attribution.load_hooked(MODEL_ID, dtype=ATTR_DTYPE)
    _p = next(_probe.parameters())
    mem = (f"GPU allocated {torch.cuda.memory_allocated() / 2**30:.1f} GiB, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB "
           f"of {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB") if torch.cuda.is_available() else "no GPU"
    print(f"hooked {MODEL_ID}: dtype {_p.dtype} (cfg {_probe.cfg.dtype}), device {_p.device}, {time.time() - t0:.0f} s; {mem}")
    del _probe, _p
    free()
    '''),

    md("""
    ## Step 5.1: Data
    Llama-2's own **calibration, train, validation and test** sets for the categories and setting from step 1.5:
    same generator, sizes and rules as Pythia's (training size changes only if step 1.5 chose less training data),
    with corrupted twins that match Llama-2's token counts and no problem from the screen sets (which Llama-2 already
    saw in Notebook 1). Answers span several tokens; training targets get an end-of-sequence token (in `lib.train`).
    Path B builds only the calibration pool.

    **Note:** a problem is used only if it has an equal-length twin under Llama-2's tokenizer. Llama-2 splits numbers
    into single digits, so in the **Compositional-division** categories ~13-20% of problems have no such twin and are
    skipped (the sets are still filled to size from the rest, so those categories' problems are slightly less varied).
    The cell below prints the share skipped per category."""),
    code(r'''
    S51 = sdir("5.1", "data")
    TOK = tokenizer()
    drop = pd.DataFrame([{"cell": c, "category": m, "no_twin_share": round(twin_drop_share(m), 3)}
                         for c, ms in CELLS_L.items() for m in ms])
    drop.to_csv(f"{S51}/twin_drop_share.csv", index=False)
    print("share of problems skipped for lack of an equal-length twin under Llama-2's tokenizer:\n", drop.to_string(index=False))
    SCREEN_IDS = set(data.load_set(PDATA, "screen_eval")["id"]) | set(data.load_set(PDATA, "screen_train")["id"])
    splits = ["calibration"] + (["train", "validation", "test"] if PATH == "A" else [])
    if not all(os.path.exists(f"{LDATA}/{s}.csv") for s in splits):
        sizes = {"calibration": {c: CALIB_START_PER_CAT for c in CELLS_L}}
        if PATH == "A":
            sizes |= {"train": SIZES["train"], "validation": SIZES["validation"], "test": SIZES["test"]}
        data.save_sets(data.build_cell_sets(CELLS_L, sizes, DATA_SEED, tokenizer=TOK, exclude_ids=SCREEN_IDS), LDATA)
    SETS_L = {s: data.load_set(LDATA, s) for s in splits}
    n_tok = SETS_L["calibration"].apply(lambda r: len(evaluate.target_ids(TOK, r["prompt"], r["target"])[1]), axis=1)
    info = pd.DataFrame([{"split": s, "n": len(df), "categories": df["category"].nunique()} for s, df in SETS_L.items()])
    print(info.to_string(index=False), "\nanswer tokens per problem (calibration):", n_tok.describe()[["min", "mean", "max"]].to_dict())
    if PATH == "A":
        TRAIN_CSV, VAL_CSV, TEST_CSV = (f"{LDATA}/{s}.csv" for s in ("train", "validation", "test"))
        VAL_DF, TEST_DF = SETS_L["validation"], SETS_L["test"]
    log_step("5.1", "data", tables={"sets": info, "twin_drop_share": drop})
    '''),

    md("""
    ## Step 5.2: What counts as a success?
    On Llama-2 calibration, base Llama-2 is labelled with **exact match**; the pool is topped up (as in step 2.1, within
    2,000 per category and ~8,000 in total) while an answer-size group lacks 30 successes or 30 failures. Groups that
    cannot reach ≥ 30/30 within the cap are dropped (as on Pythia, step 2.1) and do not by themselves change the rule.
    **Exact match** is kept unless it leaves too few usable groups (fewer than half of the groups, or a category with
    no usable group); **then the softer rule**: the correct answer's probability is above its category pool's median,
    or at least half the answer's digits are right. Both labels are
    stored, so step 5.4 can test the soft rule for free. The rule is passed on to RAFT (Notebook 6)."""),
    code(r'''
    S52 = sdir("5.2", "success")
    pool_path = f"{S52}/calibration_pool_labelled_{DATA_TAG}.csv"
    if os.path.exists(pool_path):
        POOL = pd.read_csv(pool_path, dtype={c: str for c in data.COLUMNS if c != "success"} | {"pred": str},
                           keep_default_na=False, na_values={"logprob": [""]})
    else:
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to(DEV)
        POOL = label(model, TOK, SETS_L["calibration"])
        other = SCREEN_IDS | set().union(*[set(df["id"]) for s, df in SETS_L.items() if s != "calibration"])
        exhausted = set()
        while True:
            short = short_cells(POOL, "success_exact")
            hopeless = hopeless_groups(POOL, "success_exact")   # step 2.1: would need > GROUP_MAX problems: not topped up
            short = short[~short.set_index(["category", "group"]).index.isin(hopeless.set_index(["category", "group"]).index)]
            counts = POOL["category"].value_counts()
            grow = [c for c in short["category"].unique() if counts[c] < CALIB_CAP_PER_CAT and c not in exhausted]
            if short.empty or not grow or len(POOL) >= CALIB_CAP_TOTAL:
                break
            base = POOL[data.COLUMNS]
            for c in grow:
                n = min(CALIB_STEP, CALIB_CAP_PER_CAT - counts[c], CALIB_CAP_TOTAL - len(base))
                if n <= 0:
                    continue
                before = len(base)
                base = data.top_up_cell(base, c, CELLS_L[c], n, DATA_SEED, other, TOK)
                if len(base) - before < n:   # space exhausted
                    exhausted.add(c)
            new = base.iloc[len(POOL):]
            if len(new):
                POOL = pd.concat([POOL, label(model, TOK, new)], ignore_index=True)
        del model
        free()
        POOL = add_soft(POOL)
        POOL.to_csv(pool_path, index=False)
    for col in ("success_exact", "success_soft", "digits_ok"):
        POOL[col] = POOL[col].astype(str).str.lower().isin(["true", "1"])
    # Groups still short under exact match after the top-ups cannot reach 30/30 within the caps: they are dropped (as
    # on Pythia, step 2.1) and do not by themselves switch the rule. Soft only if exact match leaves too few usable
    # groups: fewer than half of all groups, or a category with no usable group.
    short_exact = short_cells(POOL, "success_exact")
    counts = group_counts(POOL, "success_exact").merge(group_counts(POOL, "success_soft"), on=["category", "group", "n"],
                                                       suffixes=("_exact", "_soft"))
    usable = counts[~counts.set_index(["category", "group"]).index.isin(short_exact.set_index(["category", "group"]).index)]
    no_usable = sorted(set(counts["category"]) - set(usable["category"]))
    too_few = len(usable) < len(counts) / 2
    SUCCESS_DEF = "soft" if too_few or no_usable else "exact"
    reason = (f"exact match: {len(usable)} of {len(counts)} groups usable (>= {MIN_PER_GROUP}/{MIN_PER_GROUP} within the cap "
              f"{CALIB_CAP_PER_CAT}/category, {CALIB_CAP_TOTAL} total; pool {len(POOL)}); short groups dropped: "
              f"{short_exact[['category', 'group']].values.tolist()}; categories with no usable group: {no_usable}; "
              + ("-> soft: " + ("fewer than half the groups usable" if too_few else "a category has no usable group")
                 if SUCCESS_DEF == "soft" else "-> exact kept"))
    counts.to_csv(f"{S52}/group_counts.csv", index=False)
    print(counts.to_string(index=False))
    print(f"success rule: {SUCCESS_DEF}\n  {reason}")
    D.decide("llama.success_def", {"rule": SUCCESS_DEF, "soft": "log p(answer) > category pool median OR >= half the digits right"},
             reason, nb=NB)
    log_step("5.2", "success", tables={"group_counts": counts}, summary={"pool": len(POOL), "rule": SUCCESS_DEF})
    '''),

    md("""
    ## Step 5.3: Calibration size and IG steps
    Same procedure as steps 2.1-2.3 on Llama-2 calibration. **Size:** a group that never reaches ≥ 30 successes and
    ≥ 30 failures under the chosen rule within the caps, or would need more than ~1,000 problems, is dropped and
    reported; then per category, the problems up to the point where every remaining answer-size group has ≥ 30/30.
    **IG steps:** on 100 calibration problems, 5 vs 20 steps: per-problem rank correlation of edge scores and overlap
    of AttrSize's top modules at the medium budget (edge-to-module rule "half", module unit, as step 2.3).
    Overlap ≥ 80% and median Spearman ≥ 0.9 → 5 steps, else 20."""),
    code(r'''
    S53 = sdir("5.3", "calib_ig")
    col = f"success_{SUCCESS_DEF}"
    hopeless = hopeless_groups(POOL, col).drop(columns="need").assign(reason=f"would need > {GROUP_MAX} problems")
    dropped = pd.concat([hopeless, short_cells(POOL, col).assign(reason="short at the caps")]).drop_duplicates(["category", "group"])
    keep_rows = ~POOL.set_index(["category", "group"]).index.isin(dropped.set_index(["category", "group"]).index)
    CALIB = trim_calibration(POOL[keep_rows], col) if keep_rows.any() else POOL.iloc[:0]
    CALIB = CALIB.assign(success=CALIB[col]).reset_index(drop=True)
    CALIB.to_csv(f"{S53}/calibration_used.csv", index=False)
    if CALIB.empty and not OVERRIDE_NEGATIVE_RESULT:
        raise SystemExit("no answer-size group reaches the success/failure minimum on Llama-2: stop (step 5.3 gate)")
    print(f"calibration size {len(CALIB)}; dropped groups:\n{dropped.to_string(index=False) if len(dropped) else 'none'}")
    D.decide("llama.calib_size", len(CALIB), f"per-category prefix rule (>= {MIN_PER_GROUP}/{MIN_PER_GROUP} per group, "
             f"rule {SUCCESS_DEF}); dropped groups: {dropped[['category', 'group']].values.tolist()}", nb=NB)

    ig_path = f"{S53}/ig_check_{DATA_TAG}.json"
    if os.path.exists(ig_path):
        IG = json.load(open(ig_path))
    else:
        from scipy.stats import spearmanr
        k = max(1, IG_CHECK_N // CALIB["category"].nunique())
        sub = pd.concat([g.sample(min(len(g), k), random_state=0) for _, g in CALIB.groupby("category")])
        res = {}
        for steps in (IG_STEPS_LOW, IG_STEPS_HIGH):
            d = attribution.per_problem_scores(hooked(), sub, f"{TMP_SCORES}/ig{steps}", ig_steps=steps)
            res[steps] = attribution.load_scores(d)
        (S5, edges, ids), (S20, _, _) = res[IG_STEPS_LOW], res[IG_STEPS_HIGH]
        rho = float(np.nanmedian([spearmanr(a, b)[0] for a, b in zip(S5, S20)]))   # median, as step 2.3
        meta = sub.set_index("id").loc[ids].reset_index()
        M = scoring.edge_module_matrix(edges, MODEL_ID, "half")                       # step 2.3: half rule, module unit
        tops = [selection(scoring.module_scores(scoring.edge_scores("attrsize", S, meta), M), BUDGETS["medium"],
                          unit="module").placement for S in (S5, S20)]
        IG = {"rho": rho, "overlap": select.shared(*tops), "n": len(sub)}   # fraction shared, as step 2.3
        IG["ig_steps"] = IG_STEPS_LOW if IG["overlap"] >= IG_OVERLAP_MIN and rho >= IG_RHO_MIN else IG_STEPS_HIGH
        json.dump(IG, open(ig_path, "w"), indent=1)
        for steps in (IG_STEPS_LOW, IG_STEPS_HIGH):
            import shutil; shutil.rmtree(f"{TMP_SCORES}/ig{steps}", ignore_errors=True)
    IG_STEPS = IG["ig_steps"]
    print(IG)
    D.decide("llama.ig_steps", IG_STEPS, f"5 vs 20 steps on {IG['n']} problems: AttrSize medium overlap "
             f"{IG['overlap']:.2f} (>= {IG_OVERLAP_MIN}?), median per-problem Spearman {IG['rho']:.2f} (>= {IG_RHO_MIN}?)", nb=NB)
    log_step("5.3", "calib_ig", tables={"dropped_groups": dropped}, summary={"calib_size": len(CALIB)} | IG)
    '''),

    md("""
    ## Step 5.4: Llama-2 attribution and signal check *(no training)*
    Steps 2.4-2.7 on Llama-2 calibration. Llama-2's graph has ~7-10× more edges, so each problem's full shares go to a
    temp folder on Drive (`big/tmp_scores/calib`; a disconnect resumes from its finished chunks), the success and
    failure circuits are found once from all calibration data (from per-cell sums), and then only the edges in those
    circuits are kept and the temp folder is deleted. **The stability check therefore holds the circuits fixed.**
    **AttrSize** is computed over **all** edges, from per-cell sums of |share| collected during the same pass (the
    full edge list is saved beside `circuits.json`); it has no per-problem rows over all edges, so its own bootstrap
    stability is not computed (n/a). The same is done under the soft rule, free (no new attribution). Faithfulness
    (step 2.5) is measured for each circuit on its own problems (success circuit on successes, failure circuit on
    failures). Signal is real if the definition's top modules have stability ≥ 0.5 and overlap with AttrSize ≤ 0.7
    (guides)."""),
    code(r'''
    S54 = sdir("5.4", "signal")
    circ_path = f"{SCORES_DIR}/circuits.json"
    edges_full_path, attr_path = f"{SCORES_DIR}/edges_full.json", f"{SCORES_DIR}/attrsize_all_edges.npy"
    # Temp folder for the full-graph scores (contract 1.5): Drive (resumes after a disconnect) if it has room for
    # n_calibration x n_edges fp16 shares (x 1.2), else Colab's local disk (a disconnect restarts this step).
    tmp_name = f"calib_{DATA_TAG}"
    tmp = f"{LOCAL_TMP_SCORES}/{tmp_name}" if os.path.exists(f"{LOCAL_TMP_SCORES}/{tmp_name}") else f"{TMP_SCORES}/{tmp_name}"
    if not os.path.exists(circ_path) and not os.path.exists(tmp):
        import shutil
        attribution.ensure_eap()
        from eap.graph import Graph
        need = len(CALIB) * len(Graph.from_model(hooked()).edges) * 2 * 1.2
        free_b = shutil.disk_usage(ROOT).free
        print(f"temp scores need ~{need / 2**30:.1f} GiB (incl. 20% margin); Drive free {free_b / 2**30:.1f} GiB")
        if free_b < need:
            print(f"WARNING: not enough Drive space: temp scores go to {LOCAL_TMP_SCORES} (local disk); "
                  "a disconnect during this step restarts it from scratch")
            tmp = f"{LOCAL_TMP_SCORES}/{tmp_name}"
    print("temp scores folder:", tmp)
    # circuits.json is written only once the circuit-only scores are complete (.pending until then), so a disconnect
    # at any point resumes correctly: with the temp scores still there only the subset is redone, else this step reruns
    pending = f"{circ_path}.pending"
    if not os.path.exists(circ_path):
        if not (os.path.exists(pending) and os.path.exists(tmp)):
            _, sums, abs_sums = attribution.per_problem_scores(hooked(), CALIB, SCORES_DIR, ig_steps=IG_STEPS, tmp_dir=tmp,
                                                               cell_sums=True, abs_sums=True)
            other = "soft" if SUCCESS_DEF == "exact" else "exact"
            sums_by_rule = {SUCCESS_DEF: sums, other: attribution.cell_sums_from_chunks(tmp, CALIB, f"success_{other}")}
            circ_full = {r: scoring.circuits_from_means(scoring.means_from_sums(s), CIRCUIT_FRAC) for r, s in sums_by_rule.items()}
            edges_full = json.load(open(f"{tmp}/edges.json"))
            faith = []   # step 2.5: faithfulness of each circuit on its own problems (chosen rule), on a sample (cost)
            for cat, c in circ_full[SUCCESS_DEF].items():
                for kind, succ in (("success", True), ("failure", False)):
                    sub = CALIB[(CALIB.category == cat) & (CALIB.success == succ)]
                    sub = sub.sample(min(len(sub), FAITH_N), random_state=0)
                    faith.append({"category": cat, "circuit": kind, "n": len(sub), "faithfulness":
                                  scoring.faithfulness(hooked(), sub, c[kind], edges_full) if len(sub) else np.nan})
                faith.append({"category": cat, "circuit": "overlap", "n": np.nan,
                              "faithfulness": select.jaccard(c["success"], c["failure"])})
            keep = np.unique(np.concatenate([v for circ in circ_full.values() for c in circ.values() for v in c.values()]))
            os.makedirs(SCORES_DIR, exist_ok=True)
            json.dump(edges_full, open(edges_full_path, "w"))
            np.save(attr_path, scoring.attrsize_from_sums(abs_sums))   # AttrSize over ALL edges
            json.dump({"keep": keep.tolist(), "n_edges_full": len(edges_full), "faithfulness": faith, "tmp_scores_dir": tmp,
                       "circuits": {r: {cat: {k: v.tolist() for k, v in c.items()} for cat, c in circ.items()}
                                    for r, circ in circ_full.items()}}, open(pending, "w"))
        attribution.subset_scores(tmp, json.load(open(pending))["keep"], SCORES_DIR)   # then deletes the temp scores
        os.replace(pending, circ_path)
    CIRC = json.load(open(circ_path))
    S, EDGES, IDS = attribution.load_scores(SCORES_DIR)
    META = CALIB.set_index("id").loc[IDS].reset_index()
    CIRC_SUB = {r: scoring.remap_circuits({cat: {k: np.array(v) for k, v in c.items()} for cat, c in circ.items()},
                                          CIRC["keep"]) for r, circ in CIRC["circuits"].items()}
    M = scoring.edge_module_matrix(EDGES, MODEL_ID, MAPPING)                           # kept (circuit) edges
    ATTR_MS = scoring.module_scores(np.load(attr_path),                                 # AttrSize: all edges
                                    scoring.edge_module_matrix(json.load(open(edges_full_path)), MODEL_ID, MAPPING))
    print(f"kept {len(EDGES):,} of {CIRC['n_edges_full']:,} edges ({100 * len(EDGES) / CIRC['n_edges_full']:.1f}%)")
    faith = pd.DataFrame(CIRC["faithfulness"])
    if len(faith):
        print(faith.pivot_table(index="category", columns="circuit", values="faithfulness").round(2).to_string())

    def llama_module_scores(definition, rule):
        """Module scores on the kept edges, circuits held fixed; null z-scores if Pythia used the null.
        AttrSize: over all edges (from full-graph sums; independent of the success rule)."""
        if definition == "attrsize":
            return ATTR_MS
        meta = META.assign(success=META[f"success_{rule}"].astype(bool))
        if USE_NULL:
            return scoring.null_z(S, meta, definition, M, n=NULL_N, circuits_=CIRC_SUB[rule])
        return scoring.module_scores(scoring.edge_scores(definition, S, meta, CIRC_SUB[rule]), M)

    sig_path = f"{S54}/signal_{DATA_TAG}.csv"
    if os.path.exists(sig_path):
        SIG = pd.read_csv(sig_path)
    else:
        rows, amount = [], BUDGETS[LLAMA_BUDGET]
        for rule in ("exact", "soft"):
            if not CIRC_SUB[rule]:   # no answer-size group has both successes and failures under this rule
                rows += [{"rule": rule, "definition": d, "stability": np.nan, "overlap_attrsize": np.nan} for d in DEFS]
                continue
            meta = META.assign(success=META[f"success_{rule}"].astype(bool))
            top_attr = selection(llama_module_scores("attrsize", rule), amount).placement
            for d in DEFS:
                stab = scoring.bootstrap_topk(S, meta, d, M, MODEL_ID, amount, UNIT, circuits_=CIRC_SUB[rule],
                                              n=BOOT_N_STAB_NULL if USE_NULL else BOOT_N_STAB, null=USE_NULL, n_null=NULL_N_BOOT,
                                              ref_null_n=NULL_N_BOOT)   # reference as noisy as the resamples (as NB2)
                top = selection(llama_module_scores(d, rule), amount).placement
                rows.append({"rule": rule, "definition": d, "stability": round(stab, 3),
                             "overlap_attrsize": round(select.shared(top, top_attr), 3)})   # fraction shared, as step 2.7
            rows.append({"rule": rule, "definition": "attrsize", "stability": np.nan, "overlap_attrsize": 1.0})
        SIG = pd.DataFrame(rows)
        SIG.to_csv(sig_path, index=False)
    print(SIG.to_string(index=False), "\n(circuits held fixed for the stability check; AttrSize stability n/a: "
          "computed over all edges from full-graph sums, no per-problem rows to resample)")
    r = SIG[(SIG.rule == SUCCESS_DEF) & (SIG.definition == PY_DEF)].iloc[0]
    SIGNAL_OK = bool(r.stability >= STABILITY_MIN and r.overlap_attrsize <= ATTRSIZE_OVERLAP_MAX)
    D.decide("llama.signal_ok", SIGNAL_OK, f"{PY_DEF} under {SUCCESS_DEF}: stability {r.stability} (>= {STABILITY_MIN}), "
             f"overlap with AttrSize {r.overlap_attrsize} (<= {ATTRSIZE_OVERLAP_MAX}); circuits held fixed; "
             f"soft-rule rows in {sig_path}", nb=NB)
    ms = pd.DataFrame({"module": [m.name for m in models.adapter_modules(MODEL_ID)],
                       "layer": [m.layer for m in models.adapter_modules(MODEL_ID)],
                       "kind": [m.kind for m in models.adapter_modules(MODEL_ID)]})
    for d in DEFS + ["attrsize"]:
        ms[d] = llama_module_scores(d, SUCCESS_DEF)
    ms.to_csv(f"{S54}/module_scores_{SUCCESS_DEF}.csv", index=False)   # handed over (update collaborator, NB6)
    log_step("5.4", "signal", tables={"signal": SIG, "faithfulness": faith},
             summary={"signal_ok": SIGNAL_OK, "tmp_scores_dir": CIRC.get("tmp_scores_dir")})
    drop_hooked()
    '''),

    md("""
    ## Step 5.5: CircuitLoRA on Llama-2
    *(Path A only.)* CircuitLoRA's recipe, unchanged, as in step 4.1: rank-2 LoRA fine-tune on Llama-2 train, circuits
    before and after on a ~1,000-problem category-balanced subsample of the full Llama-2 calibration pool (step 5.2's
    labelled pool, top-ups included; authors' metric and corruption), layers ranked by edge change; its top 1/2/5
    whole layers are its sets. The "before" and "after" models are loaded identically (HF model in bf16 on the GPU,
    then the hooked model in `ATTR_DTYPE`); the rank-2 LoRA is merged in fp32 before the cast."""),
    code(r'''
    if PATH != "A":
        print("path B: skipped (no training)")
    else:
        S55 = sdir("5.5", "circuitlora")
        res_path = f"{S55}/circuitlora_layers_{DATA_TAG}.json"   # tied to the Llama-2 data
        if os.path.exists(res_path):
            CL = json.load(open(res_path))
        else:
            all_r2 = {m.name: CL_FT_RANK for m in models.adapter_modules(MODEL_ID)}
            ft = run_cfg("5.5_circuitlora_ft", "circuitlora_ft_r2", all_r2, CL_FT_LR, CL_FT_SEED, None,
                         eval_csv=VAL_CSV, eval_split="validation")
            paths, faith = {}, {}
            for name in ("before", "after"):
                # Both models loaded the same way: HF model in bf16 on the GPU -> load_hooked(hf_model=...) -> ATTR_DTYPE.
                # "after": one fp32 copy on CPU, rank-2 LoRA merged in fp32, then cast to bf16 in place and moved.
                if name == "before":
                    hf = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).to(DEV)
                else:
                    hf = load_run_model(ft, merge=True).to(torch.bfloat16).to(DEV)
                free()
                hk = attribution.load_hooked(MODEL_ID, hf_model=hf, dtype=ATTR_DTYPE)
                paths[name], faith[name] = attribution.circuitlora_circuit(hk, POOL[data.COLUMNS], f"circuitlora_{name}",
                                                                           CIRCUIT_DIR, n=CL_CALIB_N)
                del hk, hf
                free()
            CL = dict(ranking=scoring.circuitlora_layer_ranking(paths["before"], paths["after"], MODEL_ID),
                      faithfulness=faith, ft_run_id=ft["run_id"], ft_val_acc=float(ft["acc"]), circuits=paths)
            json.dump(CL, open(res_path, "w"), indent=1)
        print("CircuitLoRA layer ranking on Llama-2:", CL["ranking"], "| faithfulness:", CL["faithfulness"])
        D.decide("llama.circuitlora_layers", CL["ranking"], f"faithfulness {CL['faithfulness']}; rank-2 run "
                 f"{CL['ft_run_id']} (validation acc {CL['ft_val_acc']:.1f})", nb=NB)
        log_step("5.5", "circuitlora", tables={"layer_ranking": pd.DataFrame({"layer": CL["ranking"]})},
                 summary={f"faithfulness_{k}": v for k, v in CL["faithfulness"].items()})
    '''),

    md("""
    ## Step 5.6: Learning rate and definition re-check
    *(Path A only.)* Train on Llama-2 train, score on Llama-2 **validation**. **Learning rate:** 3 rates × 1 random
    placement at the step-1.5 budget; best accuracy wins, and within 0.5 points the rate closer to 4e-4 (step 3.1).
    **Definition:** Pythia's top two definitions × 2 seeds; best average wins, and within 1.5 points Pythia's winner is
    kept (step 3.3). If Pythia's winner loses, the runner-up is used and we report the best definition as model-specific."""),
    code(r'''
    if PATH != "A":
        print("path B: skipped (no training)")
    else:
        S56 = sdir("5.6", "lr_definition")
        AMOUNT = BUDGETS[LLAMA_BUDGET]
        rnd = budget.fill_budget(budget.random_ranking(MODEL_ID, UNIT, RANDOM_SEED_BASE), AMOUNT, MODEL_ID, RANK, UNIT)
        lr_rows = [run_cfg("5.6_lr", "random", rnd.placement, lr, 0, LLAMA_BUDGET, eval_csv=VAL_CSV,
                           eval_split="validation") for lr in LRS]
        lr_acc = {lr: float(r["acc"]) for lr, r in zip(LRS, lr_rows)}
        best = max(lr_acc.values())
        LR = min([lr for lr, a in lr_acc.items() if best - a <= LR_TIE], key=lambda lr: abs(np.log(lr / LR_CENTER)))
        D.decide("llama.lr", LR, f"validation acc per lr {lr_acc}; best within {LR_TIE} points, closest to {LR_CENTER}", nb=NB)

        def_sets = {d: selection(llama_module_scores(d, SUCCESS_DEF), AMOUNT).placement for d in dict.fromkeys([PY_DEF, PY_RUNNER_UP])}
        def_acc = {}
        for d, p in def_sets.items():
            twin = next((e for e in def_acc if def_sets[e] == p), None)   # identical sets are trained once
            def_acc[d] = def_acc[twin] if twin else float(np.mean(
                [run_cfg("5.6_definition", f"contrast_{d}", p, LR, s, LLAMA_BUDGET, eval_csv=VAL_CSV,
                         eval_split="validation")["acc"] for s in DEF_SEEDS]))
        winner = max(def_acc, key=def_acc.get)
        LLAMA_DEF = PY_DEF if def_acc[winner] - def_acc[PY_DEF] <= DEF_TIE else winner
        pd.DataFrame([{"lr": k, "val_acc": v} for k, v in lr_acc.items()]).to_csv(f"{S56}/lr.csv", index=False)
        pd.DataFrame([{"definition": k, "val_acc": v} for k, v in def_acc.items()]).to_csv(f"{S56}/definition.csv", index=False)
        print(f"lr {LR} ({lr_acc}); definition {LLAMA_DEF} ({def_acc})")
        if LLAMA_DEF != PY_DEF:
            print(f"NOTE: Pythia's winner '{PY_DEF}' loses on Llama-2: the best definition is model-specific.")
        D.decide("llama.definition", LLAMA_DEF, f"validation acc (mean of {len(DEF_SEEDS)} seeds) {def_acc}; "
                 f"within {DEF_TIE} points of Pythia's winner '{PY_DEF}' keeps it", nb=NB)
        log_step("5.6", "lr_definition", tables={"lr": pd.DataFrame([{"lr": k, "val_acc": v} for k, v in lr_acc.items()]),
                                                 "definition": pd.DataFrame([{"definition": k, "val_acc": v}
                                                                             for k, v in def_acc.items()])})
    '''),

    md("""
    ## Step 5.7: Test
    *(Path A only.)* Train on Llama-2 train, score once on Llama-2 **test**: ContrastLoRA (Llama-2's definition),
    CircuitLoRA (its top layers at this budget), AttrSize and Random (new placement per seed) × 3 seeds at the step-1.5
    budget, plus an ordinary LoRA reference (rank 16 on all modules) and the untuned model; full fine-tuning only if
    `RUN_FULL_FT`. Same table and headline as Notebook 4 (`results_llama.csv`)."""),
    code(r'''
    if PATH != "A":
        print("path B: skipped (no training)")
    else:
        S57 = sdir("5.7", "test")
        AMOUNT = BUDGETS[LLAMA_BUDGET]
        TEST_SETS = {"contrast": selection(llama_module_scores(LLAMA_DEF, SUCCESS_DEF), AMOUNT).placement,
                     "attrsize": selection(llama_module_scores("attrsize", SUCCESS_DEF), AMOUNT).placement,
                     "circuitlora": budget.fill_budget(CL["ranking"], AMOUNT, MODEL_ID, RANK, "layer").placement}
        assert len(layers_of(TEST_SETS["circuitlora"])) == CL_LAYERS[LLAMA_BUDGET]
        rows = []
        for s in TEST_SEEDS:
            for m in METHODS_57:
                p = TEST_SETS[m] if m != "random" else budget.fill_budget(
                    budget.random_ranking(MODEL_ID, UNIT, RANDOM_SEED_BASE + 100 + s), AMOUNT, MODEL_ID, RANK, UNIT).placement
                rows.append(run_cfg("5.7_test", m, p, LR, s, LLAMA_BUDGET))
            rows.append(run_cfg("5.7_test", f"lora_r{REF_LORA_RANK}",
                                {m.name: REF_LORA_RANK for m in models.adapter_modules(MODEL_ID)}, REF_LORA_LR, s, None))
            if RUN_FULL_FT:
                rows.append(run_cfg("5.7_test", "full_ft", None, FULL_FT_LR, s, None))
        runs = pd.DataFrame(rows)
        U, _ = untuned(TEST_DF, "test")
        table = summarize(runs)
        table["params_pct"] = (100 * table["n_params"] / U["total_params"]).round(4)
        table = pd.concat([pd.DataFrame([{"step": "5.7_test", "method": "untuned", "budget": None,
                                          "acc_mean": round(U["acc"]["acc"], 2), "acc_std": 0.0, "n_params": 0,
                                          "n_seeds": 1, "params_pct": 0.0}]), table], ignore_index=True)
        table.to_csv(f"{OUT}/results_llama.csv", index=False)
        print(table.to_string(index=False))
        head = {"contrast_minus_circuitlora": compare(runs, "contrast", "circuitlora", LLAMA_BUDGET, "5.7_test", TEST_DF),
                "contrast_minus_attrsize": compare(runs, "contrast", "attrsize", LLAMA_BUDGET, "5.7_test", TEST_DF)}
        json.dump(head, open(f"{S57}/headline.json", "w"), indent=1)
        for k, h in head.items():
            print(f"{k} @ {LLAMA_BUDGET}: " + ("predictions unavailable" if h is None else
                  f"{h['diff']:+.2f} points, {h['ci_level']}% CI [{h['ci_low']:+.2f}, {h['ci_high']:+.2f}]; "
                  f"per-seed {[round(x, 2) for x in h['per_seed_diff']]}"))
        cat = per_category(runs)
        cat.to_csv(f"{S57}/per_category.csv", index=False)
        ov = pd.DataFrame([{"a": a, "b": b, "jaccard": round(select.jaccard(TEST_SETS[a], TEST_SETS[b]), 3)}
                           for i, a in enumerate(TEST_SETS) for b in list(TEST_SETS)[i + 1:]])
        ov.to_csv(f"{S57}/overlap.csv", index=False)
        D.decide("llama.headline", head, "ContrastLoRA - CircuitLoRA on Llama-2 test at the step-1.5 budget "
                 "(paired bootstrap over test problems, pooled over seeds)", nb=NB)
        log_step("5.7", "test", tables={"main_table": table, "per_category": cat, "overlap": ov})
    '''),

    md("""
    ## Step 5.8: Freeze the RAFT recipe
    Writes `raft_recipe.json`: every setting ContrastLoRA uses on Llama-2, including the success rule (path B: Pythia's
    frozen choices plus the Llama-2 settings from steps 5.2-5.4). Also two example manifests at RAFT's budget
    (4.19M parameters): ContrastLoRA and a matched Random, each stating rank, alpha and expected parameter count
    (the RAFT rank is the RAFT team's call; the harness defaults to rank 8). 4.19M is not a whole number of Llama-2
    layers (one layer at rank 32 = 2.50M), so RAFT always selects single modules (within half a module of 4.19M), even
    if Notebook 3 froze whole layers; the recipe and manifests record this and the realized parameter count. Each
    manifest is loaded with the harness's own `read_manifest` and `resolve_modules` against a Llama-2 module tree
    built on the meta device, and its trainable parameter count must equal `expected_trainable_parameters`.
    The recipe also carries the signal checks (Pythia, Llama-2) and NB3's negative-test flag for Notebook 6."""),
    code(r'''
    S58 = sdir("5.8", "raft_recipe")
    final_def = D.get("llama.definition", PY_DEF) if PATH == "A" else PY_DEF

    # Selections at RAFT's budget. 4.19M is not a whole number of Llama-2 layers (one layer at rank 32 = 2.50M), so
    # RAFT always selects at the module unit (within half a module of the budget), whatever unit NB3 froze.
    # In SMOKE the stand-in model has no 4.19M budget, so RAFT_BUDGET is scaled to its layer size.
    amount = RAFT_BUDGET if not SMOKE else int(RAFT_BUDGET / models.layer_cost(RAFT_MODEL_ID, 32) * models.layer_cost(MODEL_ID, 32))
    RAFT_UNIT = "module"
    unit_reason = (f"RAFT budget {RAFT_BUDGET:,} is not a whole number of Llama-2 layers (one layer at rank 32 = "
                   f"{models.layer_cost(RAFT_MODEL_ID, 32):,}), so RAFT selection uses the module unit (within half a "
                   f"module of the budget) although NB3 froze unit = {UNIT}")
    sel = {"contrastlora": selection(llama_module_scores(final_def, SUCCESS_DEF), amount, unit=RAFT_UNIT, rank=RAFT_RANK),
           "random": budget.fill_budget(budget.random_ranking(MODEL_ID, RAFT_UNIT, RANDOM_SEED_BASE + 999), amount,
                                        MODEL_ID, RAFT_RANK, RAFT_UNIT)}
    half_module = max(m.cost(RAFT_RANK) for m in models.adapter_modules(MODEL_ID)) / 2
    for name, s_ in sel.items():
        assert abs(s_.params - amount) <= half_module, (name, s_.params, amount)

    _sig = D["signal_ok"]
    recipe = {
        "model_id": RAFT_MODEL_ID, "path": PATH, "unit": UNIT, "definition": final_def, "mapping": MAPPING,
        "use_null": USE_NULL, "null_shuffles": 200, "circuit_frac": CIRCUIT_FRAC,
        "success_rule": D["llama.success_def"], "min_per_group": 30, "ig_steps": IG_STEPS, "attribution_dtype": ATTR_DTYPE,
        "metric": "sum of log p over the answer's tokens, teacher-forced on clean and corrupted runs",
        "storage": "circuit edges only (union of success/failure circuits over categories); stability with circuits "
                   "fixed; AttrSize over all edges from full-graph |share| sums (scoring.attrsize_from_sums)",
        "budget_params": RAFT_BUDGET, "rank": RAFT_RANK, "alpha": 2 * RAFT_RANK,
        "raft_unit": RAFT_UNIT, "raft_unit_reason": unit_reason,
        "raft_realized_params": {k: int(v.params) for k, v in sel.items()},
        "lr": D.get("llama.lr") if PATH == "A" else None,
        "lr_note": None if PATH == "A" else f"no Llama-2 lr (path B); Pythia medium-budget lr was {D['lr_per_budget']['medium']}",
        "pythia_signal_ok": bool(_sig["ok"]) if isinstance(_sig, dict) else bool(_sig),
        "llama_signal_ok": D.get("llama.signal_ok"),
        "negative_test": bool(D["frozen_recipe"].get("negative_test", False)),
        "source": "NB5 step 5.8; decisions.json keys llama.* and NB3 frozen_recipe",
    }
    json.dump(recipe, open(f"{OUT}/raft_recipe.json", "w"), indent=1)
    print(json.dumps(recipe, indent=1, default=str))

    # Example manifests, checked with the RAFT harness's own read_manifest + resolve_modules and PEFT LoraConfig
    # (as its main() builds it) on a module tree built on the meta device (no weights).
    import importlib.util
    from pathlib import Path
    from transformers import AutoConfig
    from peft import LoraConfig, TaskType, get_peft_model
    _spec = importlib.util.spec_from_file_location("raft_harness", RAFT_HARNESS)
    HARNESS = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(HARNESS)
    tree_cfg = AutoConfig.from_pretrained(MODEL_ID)   # Llama-2-7B on Colab; the stand-in in SMOKE

    def harness_trainable(path):
        man = HARNESS.read_manifest(Path(path))
        with torch.device("meta"):
            tree = AutoModelForCausalLM.from_config(tree_cfg)
            mods = HARNESS.resolve_modules(tree, man["target_modules"])
            peft_tree = get_peft_model(tree, LoraConfig(
                r=int(man["rank"]), lora_alpha=int(man["alpha"]), lora_dropout=float(man.get("dropout", 0.0)),
                bias="none", task_type=TaskType.CAUSAL_LM, target_modules=mods,
                # {} not None: the harness's `or None` crashes PEFT 0.22 (LoraModel reads rank_pattern.keys())
                rank_pattern=man.get("rank_pattern") or {}, alpha_pattern=man.get("alpha_pattern") or {}))
        return man, sum(p.numel() for p in peft_tree.parameters() if p.requires_grad)

    for name, s_ in sel.items():
        path = f"{S58}/manifest_{name}.json"
        select.write_manifest(s_, path, MODEL_ID, method=name, dropout=RAFT_DROPOUT,
                              notes=f"NB5 example at RAFT budget {RAFT_BUDGET:,}: {s_.params:,} params realized; "
                                    f"{unit_reason}; rank {RAFT_RANK} is the RAFT team's call")
        man, trainable = harness_trainable(path)
        assert trainable == man["expected_trainable_parameters"], (name, trainable, man["expected_trainable_parameters"])
        print(f"{name}: {len(man['target_modules'])} modules, rank {man['rank']}, alpha {man['alpha']}, "
              f"{trainable:,} trainable in the harness = expected (budget {amount:,})")
    D.decide("llama.raft_recipe", os.path.relpath(f"{OUT}/raft_recipe.json", ROOT), f"path {PATH}; definition {final_def}; success rule "
             f"{D['llama.success_def']['rule']}; RAFT unit module ({unit_reason}); realized params "
             f"{recipe['raft_realized_params']}; manifests in {S58}", nb=NB)
    log_step("5.8", "raft_recipe", tables={"recipe": pd.DataFrame([{"key": k, "value": json.dumps(v, default=str)}
                                                                   for k, v in recipe.items()])})
    '''),
    *summary_cells("nb5", '[f"{OUT}/raft_recipe.json", f"{OUT}/results_llama.csv", f"{OUT}/step5.4_signal/signal.csv", '
                          'f"{OUT}/step5.8_raft_recipe/manifest_contrastlora.json", f"{OUT}/step5.8_raft_recipe/manifest_random.json"]'),
]


# ================================================================== NB6

NB6 = [
    md("""
    # Notebook 6: ContrastLoRA on RAFT (skeleton for the RAFT collaborator)
    *ROADMAP §9.* **Owner: the RAFT collaborator.** This skeleton calls the same library functions as Notebooks 2 and 5,
    with Pythia's frozen recipe from Notebook 3 (path B; Notebook 5 is dropped, D70) and the Llama-2 EAP-IG checked
    on real HotpotQA prompts in R2 below. It ends with module manifests for `RAFT/raft_circuitlora_train_eval.py`; the comparison with
    CircuitLoRA and the RAFT baselines runs in the RAFT pipeline. Cells marked **TODO** need your data or a team
    decision; each section states its decision rule. Problem tables follow plan contract 1.1
    (`id, category, prompt, answer, target, group, corrupt_prompt, success`)."""),
    code(SETUP),

    md("""
    ## R2: Llama-2 EAP-IG check on real HotpotQA prompts *(stand-alone; ROADMAP §0.3, D70)*
    Runs right after the setup cell; needs no other section, no NB5 output and no calibration file. It takes the
    longest few real RAFT-format prompts from `RAFT/calibration/raft_calibration_train32.json` (pushed to Drive by
    `sync.sh push`) and runs the same library calls section 5 uses on the full calibration set: `load_hooked`
    (bf16 weights upcast to fp32, as `ATTR_DTYPE` for section 5, D57; if fp32 runs out of memory, `oom_float32` and
    its peak are recorded and the same checks are retried once in bf16; `dtype_passed` says which ran), `per_problem_scores` (log p of the teacher-forced
    multi-token answer, BOS as the HF tokenizer adds it; cell and |share| sums) into a temp folder, AttrSize from the
    |share| sums, circuits from the cell sums, faithfulness on 1 prompt, `subset_scores` (circuit edges only, fp16 ×
    `SHARE_SCALE`), `load_scores` and the edge-to-module matrix ("half"). IG steps and circuit fraction are the
    library defaults (5 / 0.05), the same values the config sets for section 5. Reports peak GPU memory (or `oom`),
    seconds and tokens per prompt, size on disk, whether scores are finite and non-zero, whether |shares| sum to 1,
    and whether the stored scores match a float32 recomputation (finite, same signs). Locally (SMOKE) pythia-14m
    stands in, so only the wiring is tested.

    **Same inputs as NB6 (D75):** each prompt is rewritten to end at `Final answer:` with no evidence (Martin's
    `to_attr_prompt`, as section 1), target " <answer>", corrupted with Martin's `gold_docs` rule (as section 3); the 3
    longest prompts are used. Success labels alternate (circuits need both kinds). On out-of-memory the error message and
    the failing line are recorded."""),
    code(r'''
    import ast, gc, json, re, shutil, time, traceback
    import numpy as np, pandas as pd, torch
    from lib import data
    R2_MODEL = "meta-llama/Llama-2-7b-hf" if FULL else "EleutherAI/pythia-14m"   # SMOKE: wiring only
    R2_N = 3
    R2_DTYPE = "float32"   # = ATTR_DTYPE in the config (section 5): bf16 weights upcast to fp32 (D57); bf16 retried on OOM
    R2_FILE = (f"{ROOT}/code/RAFT" if FULL else f"{UP}/../RAFT") + "/calibration/raft_calibration_train32.json"
    R2_DIR = f"{ROOT}/big/r2_llama_check"
    shutil.rmtree(R2_DIR, ignore_errors=True)

    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(R2_MODEL)
    ntok = lambda s: len(tk(s, add_special_tokens=False)["input_ids"])
    rows = pd.DataFrame(json.load(open(R2_FILE)))
    rows["gold_titles"] = [ast.literal_eval(g) if isinstance(g, str) else list(g) for g in rows["gold_titles"]]
    rows["prompt"] = [data.to_attr_prompt(h, d, q) for h, d, q, _ in map(data.split_prompt, rows["prompt"])]   # as section 1
    rows["answer"] = rows["answer"].str.strip()
    rows["target"] = " " + rows["answer"]
    rows["n_tok"] = [ntok(p + t) for p, t in zip(rows["prompt"], rows["target"])]

    def lib_ok(r, cp):   # the library's own check: same token count, target tokenized the same after both prompts
        try:
            attribution._target_ids(tk, r["prompt"], r["target"], cp)
            return True
        except AssertionError:
            return False

    cps = data.gold_docs_corruptions(tk, list(rows["prompt"]), list(rows["answer"]), list(rows["gold_titles"]), seed=0)   # as section 3
    rows["corrupt_prompt"] = [cp if cp is not None and lib_ok(r, cp) else None for cp, (_, r) in zip(cps, rows.iterrows())]
    probe = rows.dropna(subset=["corrupt_prompt"]).nlargest(R2_N, "n_tok").reset_index(drop=True)
    probe = probe.assign(corrupt_answer="", category="hotpotqa", group="all", success=[i % 2 == 0 for i in range(len(probe))])
    print(f"{rows['corrupt_prompt'].notna().sum()}/{len(rows)} prompts corruptible; using tokens {probe['n_tok'].tolist()}")
    assert len(probe) >= 2, "R2 needs >= 2 corruptible prompts (circuits need a success and a failure): revise corrupt()"

    report = {"model": R2_MODEL, "ig_steps": attribution.IG_STEPS, "circuit_frac": attribution.CIRCUIT_EDGE_FRAC,
              "prompt_tokens": probe["n_tok"].tolist()}
    for dt in [R2_DTYPE, "bfloat16"]:   # fp32 as section 5; once more in bf16 if fp32 runs out of memory
        shutil.rmtree(R2_DIR, ignore_errors=True)
        hooked, stage = None, "load"
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()   # fresh peak per dtype (includes the load)
        try:
            hooked = attribution.load_hooked(R2_MODEL, dtype=dt, weights_dtype="bfloat16")
            attribution.ensure_eap()   # one-time clone on a fresh runtime, kept out of the timing
            stage = "attribution"
            t0 = time.time()
            _, sums, abs_sums = attribution.per_problem_scores(hooked, probe, f"{R2_DIR}/circuit", ig_steps=attribution.IG_STEPS,
                                                               tmp_dir=f"{R2_DIR}/full", cell_sums=True, abs_sums=True, batch_size=1)
            sec = (time.time() - t0) / len(probe)
            disk = lambda d: sum(os.path.getsize(f"{d}/{f}") for f in os.listdir(d) if f.startswith("chunk_")) / len(probe) / 2**20
            S_full, edges, _ = attribution.load_scores(f"{R2_DIR}/full")
            mb_full = disk(f"{R2_DIR}/full")
            report[f"attribution_fit_{dt}"] = {"sec_per_prompt": round(sec, 1), "mb_per_prompt_full": round(mb_full, 4)}   # kept even if a check OOMs
            stage = "checks"   # round trip, faithfulness: an OOM here means attribution itself fit in this dtype
            from eap.graph import Graph   # float32 shares of the first prompt, recomputed, for the storage round trip
            raw = attribution._raw_scores(hooked, Graph.from_model(hooked), probe.iloc[:1], attribution.IG_STEPS, batch_size=1)[0]
            ref = raw / np.abs(raw).sum()
            attr = scoring.attrsize_from_sums(abs_sums)
            circ = scoring.circuits_from_means(scoring.means_from_sums(sums), attribution.CIRCUIT_EDGE_FRAC)
            keep = np.unique(np.concatenate([v for c in circ.values() for v in c.values()]))
            faith = scoring.faithfulness(hooked, probe.iloc[:1], circ["hotpotqa"]["success"], edges, batch_size=1)
            attribution.subset_scores(f"{R2_DIR}/full", keep, f"{R2_DIR}/circuit")
            S_c, edges_c, _ = attribution.load_scores(f"{R2_DIR}/circuit")
            M = scoring.edge_module_matrix(edges_c, R2_MODEL, "half")
            big = np.abs(ref) > 1e-6   # signs compared on shares > 1e-6 (tinier ones can flip with recomputation noise)
            report |= {
                "sec_per_prompt": round(sec, 1), "n_edges": len(edges), "n_circuit_edges": len(edges_c),
                "mb_per_prompt_full": round(mb_full, 4), "mb_per_prompt_circuit": round(disk(f"{R2_DIR}/circuit"), 4),
                "finite": bool(np.isfinite(S_full).all() and np.isfinite(raw).all()),
                "nonzero_per_prompt": (np.abs(S_full) > 0).sum(1).tolist(),
                "abs_share_sum_per_prompt": np.abs(S_full).sum(1).round(4).tolist(),   # should be ~1
                "roundtrip_max_abs_err": float(np.abs(S_full[0] - ref).max()),
                "roundtrip_same_sign_frac": float((np.sign(S_full[0][big]) == np.sign(ref[big])).mean()),
                "subset_matches_full": bool(np.array_equal(S_c, S_full[:, keep])),
                "attrsize_finite": bool(np.isfinite(attr).all() and len(attr) == len(edges)),
                "edge_module_matrix_shape": list(M.shape), "edge_module_matrix_nnz": int(M.nnz),
                "faithfulness_1prompt": float(faith),
            }
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if not isinstance(e, torch.cuda.OutOfMemoryError) and "out of memory" not in str(e).lower():
                raise
            report[f"oom_{dt}"] = True
            report[f"oom_stage_{dt}"] = stage   # load / attribution / checks
            report[f"oom_msg_{dt}"] = str(e)[:500]
            report[f"oom_where_{dt}"] = [l.strip() for l in traceback.format_exc().splitlines() if l.strip().startswith("File")][-4:]
        finally:
            report[f"peak_gpu_gib_{dt}"] = round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None
            del hooked
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if not report.get(f"oom_{dt}"):
            report["dtype_passed"] = dt
            break
    print(json.dumps(report, indent=1))
    ok = ("dtype_passed" in report and report["finite"] and min(report["nonzero_per_prompt"]) > 0 and report["subset_matches_full"]
          and np.allclose(report["abs_share_sum_per_prompt"], 1, atol=0.01) and report["roundtrip_same_sign_frac"] > 0.999
          and report["attrsize_finite"] and report["edge_module_matrix_nnz"] > 0 and np.isfinite(report["faithfulness_1prompt"]))
    print("R2 check:", "PASS" if ok else "FAIL (see report)")
    os.makedirs(f"{ROOT}/outputs/nb6_raft", exist_ok=True)
    json.dump(report | {"ok": bool(ok)}, open(f"{ROOT}/outputs/nb6_raft/r2_llama_check.json", "w"), indent=1)
    '''),
    code(r'''
    # §0.1 Config: Pythia's frozen recipe (NB3), and RAFT-side constants. NB5 is dropped (D70): path B (ROADMAP §8),
    # RAFT uses Pythia's frozen choices; the RAFT-side values are set here.
    import ast, hashlib, json, re, string, time
    from collections import Counter
    import numpy as np, pandas as pd, torch, wandb
    SMOKE = not FULL
    # R4 (ROADMAP §0.4 B2): "meta-llama/Llama-2-7b-hf" (§0.4 B) or "EleutherAI/pythia-1.4b-deduped" (Pythia on RAFT, after the gate)
    MODEL_ID = "meta-llama/Llama-2-7b-hf"
    if SMOKE:
        MODEL_ID = "EleutherAI/pythia-14m"              # SMOKE: wiring only (as R2); runs the Pythia settings
    FAMILY = "llama" if models.family(MODEL_ID) == "llama" else "pythia"
    SUFFIX = "" if FAMILY == "llama" else "_pythia"     # Pythia outputs, scores and decisions never overwrite Llama's
    NB, NB_DIR = "nb6", f"nb6_raft{SUFFIX}"
    D.require("frozen_recipe", "signal_ok", "unit", "mapping", "use_null")
    if "module_analysis" not in D.data:   # R1 sets the RAFT unit (D70); don't guess it
        raise decisions.MissingDecision("NB4 step 4.7 (R1) has not run: decisions.json has no 'module_analysis' "
                                        "(its 'recommended_unit' sets NB6's selection unit). Run NB4 step 4.7 first.")
    _FR, _sig, _R1 = D["frozen_recipe"], D["signal_ok"], D["module_analysis"]
    RANK = 32                                           # fixed by §0.4 B (Martin's manifests); stated in every manifest
    RECIPE = {"model_id": MODEL_ID, "unit": _FR["unit"], "definition": _FR["definition"],
              "mapping": _FR["mapping"], "use_null": _FR["use_null"], "circuit_frac": _FR["circuit_frac"],
              "null_shuffles": 200, "min_per_group": 30, "attribution_dtype": "float32",   # fp32 for Llama-2 and Pythia
              # Llama: 4,194,304 = standard LoRA (rank 8, q/v, 32 layers) = q/v in 8 layers at rank 32 (Martin's manifests).
              # Pythia: one rank-32 layer, all 4 module types (1,048,576 on Pythia-1.4B, 0.07%; §0.4 B2).
              "budget_params": 4_194_304 if FAMILY == "llama" else models.layer_cost(MODEL_ID, RANK),
              "rank": RANK, "pythia_signal_ok": bool(_sig["ok"]) if isinstance(_sig, dict) else bool(_sig),
              "llama_signal_ok": None, "negative_test": bool(_FR.get("negative_test", False)),
              "source": "NB3 frozen_recipe (path B; NB5 dropped, D70)"}
    # Success rule (section 4), TODO (Jaden): "f1" = token F1 >= F1_MIN; "exact" (too rare: 4% EM on Llama-2);
    # "soft" = log p above the category median OR F1 >= 0.5: ~50/50 by construction (a relative, median split), so
    # never use "soft" for the B2 Pythia gate (§0.4 B2: >= ~5% successes).
    SUCCESS_RULE = "f1"
    F1_MIN = 0.5            # TODO (Jaden): token F1 threshold for "f1"
    IG_STEPS = 5            # TODO (Jaden): Pythia's 5 steps (step 2.4); NB5's 5-vs-20 check on Llama-2 was dropped (D70), unchecked
    RAFT_BUDGET = RECIPE["budget_params"]               # §9 section 6
    RAFT_DROPOUT = 0.05                                 # §9 section 7: RAFT's reference LoRA dropout, same for every method (D56)
    # TODO (team): "qv" is the team choice for Llama (§0.4 B): the module space of Martin's CircuitLoRA/Random manifests
    # and of the rank-8 q/v LoRA baseline. Pythia has fused attention (no q/v): all 4 module types (§0.4 B2).
    MODULE_SPACE = "qv" if FAMILY == "llama" else "all"
    MAX_CONTEXT = 4096 if FAMILY == "llama" else 2048   # Llama-2 / Pythia context (tokens)
    MAX_NEW_TOKENS = 32                                 # section 4: TODO max answer length
    MIN_PER_GROUP = 3 if SMOKE else RECIPE["min_per_group"]   # §9 section 4: >= 30 successes and >= 30 failures per category
    CORRUPTION_MIN_OK = 0.90                            # §9 section 3: keep the first rule that works for >= 90% of questions
    _R2 = f"{ROOT}/outputs/nb6_raft/r2_llama_check.json"
    ATTR_DTYPE = ((json.load(open(_R2)).get("dtype_passed") or "bfloat16") if os.path.exists(_R2) else "bfloat16") \
        if FAMILY == "llama" and FULL else "float32"     # Llama: the dtype R2 found to fit (D75); Pythia: fp32 as NB2
    NULL_N = RECIPE.get("null_shuffles", 200)           # step 2.6 (bootstrap resamples: lib.scoring defaults, step 2.7)
    STABILITY_MIN, ATTRSIZE_OVERLAP_MAX = 0.5, 0.7      # step 2.7 guides
    FAITH_N = 4 if SMOKE else 50                        # step 2.5: problems per circuit for faithfulness (cost)
    ATTR_PER_CLASS = 5 if SMOKE else 40                 # D77: attribute <= 40 successes + <= 40 failures per cell (~50 s/prompt)
    RANDOM_SEEDS = [6000, 6001, 6002]                   # 3 matched Random sets (§0.4 B: random placements vary)
    # Calibration questions (TODO Jaden): JSON (a list of rows, like RAFT/calibration/raft_calibration_train32.json) or CSV,
    # with id, prompt (the RAFT prompt, ending in "Evidence:\n"), answer, gold_titles (a list; a stringified list in CSV is
    # parsed) and category (HotpotQA's `type`, bridge/comparison; Jaden re-pulls it). HotpotQA *training* questions only.
    CALIB_FILE = f"{ROOT}/raft/calibration.json"
    RAFT_DIR = f"{ROOT}/code/RAFT" if FULL else f"{UP}/../RAFT"   # pushed to Drive by sync.sh push
    # 128 training / 25 pilot / 200 test IDs (from RAFT/results/raft/lora_run_config_and_provenance.json and
    # expanded_eval_200_v1.manifest.json). TODO (Jaden): when the expanded ~1,000-question test set exists (the old 200
    # kept as a subset, same selection rule, HotpotQA validation), add its ID file to exclude_ids/ (picked up automatically).
    import glob
    EXCLUDE_FILES = sorted(glob.glob(f"{RAFT_DIR}/calibration/exclude_ids/*.json"))   # every ID list in that folder
    assert {os.path.basename(p) for p in EXCLUDE_FILES} >= {"train128_ids.json", "pilot25_ids.json", "test200_ids.json"}, EXCLUDE_FILES
    OUT = f"{ROOT}/outputs/{NB_DIR}"
    SCORES_DIR = f"{ROOT}/big/scores/raft_calib{SUFFIX}"
    TMP_SCORES = f"{ROOT}/big/tmp_scores"               # full-graph scores on Drive (resume after a disconnect)
    os.makedirs(OUT, exist_ok=True)
    print(json.dumps(RECIPE, indent=1))
    '''),
    code(r'''
    # §0.2 Prerequisites (decisions.json keys: checked at the top of the config cell)
    MAPPING, USE_NULL, DEFINITION = RECIPE["mapping"], RECIPE["use_null"], RECIPE["definition"]
    UNIT = _R1["recommended_unit"]   # R1, NB4 step 4.7 (D70)
    UNIT_REASON = (f"NB4 step 4.7 (R1): module 'differ' {_R1['medium_module_differ']:.2f} vs layer 'differ' "
                   f"{_R1['medium_layer_differ']:.2f} at medium; modules if within 1.5")
    print(f"selection unit on RAFT: {UNIT} (NB3 froze {RECIPE['unit']}): {UNIT_REASON}")
    ALLOWED = None if MODULE_SPACE == "all" else {"q", "v"}
    SPACE = [m for m in models.adapter_modules(MODEL_ID) if ALLOWED is None or m.kind in ALLOWED]

    def log_section(n, slug, tables=None, summary=None):
        run = train.wb_init(group=NB_DIR, job_type=f"section{n}_{slug}", name=f"{NB}-{n}-{slug}", tags=[FAMILY, slug], reinit="finish_previous")
        for k, df in (tables or {}).items():
            run.log({k: wandb.Table(dataframe=df.reset_index(drop=True).astype(str))})
        if summary:
            run.summary.update(summary)
        run.finish()
    '''),

    md("""
    ## 1. Load the calibration file
    HotpotQA **training** questions only, none of them among the 128 training / 25 pilot / 200 test questions (ID lists
    in `RAFT/calibration/exclude_ids/`); JSON or CSV, one row each with `id, prompt, answer, gold_titles, category`
    (`category` = HotpotQA's `type`; the category split is yours). Each RAFT prompt is rewritten into Martin's
    attribution format (`to_attr_prompt`: documents + question + `Final answer:`, no evidence), so the next tokens are
    the answer; `target = " " + answer`. We add the answer-size `group` (here: split at the category's median answer
    token length; **TODO** if you prefer another split) and check that every prompt fits the model's context."""),
    code(r'''
    calib = (pd.DataFrame(json.load(open(CALIB_FILE))) if CALIB_FILE.endswith(".json")   # TODO: provide the file
             else pd.read_csv(CALIB_FILE, dtype=str, keep_default_na=False))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    assert {"id", "prompt", "answer", "gold_titles", "category"} <= set(calib.columns), calib.columns
    calib["id"] = calib["id"].astype(str)
    calib["gold_titles"] = [ast.literal_eval(g) if isinstance(g, str) else list(g) for g in calib["gold_titles"]]
    missing = [p for p in EXCLUDE_FILES if not os.path.exists(p)]
    assert not missing, f"id lists needed to keep training/pilot/test questions out of calibration are missing: {missing}"
    excluded = set().union(*[set(json.load(open(p))) for p in EXCLUDE_FILES])   # TODO: id lists
    n0 = len(calib)
    calib = calib[~calib["id"].isin(excluded)].reset_index(drop=True)   # never calibrate on training/pilot/test questions
    print(f"dropped {n0 - len(calib)} training/pilot/test questions from calibration; {len(calib)} left")
    parts = [data.split_prompt(p) for p in calib["prompt"]]   # Martin's format (lib/data.py, from commit 6f5cae2)
    assert all(e.startswith("Evidence:") for *_, e in parts), "expected RAFT prompts ending in 'Evidence:'"
    calib["prompt"] = [data.to_attr_prompt(h, d, q) for h, d, q, _ in parts]   # ... Question: Q\nFinal answer:
    calib["target"] = " " + calib["answer"].str.strip()
    n_ctx = [len(tok(p)["input_ids"]) + MAX_NEW_TOKENS for p in calib["prompt"]]   # prompt + section 4's generation
    assert max(n_ctx) <= MAX_CONTEXT, f"{sum(n > MAX_CONTEXT for n in n_ctx)} prompts exceed {MODEL_ID}'s {MAX_CONTEXT} tokens"
    print(f"prompt tokens + {MAX_NEW_TOKENS}: max {max(n_ctx)} (context {MAX_CONTEXT})")
    calib["n_answer_tokens"] = [len(evaluate.target_ids(tok, p, t)[1]) for p, t in zip(calib["prompt"], calib["target"])]
    med = calib.groupby("category")["n_answer_tokens"].transform("median")
    calib["group"] = np.where(calib["n_answer_tokens"] <= med, "small", "large")   # TODO: your group split
    print(calib.groupby(["category", "group"]).size().to_string())
    log_section(1, "calibration", tables={"counts": calib.groupby(["category", "group"]).size().rename("n").reset_index()})
    '''),

    md("""
    ## 2. Load the model for attribution
    Memory and time on real prompts are checked in R2 (top of this notebook); here the model is loaded for section 5
    and R2's seconds per prompt give a rough time estimate for the calibration file. **If R2 ran out of memory:**
    shorten distractor documents in **calibration prompts only** (scores are already stored for circuit edges only)."""),
    code(r'''
    hooked = attribution.load_hooked(MODEL_ID, dtype=ATTR_DTYPE, weights_dtype="bfloat16")   # Llama: RAFT's bf16 weights (D57); Pythia: fp32
    R2_PATH = f"{ROOT}/outputs/nb6_raft/r2_llama_check.json"   # R2 is a Llama-2 check
    R2 = json.load(open(R2_PATH)) if FAMILY == "llama" and os.path.exists(R2_PATH) else {}
    if R2.get("sec_per_prompt"):
        print(f"estimated {R2['sec_per_prompt'] * len(calib) / 3600:.1f} h for {len(calib)} problems (R2: {R2['sec_per_prompt']} s/prompt)")
    '''),

    md("""
    ## 3. Corruption rule for HotpotQA
    Candidates, in order: **(a) gold_docs** (Martin's rule, the one his CircuitLoRA circuits use, so both methods
    use the same clean/corrupted pairs): each gold document's text is replaced by distractor text of the same token
    length (`data.gold_docs_corruptions`, ported from `RAFT/circuit_analysis/raft_circuitlora_eap.ipynb` cell 4,
    commit 6f5cae2); titles and the answer stay the same, so the pair asks "has the evidence" vs "doesn't".
    **(b) entity**: every whole-word mention of the answer replaced by another calibration answer of the same token
    length. A corruption must pass the library's own check (`attribution._target_ids`): the same prompt token count,
    and the target tokenized identically after both prompts. The corrupted answer is not needed (the log-prob metric
    teacher-forces the correct target on both runs), so it is left empty. **Keep the first rule that works for ≥ 90%
    of questions**; questions it fails on are dropped."""),
    code(r'''
    def n_tok(text):
        return len(tok(text, add_special_tokens=False)["input_ids"])

    def lib_ok(row, cp):   # the library's check: same token count, target tokenized the same after both prompts
        try:
            attribution._target_ids(tok, row["prompt"], row["target"], cp)
            return True
        except AssertionError:
            return False

    POOL_ANSWERS = list(dict.fromkeys(calib["answer"].str.strip()))

    def corrupt_entity(row):
        """(b) Replace every whole-word mention of the answer with another calibration answer of the same token length.
        TODO: restrict to the gold paragraph and to entities of the same type if your prompts make that possible."""
        ans = row["answer"].strip()
        pat = rf"\b{re.escape(ans)}\b"
        if not re.search(pat, row["prompt"]):
            return None
        rng = np.random.default_rng(int(hashlib.sha1(row["id"].encode()).hexdigest()[:8], 16))
        for other in rng.permutation(POOL_ANSWERS):
            if other != ans and n_tok(other) == n_tok(ans):
                cp = re.sub(pat, lambda _: other, row["prompt"])
                if lib_ok(row, cp):
                    return cp, other
        return None

    def rule_gold_docs(df):
        cps = data.gold_docs_corruptions(tok, list(df["prompt"]), list(df["answer"]), list(df["gold_titles"]), seed=0)
        return [(cp, "") if cp is not None and lib_ok(r, cp) else None for cp, (_, r) in zip(cps, df.iterrows())]

    def rule_entity(df):
        return [corrupt_entity(r) for _, r in df.iterrows()]

    corr_report = []
    for name, fn in (("gold_docs", rule_gold_docs), ("entity", rule_entity)):
        res = fn(calib)
        ok = np.mean([x is not None for x in res])
        corr_report.append({"rule": name, "ok_frac": ok})
        print(f"{name}: works for {100 * ok:.1f}% of questions")
        if ok >= CORRUPTION_MIN_OK:
            keep = [x is not None for x in res]
            calib = calib[keep].assign(corrupt_prompt=[x[0] for x in res if x is not None],
                                       corrupt_answer=[x[1] for x in res if x is not None]).reset_index(drop=True)
            CORRUPTION = name
            break
    else:
        raise SystemExit("no corruption rule works for >= 90% of questions: revise the rules (section 3)")
    print("corruption rule:", CORRUPTION, "| questions kept:", len(calib))
    log_section(3, "corruption", tables={"rules": pd.DataFrame(corr_report)})
    '''),

    md("""
    ## 4. Success labels
    The base model answers each attribution prompt greedily (it ends at `Final answer:`; `evaluate.predict` cuts the
    answer at the first newline), scored as in the RAFT harness (`normalize` / `f1` of `RAFT/raft_circuitlora_train_eval.py`).
    The rule set in the config (`SUCCESS_RULE`, default "f1"; **TODO** Jaden): **f1** = token F1 ≥ `F1_MIN` (0.5);
    **exact** = normalized exact match (rare: 4% on Llama-2); **soft** = the correct answer's log-probability above its
    category's median, or token F1 ≥ 0.5 (Pythia's soft rule with F1 standing in for "half the digits right"). "soft" is a
    relative, median split, so it gives ~50/50 by construction: never use it for the B2 Pythia gate. Every (category, answer-size group) cell needs ≥ 30 successes and ≥ 30 failures in the labelled pool;
    a cell short of that is dropped and flagged (NB2's rule). **Big pool, small attributed subset (D77):** labelling is
    cheap (generation only), attribution costs ~50 s per prompt (R2), so label a large pool and attribute at most
    `ATTR_PER_CLASS` (40) successes and 40 failures per cell, drawn with a fixed seed (≤ 320 prompts for 4 cells ≈ 4.5 h).
    The subset is saved as `calibration_attributed.csv`. Note: AttrSize then sees a ~50/50 success/failure mix, not
    the natural one (on Pythia every calibration problem was attributed). Predictions and log-probabilities are saved to
    `calibration_labelled.csv` and reused on a re-run if the questions are unchanged (labels are recomputed)."""),
    code(r'''
    # normalize / f1: copied from the RAFT harness, RAFT/raft_circuitlora_train_eval.py (commit bc509b3, unchanged at 6f5cae2),
    # so success here is scored exactly as RAFT's evaluation scores answers.
    def normalize(text):
        text = text.lower()
        text = "".join(ch for ch in text if ch not in set(string.punctuation))
        text = re.sub(r"\b(a|an|the)\b", " ", text)
        return " ".join(text.split())

    def f1(pred, gold):
        p, g = normalize(pred).split(), normalize(gold).split()
        if not p or not g: return float(p == g)
        common = sum((Counter(p) & Counter(g)).values())
        if not common: return 0.0
        return 2 * (common / len(p)) * (common / len(g)) / ((common / len(p)) + (common / len(g)))

    labelled_path = f"{OUT}/calibration_labelled.csv"
    old = pd.read_csv(labelled_path, dtype=str, keep_default_na=False) if os.path.exists(labelled_path) else None
    if old is not None and set(old["id"]) == set(calib["id"]):   # same questions: reuse the predictions and log p
        old = old.set_index("id").loc[calib["id"]]
        calib["pred"], calib["logprob"] = old["pred"].to_numpy(), old["logprob"].astype(float).to_numpy()
        print("reusing predictions from", labelled_path)
    else:
        from transformers import AutoModelForCausalLM
        dt = torch.float16 if FAMILY == "llama" else torch.float32   # Pythia: fp32, as in NB1-NB4
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dt).to("cuda" if torch.cuda.is_available() else "cpu")
        calib["pred"] = evaluate.predict(model, tok, list(calib["prompt"]), max_new_tokens=MAX_NEW_TOKENS, batch_size=4)
        calib["logprob"] = evaluate.answer_logprob(model, tok, list(calib["prompt"]), list(calib["target"]), batch_size=4)
        del model; torch.cuda.empty_cache() if torch.cuda.is_available() else None
        calib.to_csv(labelled_path, index=False)   # saved before the group check, so a re-run doesn't re-label
    preds = list(calib["pred"])
    print(f"empty predictions: {np.mean([not str(p).strip() for p in preds]):.1%} (should be ~0; predict keeps the first line only)")
    calib["success_exact"] = [normalize(p) == normalize(a) for p, a in zip(preds, calib["answer"])]
    calib["success_f1"] = [f1(p, a) >= F1_MIN for p, a in zip(preds, calib["answer"])]
    med = calib.groupby("category")["logprob"].transform("median")
    calib["success_soft"] = (calib["logprob"] > med) | np.array([f1(p, a) >= 0.5 for p, a in zip(preds, calib["answer"])])
    calib["success"] = calib[f"success_{SUCCESS_RULE}"]
    t = calib.groupby(["category", "group"])["success"].agg(succ="sum", n="count").reset_index()
    t["fail"] = t["n"] - t["succ"]
    print(t.to_string(index=False))
    calib.to_csv(labelled_path, index=False)   # the whole labelled pool (keeps the reuse check above valid)
    short = t[(t.succ < MIN_PER_GROUP) | (t.fail < MIN_PER_GROUP)]
    if len(short):   # D77: a cell short of the minimum even in the labelled pool is dropped (NB2's rule) and flagged
        print(f"FLAG: dropping {len(short)} cell(s) short of {MIN_PER_GROUP}/{MIN_PER_GROUP} under '{SUCCESS_RULE}':\n{short}")
        cells = set(zip(short["category"], short["group"]))
        calib = calib[[c not in cells for c in zip(calib["category"], calib["group"])]].reset_index(drop=True)
        assert len(calib), "every cell is short: add questions, or revisit SUCCESS_RULE / F1_MIN"
    # D77: attribute a balanced subset only (~50 s per Llama prompt, R2): at most ATTR_PER_CLASS successes and as many
    # failures per (category, group) cell, drawn with a fixed seed; the rest of the pool is labelled but not attributed.
    _rng = np.random.default_rng(0)
    _keep = [i for _, ix in calib.groupby(["category", "group", "success"]).indices.items() for i in _rng.permutation(ix)[:ATTR_PER_CLASS]]
    calib = calib.iloc[sorted(_keep)].reset_index(drop=True)
    calib.to_csv(f"{OUT}/calibration_attributed.csv", index=False)
    ta = calib.groupby(["category", "group"])["success"].agg(succ="sum", n="count").reset_index()
    print(f"attributing {len(calib)} prompts (≤ {ATTR_PER_CLASS} successes + ≤ {ATTR_PER_CLASS} failures per cell):\n{ta.to_string(index=False)}")
    log_section(4, "success", tables={"counts": t, "attributed": ta})
    '''),

    md("""
    ## 5. Attribution, circuits, scores, signal check
    The same calls as Notebook 2, with Llama-2's circuit-only storage (contract 1.5; checked in R2): full shares go to a temp
    folder on Drive (resumes after a disconnect), circuits come from all calibration data, only circuit edges are kept,
    and stability holds the circuits fixed. Faithfulness (step 2.5) is measured for each circuit on its own problems
    (success circuit on successes, failure circuit on failures). AttrSize is computed over all edges from full-graph sums of |share| (its
    own stability: n/a). Scores, stability and overlap are all computed within the module space (`MODULE_SPACE`).
    Signal is real if the recipe's definition has stability ≥ 0.5 and overlap with AttrSize ≤ 0.7 (guides);
    if not, don't use ContrastLoRA on RAFT (report it)."""),
    code(r'''
    circ_path = f"{SCORES_DIR}/circuits.json"
    edges_full_path, attr_path = f"{SCORES_DIR}/edges_full.json", f"{SCORES_DIR}/attrsize_all_edges.npy"
    tmp = f"{TMP_SCORES}/raft{SUFFIX}"
    if not os.path.exists(circ_path):
        _, sums, abs_sums = attribution.per_problem_scores(hooked, calib, SCORES_DIR, ig_steps=IG_STEPS, tmp_dir=tmp,
                                                           cell_sums=True, abs_sums=True, batch_size=1)
        circ = scoring.circuits_from_means(scoring.means_from_sums(sums), RECIPE["circuit_frac"])
        keep = np.unique(np.concatenate([v for c in circ.values() for v in c.values()]))
        edges_full = json.load(open(f"{tmp}/edges.json"))
        os.makedirs(SCORES_DIR, exist_ok=True)
        json.dump(edges_full, open(edges_full_path, "w"))
        np.save(attr_path, scoring.attrsize_from_sums(abs_sums))   # AttrSize over ALL edges
        json.dump({"keep": keep.tolist(), "circuits": {k: {n: v.tolist() for n, v in c.items()} for k, c in circ.items()}},
                  open(circ_path, "w"))
    CIRC = json.load(open(circ_path))
    if "faithfulness" not in CIRC:   # after the circuits are saved, so a failure here never redoes the attribution
        edges_full = json.load(open(edges_full_path))
        faith = []   # step 2.5: each circuit on its own problems (success on successes, failure on failures)
        for cat, c in CIRC["circuits"].items():
            for kind, succ in (("success", True), ("failure", False)):
                sub = calib[(calib.category == cat) & (calib.success == succ)]
                sub = sub.sample(min(len(sub), FAITH_N), random_state=0)
                faith.append({"category": cat, "circuit": kind, "n": len(sub), "faithfulness":   # batch 1: long prompts
                              scoring.faithfulness(hooked, sub, np.array(c[kind]), edges_full, batch_size=1) if len(sub) else np.nan})
            faith.append({"category": cat, "circuit": "overlap", "n": np.nan,
                          "faithfulness": select.jaccard(c["success"], c["failure"])})
        CIRC["faithfulness"] = faith
        json.dump(CIRC, open(circ_path, "w"))
    if os.path.exists(tmp):   # circuits saved: keep only circuit edges, delete the full scores (also after a disconnect)
        attribution.subset_scores(tmp, CIRC["keep"], SCORES_DIR)
    FAITH = pd.DataFrame(CIRC.get("faithfulness", []))
    if len(FAITH):
        print(FAITH.pivot_table(index="category", columns="circuit", values="faithfulness").round(2).to_string())
    S, EDGES, IDS = attribution.load_scores(SCORES_DIR)
    META = calib.set_index("id").loc[IDS].reset_index()
    CIRC_SUB = scoring.remap_circuits({k: {n: np.array(v) for n, v in c.items()} for k, c in CIRC["circuits"].items()},
                                      CIRC["keep"])
    M = scoring.edge_module_matrix(EDGES, MODEL_ID, MAPPING)                           # kept (circuit) edges
    ATTR_MS = scoring.module_scores(np.load(attr_path),                                 # AttrSize: all edges
                                    scoring.edge_module_matrix(json.load(open(edges_full_path)), MODEL_ID, MAPPING))

    def module_scores_for(definition, S=S, meta=META, n_null=NULL_N, seed=0):
        if definition == "attrsize":
            return ATTR_MS
        if USE_NULL:
            return scoring.null_z(S, meta, definition, M, n=n_null, seed=seed, circuits_=CIRC_SUB)
        return scoring.module_scores(scoring.edge_scores(definition, S, meta, CIRC_SUB), M)

    def fill(ranked, amount):
        """Budget filler within MODULE_SPACE. unit "layer": whole layers of the space, as many as is closest to `amount`
        (budget.fill_budget's "layer" unit would add every module type of a layer, not only q/v)."""
        if UNIT == "module":
            names = {m.name for m in SPACE}
            return budget.fill_budget([u for u in ranked if u in names], amount, MODEL_ID, RANK, "module")
        per_layer = sum(m.cost(RANK) for m in SPACE if m.layer == 0)
        top = list(ranked)[:round(amount / per_layer)]
        mods = [m for m in SPACE if m.layer in top]
        return budget.Selection({m.name: RANK for m in mods}, sum(m.cost(RANK) for m in mods), top)

    def selection(ms, amount):
        """Budget filler over the modules in MODULE_SPACE only."""
        mods = models.adapter_modules(MODEL_ID)
        scores = {m.name: float(s) for m, s in zip(mods, ms) if ALLOWED is None or m.kind in ALLOWED}
        return fill(select.rank(scores) if UNIT == "module" else select.rank(select.layer_scores(scores, MODEL_ID)), amount)

    def stability(definition, n=None, n_null=50, seed=0):
        """Step 2.7 stability, as scoring.bootstrap_topk (resampling with replacement within each (category, group,
        success) cell; null on: 20 resamples x 50 shuffles), but every top set is chosen by `selection`, i.e. within
        MODULE_SPACE and at RANK (bootstrap_topk always ranks all modules at rank 32)."""
        n = n or (20 if USE_NULL else 100)
        rng = np.random.default_rng(seed)
        full = selection(module_scores_for(definition), RAFT_BUDGET).placement
        cells = list(META.groupby(["category", "group", "success"]).indices.values())
        out = []
        for _ in range(n):
            rows = np.concatenate([rng.choice(c, len(c)) for c in cells])
            ms = module_scores_for(definition, S[rows], META.iloc[rows].reset_index(drop=True), n_null, int(rng.integers(2**31)))
            out.append(select.jaccard(full, selection(ms, RAFT_BUDGET).placement))
        return float(np.mean(out))

    MS = {d: module_scores_for(d) for d in (DEFINITION, "attrsize")}
    stab = stability(DEFINITION)
    ov = select.shared(selection(MS[DEFINITION], RAFT_BUDGET).placement, selection(MS["attrsize"], RAFT_BUDGET).placement)   # fraction shared, as step 2.7
    signal_ok = stab >= STABILITY_MIN and ov <= ATTRSIZE_OVERLAP_MAX
    print(f"{DEFINITION}: stability {stab:.2f} (circuits fixed; module space {MODULE_SPACE}), overlap with AttrSize "
          f"{ov:.2f} (AttrSize over all edges; its stability n/a) -> signal_ok={signal_ok}")
    D.decide(f"raft{SUFFIX}.signal_ok", bool(signal_ok), f"stability {stab:.3f}, overlap {ov:.3f} at {RAFT_BUDGET} params; "
             f"module space {MODULE_SPACE}; {MODEL_ID}", nb=NB)
    log_section(5, "signal", tables={"faithfulness": FAITH}, summary={"stability": stab, "overlap_attrsize": ov, "signal_ok": signal_ok,
                                      "attrsize_stability": "n/a"})
    '''),

    md("""
    ## 6. Selection at the RAFT budget
    The budget filler on the recipe's module scores at RAFT's budget and rank 32 (stated in the manifest), within
    `MODULE_SPACE`, in the unit R1 recommended (NB4 step 4.7, D70). Llama-2: 4,194,304 parameters in q/v, which is
    exactly 8 whole layers (q + v at rank 32 = 524,288 per layer) or 16 modules. Pythia: one rank-32 layer
    (1,048,576), all 4 module types. Three matched Random sets (seeds 6000–6002) use the same module space, unit and
    budget. On Llama-2 with unit = layer, Martin's `RAFT/configs/random_layers_seed{0,1,2}.json` are the same kind of
    Random set (q/v in 8 random layers) and are the Random row of §0.4 B; ours are written too, for reference."""),
    code(r'''
    SEL = {"contrastlora": selection(MS[DEFINITION], RAFT_BUDGET), "attrsize": selection(MS["attrsize"], RAFT_BUDGET)}   # AttrSize: row 7 of §0.4 B (D71)
    for seed in RANDOM_SEEDS:
        SEL[f"random_seed{seed}"] = fill(budget.random_ranking(MODEL_ID, UNIT, seed), RAFT_BUDGET)
    if MODULE_SPACE != "all":   # D72: q/v is primary; one extra pair over all module types (module unit) shows whether q/v hurts ContrastLoRA
        _all = models.adapter_modules(MODEL_ID)
        SEL["contrastlora_all"] = budget.fill_budget(select.rank({m.name: float(s) for m, s in zip(_all, MS[DEFINITION])}),
                                                     RAFT_BUDGET, MODEL_ID, RANK, "module")
        for seed in RANDOM_SEEDS:
            SEL[f"random_all_seed{seed}"] = budget.fill_budget(budget.random_ranking(MODEL_ID, "module", seed), RAFT_BUDGET, MODEL_ID, RANK, "module")
    half_module = max(m.cost(RANK) for m in SPACE) / 2
    half_module_all = max(m.cost(RANK) for m in models.adapter_modules(MODEL_ID)) / 2
    for k, s in SEL.items():
        assert abs(s.params - RAFT_BUDGET) <= (half_module_all if "_all" in k else half_module), (k, s.params)
        if FAMILY == "llama" and "_all" not in k:   # q/v at rank 32: 16 modules or 8 whole layers hit the budget exactly
            assert s.params == RAFT_BUDGET, (k, s.params)
        print(f"{k}: {len(s.placement)} modules, {s.params:,} params (budget {RAFT_BUDGET:,}), units {s.units[:10]}")
    log_section(6, "selection", tables={"sets": pd.DataFrame([{"method": k, "n_modules": len(s.placement), "params": s.params}
                                                              for k, s in SEL.items()])})
    '''),

    md("""
    ## 7. Write manifests
    ContrastLoRA, AttrSize and the three matched Random sets, in the format `RAFT/raft_circuitlora_train_eval.py` reads (`--module-manifest`),
    each stating `rank`, `alpha` and `expected_trainable_parameters` (the harness would otherwise default to rank 8).
    If any earlier check says the signal isn't real (Pythia or Llama-2 signal check, NB3's negative test, or section 5
    here), a warning is printed and stamped into the manifests' notes. Then this notebook's decisions are printed and
    uploaded with the manifests to W&B."""),
    code(r'''
    checks = {"pythia_signal_ok": RECIPE.get("pythia_signal_ok"), "llama_signal_ok": RECIPE.get("llama_signal_ok"),
              "raft_signal_ok (section 5)": bool(signal_ok), "negative_test": RECIPE.get("negative_test")}
    not_real = [k for k, v in checks.items() if (v is True if k == "negative_test" else v is False)]
    warn = ""
    if not_real:
        warn = (f"WARNING: signal not real per {not_real}; ContrastLoRA on RAFT is a negative test "
                "(ROADMAP 2.7 / 3.3), not a recommended placement. ")
        print("=" * 100 + f"\n{warn}\n" + "=" * 100)
    idx = models.module_index(MODEL_ID)
    for k, s in SEL.items():
        path = f"{OUT}/manifest_{k}.json"
        man = select.write_manifest(s, path, MODEL_ID, method=k, dropout=RAFT_DROPOUT, notes=f"{warn}NB6 RAFT selection; module space {'all (D72)' if '_all' in k else MODULE_SPACE}; "
                                    f"unit {'module' if '_all' in k else UNIT} ({UNIT_REASON}); {s.params:,} params realized at budget {RAFT_BUDGET:,}; "
                                    f"definition {DEFINITION}; success rule {SUCCESS_RULE}; corruption {CORRUPTION}")
        assert man["expected_trainable_parameters"] == sum(idx[m].cost(RANK) for m in man["target_modules"])
        print(path, man["rank"], man["alpha"], man["expected_trainable_parameters"])

    mine = [e for e in D.get("_log", []) if e["nb"] == NB]
    for e in mine:
        print(f"{e['date']}  {e['key']} = {json.dumps(e['value'], default=str)[:300]}\n    evidence: {e['evidence'][:400]}")
    run = train.wb_init(group=NB_DIR, job_type="summary", name=f"{NB}-summary", reinit="finish_previous")
    art = wandb.Artifact(f"{NB}{SUFFIX}-manifests", type="results")
    for p in [f"{ROOT}/outputs/decisions.json"] + [f"{OUT}/manifest_{k}.json" for k in SEL]:
        art.add_file(p)
    run.log_artifact(art)
    run.finish()
    '''),
    code(RELEASE_CELL),
]


if __name__ == "__main__":
    write("NB4_final_pythia.ipynb", NB4)
    write("NB5_llama.ipynb", NB5)
    write("NB6_raft_select.ipynb", NB6)
