"""Builds NB1_screen.ipynb, NB2_signal.ipynb and NB3_dev.ipynb (ROADMAP §4–6) with nbformat.

Edit this file and re-run it (`python _build_nb1_3.py` from this folder); never hand-edit the notebooks.
"""

import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def write(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}, "accelerator": "GPU",
                   "colab": {"gpuType": "A100", "machine_shape": "hm"}}
    nbf.write(nb, os.path.join(HERE, name))
    print("wrote", name, len(cells), "cells")


# ----------------------------------------------------------------------------- shared cells

SETUP = r'''
# §0 Setup: ROADMAP §2.5 "First cell" on Colab; locally it runs from Update_Placement/_local_run (no W&B).
import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules
REMOTE_ROOT = os.environ.get('CONTRASTLORA_ROOT')   # any other GPU host (RunPod, Vast, Lambda, ...): folder holding code/ and outputs/ (set by remote_setup.sh)
FULL = IN_COLAB or bool(REMOTE_ROOT)                # full-size runs; otherwise a local smoke test
if FULL:
    assert sys.version_info[:2] == (3, 13), f'Python {sys.version.split()[0]}; the pins (numpy==2.5.5) need 3.13 (Colab: Runtime version Latest; elsewhere: remote_setup.sh kernel)'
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
else:
    UP = os.path.abspath('..')                          # notebooks/ -> Update_Placement/
    ROOT = os.environ.get('CONTRASTLORA_LOCAL_ROOT', os.path.join(UP, '_local_run'))   # env var: scratch root for smoke runs
    sys.path.insert(0, UP)
    os.environ['WANDB_MODE'] = 'disabled'
os.environ['WANDB_ENTITY'] = 'ethantran-carnegie-mellon-university'   # team workspace
os.environ['WANDB_PROJECT'] = 'ContrastLoRA'
import torch
ALLOW_TF32 = False   # fp32 kept exact; set True to speed attribution (changes scores slightly; log in DESIGN_LOG)
torch.backends.cuda.matmul.allow_tf32 = ALLOW_TF32
from lib import decisions, data, models, evaluate, budget, select, train, attribution, scoring
D = decisions.load(f'{ROOT}/outputs/decisions.json')
'''

HELPERS = r'''
# Notebook helpers: paths, W&B logging for steps without training, gates, run configs.
import json, math, hashlib, time
import numpy as np, pandas as pd, torch, wandb
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = f'{ROOT}/outputs/{NB}'
BIG = f'{ROOT}/big'
RUNS_CSV = f'{ROOT}/outputs/runs_{NB.split("_")[0]}.csv'   # one runs file per notebook (runs_nb1.csv, ...)
DATA_DIR = f'{ROOT}/outputs/data/pythia'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
os.makedirs(OUT, exist_ok=True)

def step_dir(step, slug):
    d = f'{OUT}/step{step}_{slug}'
    os.makedirs(d, exist_ok=True)
    return d

def rel(path):   # paths in decisions.json are relative to ROOT, so they work on Drive and locally
    return os.path.relpath(path, ROOT)

def _plain(df):
    df = df.reset_index(drop=True).copy()
    df.columns = [str(c) for c in df.columns]
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str)
    return df

def wb_log(step, slug, tables=None, figures=(), summary=None):
    """One W&B run for a step without training: its tables and figures (ROADMAP §2.4)."""
    run = train.wb_init(group=NB, job_type=f'step{step}_{slug}', name=f"{NB.split('_')[0]}-{step}-{slug}",
                     tags=[models.family(MODEL), 'smoke' if SMOKE else 'full'], config={'smoke': SMOKE},
                     reinit='finish_previous')
    for k, df in (tables or {}).items():
        run.log({k: wandb.Table(dataframe=_plain(df))})
    for p in figures:
        run.log({os.path.splitext(os.path.basename(p))[0]: wandb.Image(p)})
    if summary:
        run.summary.update(summary)
    run.finish()

def gate(ok, reason):
    """A failed gate stops Run-all cleanly unless OVERRIDE_NEGATIVE_RESULT is set."""
    if ok:
        return
    if OVERRIDE_NEGATIVE_RESULT:
        print('GATE FAILED (overridden):', reason)
    else:
        raise SystemExit(reason)

def borderline(name, value, threshold, margin):
    if value is not None and abs(value - threshold) <= margin:
        print(f'BORDERLINE: {name} = {value:.3f} is within {margin} of its threshold {threshold} (thresholds are guides)')

def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.show()
    plt.close(fig)
    return path

def run_cfg(step, method, placement, lr, budget_name, train_csv, eval_csv, eval_split, seed=0, model_id=None, **kw):
    return train.RunConfig(notebook=NB, step=step, method=method, model_id=model_id or MODEL, placement=placement,
                           lr=lr, lr_other=None, seed=seed, budget=budget_name, train_csv=train_csv,
                           eval_csv=eval_csv, eval_split=eval_split, epochs=EPOCHS,
                           data_tag=DATA_TAG, tags=['smoke'] if SMOKE else [], **kw)

def cells_tag(cell_map):   # run_cfg's data_tag: changing the categories never reuses cached runs
    return hashlib.sha1(json.dumps(cell_map, sort_keys=True).encode()).hexdigest()[:8]

def load_lm(model_id, dtype=torch.float32):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(DEV).eval()
    return tok, lm

def free():   # call after `del model`
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def fin(x):   # JSON-safe float (NaN/inf -> None)
    return float(x) if x is not None and np.isfinite(x) else None

def read_bool(s):
    return s.map({True: True, False: False, 'True': True, 'False': False, 1.0: True, 0.0: False})
'''

# Cells = categories after merging (decision `cells`: {cell name: [data.py category names]}).
CELL_HELPERS = r'''
# Merged categories ("cells"): a cell is one data.py category or a merge of siblings (ROADMAP step 1.1).
# data.py does the merged sets, relabelling and top-ups (build_cell_sets, relabel_cells, top_up_cell).
def parent(name):
    return name.rsplit('/', 1)[0] if '/' in name else None

def cell_space(members):
    return sum(data.enumerate_space(m) for m in members)
'''


def final_cells(key_outputs):
    return [
        md("""
## Decisions and summary
Every decision this notebook made, with its evidence; `decisions.json` and the key outputs are uploaded to W&B as a versioned artifact.
"""),
        code(r'''
latest = {e['key']: e for e in D['_log'] if e['nb'] == NB}
for k, e in latest.items():
    v = json.dumps(e['value'], default=str)
    print(f"{k} = {v[:400]}{' ...' if len(v) > 400 else ''}\n    evidence: {e['evidence']}\n")
KEY_OUTPUTS = ''' + key_outputs + r'''
run = train.wb_init(group=NB, job_type='decisions', name=f"{NB.split('_')[0]}-decisions", reinit='finish_previous')
art = wandb.Artifact(f'{NB}-outputs', type='results')
art.add_file(D.path, name='decisions.json')
for p in KEY_OUTPUTS:
    if os.path.exists(p):
        art.add_file(p, name=os.path.relpath(p, OUT) if p.startswith(OUT) else os.path.basename(p))
run.log_artifact(art)
run.finish()
'''),
        code(r'''
# Release the GPU so billing stops when Run all finishes (e.g. overnight). Set False to keep the session.
RELEASE_GPU_AT_END = True
if IN_COLAB and RELEASE_GPU_AT_END:
    drive.flush_and_unmount()
    from google.colab import runtime
    runtime.unassign()
elif FULL and RELEASE_GPU_AT_END and os.environ.get('CONTRASTLORA_STOP_CMD'):   # other hosts: e.g. 'runpodctl stop pod $RUNPOD_POD_ID'
    print('stopping the machine:', os.environ['CONTRASTLORA_STOP_CMD'], flush=True)
    subprocess.run(os.environ['CONTRASTLORA_STOP_CMD'], shell=True)
'''),
    ]


# ============================================================================= NB1

NB1 = [
    md("""
# Notebook 1: Which problems do we use? *(~2 A100-hours)*
Decides the categories every later notebook uses (ROADMAP §4) and whether stage 2 can use Llama-2 arithmetic.
A category needs enough base-model successes (≥ 30 successes and ≥ 30 failures to compare) and room for placement to matter.
Run on Colab with an A100 (Run all). Locally (`SMOKE = True`) it runs a tiny wiring check on CPU with `pythia-14m`.
"""),
    code(SETUP),
    md("## §0.1 Config"),
    code(r'''
SMOKE = not FULL            # local run: shrink everything, pythia-14m, skip Llama-2
NB = 'nb1_screen'
SEED = 0
MODEL = 'EleutherAI/pythia-1.4b-deduped'     # stage 1 model (§1)
LLAMA = 'meta-llama/Llama-2-7b-hf'           # step 1.5
CANDIDATES = [c.name for c in data.CATEGORIES]   # step 1.1: the 24 candidate categories
SCREEN_EVAL_PER_CAT = 500       # §1 table: screen-eval, per candidate category
SCREEN_TRAIN_TOTAL = 4500       # §1 table: screen-train, total over the screened categories
TRAIN_TOTAL, VAL_TOTAL, TEST_TOTAL = 4500, 1000, 2000   # §1 table / step 1.4
MAX_CATEGORIES = 8              # step 1.4: keep at most 8
# step 1.1: distinct problems a category needs before calibration: 500 screen-eval + its screen-train share
# + its share of train/validation/test with 8 kept categories (≈ 1,626, "roughly 1,600")
MIN_DISTINCT = SCREEN_EVAL_PER_CAT + SCREEN_TRAIN_TOTAL / len(CANDIDATES) + (TRAIN_TOTAL + VAL_TOTAL + TEST_TOTAL) / MAX_CATEGORIES
MIN_BASE_ACC = 5.0              # step 1.2: keep if base accuracy ≥ 5%
MIN_PER_GROUP = 30              # §1 / step 1.2: successes and failures needed per answer-size group
CALIB_CAP_PER_CAT, CALIB_CAP_TOTAL = 2000, 8000   # §1 table: calibration caps
RANK = 32                       # §1: rank for every chosen location
RANDOM_LR = 4e-4                # step 1.3: random placements A and B (CircuitLoRA's rate for chosen locations)
# ceiling learning rates (D63): each is tried, the best overall screen-eval accuracy is used; the first is the
# original rate, which keeps its original run name so its cached run is reused
FULL_FT_LRS = (5e-6, 2e-5)      # step 1.3: full fine-tuning ceiling candidates
LORA_ALL_LRS = (3e-4, 1e-4)     # step 1.3: rank-32 LoRA on all modules, ceiling candidates
RANDOM_SEEDS = (1, 2)           # step 1.3: placement seeds of random A and random B
MAX_RANDOM_ACC = 90.0           # step 1.3: mean of A and B at most 90%
MIN_GAP = 3.0                   # step 1.3 / 1.5: ceiling at least 3 points better
EPOCHS = 4                      # plan contract 1.6 (replication)
# step 1.4: fallback if fewer than 2 categories pass: simple Add/Sub up to 300 (one cell per operation)
FALLBACK_CELLS = {'addsub/add/1-300': [c for c in CANDIDATES if c.startswith('addsub/add/') and not c.endswith('301-500')],
                  'addsub/sub/1-300': [c for c in CANDIDATES if c.startswith('addsub/sub/') and not c.endswith('301-500')]}
RUN_LLAMA = True                # step 1.5
LLAMA_RANK = 32                 # step 1.5: rank-32 random placement at Llama-2's medium budget
LLAMA_CEIL_RANK = 64            # step 1.5: rank-64 LoRA ceiling on all modules
LLAMA_CEIL_LRS = (3e-4, 1e-4, 5e-5)   # step 1.5: its learning-rate candidates (D63; first = original rate)
LLAMA_CHECKPOINTS = [128, 500, 2000]   # step 1.5: evaluate after this many training problems (and at the end)
LLAMA_CALIB_START = 250         # step 1.5 -> 5.1: Notebook 5's starting calibration pool per cell (room check, D54)

if SMOKE:   # MIN_DISTINCT stays at its full value so the merge rule is exercised
    MODEL = 'EleutherAI/pythia-14m'
    CANDIDATES = ['addsub/add/nocarry/101-300', 'addsub/sub/borrow/1-100', 'muldiv/mul/lt100', 'muldiv/mul/ge100',
                  'function/slope1-10']
    SCREEN_EVAL_PER_CAT, SCREEN_TRAIN_TOTAL = 12, 64
    TRAIN_TOTAL, VAL_TOTAL, TEST_TOTAL = 64, 32, 32
    MIN_PER_GROUP, CALIB_CAP_PER_CAT, CALIB_CAP_TOTAL = 3, 40, 140
    MIN_BASE_ACC, MAX_RANDOM_ACC, MIN_GAP = 0.0, 100.0, -100.0   # pythia-14m solves nothing; let every check pass
    EPOCHS = 1
    RUN_LLAMA = False
BUDGETS = models.budgets(MODEL, RANK)
print('SMOKE' if SMOKE else 'FULL', MODEL, BUDGETS, 'MIN_DISTINCT =', round(MIN_DISTINCT))
'''),
    code(HELPERS),
    code(CELL_HELPERS),
    md("## §0.2 Prerequisites\nNotebook 1 is the first notebook: it needs no earlier decision."),
    code(r'''
D.require()                      # nothing upstream
OVERRIDE_NEGATIVE_RESULT = False # set True to continue past a failed gate
'''),

    md("""
## Step 1.1: List the candidate categories
Counts every candidate category's distinct problems (free) and builds **screen-eval** (500 per category) and **screen-train** (4,500 total).
**Rule:** a category with fewer distinct problems than it needs (≈ 1,626: 500 screen-eval + its screen-train share + its train/validation/test share at 8 categories) is merged with its smallest sibling in the same task; with no sibling it is dropped and reported. Neither screen set is used after this notebook.
"""),
    code(r'''
sd11 = step_dir('1.1', 'categories')
counts = {n: data.enumerate_space(n) for n in data.CATEGORY}   # all 24 (free)

def merge_short(cells, need, space=cell_space):
    """Merge each cell whose space is below need(cell, cells) with its smallest sibling; drop it if it has none."""
    cells, log = dict(cells), []
    while True:
        short = [c for c in cells if space(cells[c]) < need(c, cells)]
        if not short:
            return cells, log
        c = short[0]
        sibs = [s for s in cells if s != c and parent(c) and parent(s) == parent(c)]
        if not sibs:
            log.append(f'dropped {c}: {round(space(cells.pop(c)))} distinct problems, no sibling')
            continue
        s = min(sibs, key=lambda x: space(cells[x]))
        a, b = sorted([c, s], key=list(cells).index)
        new = f"{parent(a)}/{a.rsplit('/', 1)[1]}+{b.rsplit('/', 1)[1]}"
        cells = {(new if k == a else k): (cells[a] + cells[b] if k == a else v) for k, v in cells.items() if k != b}
        log.append(f'merged {a} + {b} -> {new} ({round(space(cells[new]))} distinct problems)')

cells11, merge_log = merge_short({n: [n] for n in CANDIDATES}, lambda c, cs: MIN_DISTINCT)
DATA_TAG = cells_tag(cells11)   # every screen run (steps 1.3, 1.5) is tagged with the screened cell map
print('\n'.join(merge_log) or 'no merges')
count_tab = pd.DataFrame([{'category': n, 'task': data.CATEGORY[n].task, 'distinct': counts[n],
                           'short': counts[n] < MIN_DISTINCT,
                           'cell': next((c for c, ms in cells11.items() if n in ms), 'dropped' if n in CANDIDATES else 'not screened')}
                          for n in data.CATEGORY])
count_tab.to_csv(f'{sd11}/distinct_counts.csv', index=False)
json.dump(cells11, open(f'{sd11}/cells.json', 'w'), indent=1)
display(count_tab)

if all(os.path.exists(f'{DATA_DIR}/{s}.csv') for s in ('screen_eval', 'screen_train')):
    se, st = data.load_set(DATA_DIR, 'screen_eval'), data.load_set(DATA_DIR, 'screen_train')
    assert set(se.category) == set(cells11), 'screen sets on disk were built for other cells; delete them to rebuild'
    print('reusing screen sets on disk')
else:
    sets = data.build_cell_sets(cells11, {'screen_eval': {c: SCREEN_EVAL_PER_CAT for c in cells11},
                                     'screen_train': SCREEN_TRAIN_TOTAL}, SEED)
    data.save_sets(sets, DATA_DIR)
    se, st = sets['screen_eval'], sets['screen_train']
print(f'{len(cells11)} cells; screen-eval {len(se)}, screen-train {len(st)}')
wb_log('1.1', 'categories', tables={'distinct_counts': count_tab},
       summary={'n_cells': len(cells11), 'merges': '; '.join(merge_log)})
'''),

    md("""
## Step 1.2: How often does base Pythia get each category right?
Tests requirement 1 (enough successes) on **screen-eval**, with no training.
**Rule:** keep a category if base accuracy is **at least 5%**. Each category's expected calibration need is about 60 ÷ base accuracy of its harder (large-answer) half, capped at 2,000.
"""),
    code(r'''
sd12 = step_dir('1.2', 'base_accuracy')
pred_path = f'{sd12}/preds.csv'
if os.path.exists(pred_path):
    _cached = pd.read_csv(pred_path, dtype=str, keep_default_na=False)
    assert _cached['id'].tolist() == se['id'].tolist(), f'{pred_path} was made for other screen-eval problems; delete it'
    preds = _cached['pred'].tolist()
else:
    tok, lm = load_lm(MODEL)
    preds = evaluate.predict(lm, tok, list(se['prompt']), evaluate.max_new_tokens_for(tok, se))
    pd.DataFrame({'id': se['id'], 'pred': preds}).to_csv(pred_path, index=False)
    del lm; free()
se['correct'] = [evaluate.parse_number(p) == int(a) for p, a in zip(preds, se['answer'])]

def calib_need(acc_large):   # ~60 ÷ base accuracy of the harder half (2 groups × 30 successes)
    return math.inf if acc_large == 0 else math.ceil(2 * MIN_PER_GROUP / (acc_large / 100))

g = se.groupby(['category', 'group'])['correct'].mean().unstack() * 100
base = pd.DataFrame({'base_acc': se.groupby('category')['correct'].mean() * 100,
                     'acc_small': g.get('small'), 'acc_large': g.get('large')}).reindex(list(cells11))
base['calib_need'] = [calib_need(a) for a in base['acc_large'].fillna(0)]
base['pass_1.2'] = base['base_acc'] >= MIN_BASE_ACC
base.to_csv(f'{sd12}/base_accuracy.csv')
display(base.round(1))
pass12 = [c for c in cells11 if base.loc[c, 'pass_1.2']]
print(f'{len(pass12)}/{len(cells11)} pass (≥ {MIN_BASE_ACC}%)')

heat = pd.DataFrame({'task': [c.split('/')[0] for c in base.index], 'sub': [c.split('/', 1)[1] if '/' in c else '(all)' for c in base.index],
                     'acc': base['base_acc'].values}).pivot(index='task', columns='sub', values='acc')
fig, ax = plt.subplots(figsize=(max(6, 0.6 * heat.shape[1]), 0.6 * heat.shape[0] + 2))
im = ax.imshow(heat.values, cmap='viridis', vmin=0, vmax=100, aspect='auto')
ax.set_xticks(range(heat.shape[1]), heat.columns, rotation=60, ha='right', fontsize=7)
ax.set_yticks(range(heat.shape[0]), heat.index)
for (i, j), v in np.ndenumerate(heat.values):
    if not np.isnan(v):
        ax.text(j, i, f'{v:.0f}', ha='center', va='center', color='w', fontsize=7)
fig.colorbar(im, label='base accuracy (%)'); ax.set_title('Base accuracy by task and difficulty (screen-eval)')
f12 = save_fig(fig, f'{sd12}/base_accuracy_heatmap.png')
wb_log('1.2', 'base_accuracy', tables={'base_accuracy': base.reset_index(names='category')}, figures=[f12],
       summary={'n_pass': len(pass12)})
'''),

    md("""
## Step 1.3: Is there room for placement to matter on Pythia?
Trains on **screen-train** (categories that passed step 1.2) and scores on **screen-eval**: random placements A and B at the medium and the small budget (lr 4e-4), full fine-tuning (lr 5e-6 and 2e-5) and rank-32 LoRA on all modules (lr 3e-4 and 1e-4). For full fine-tuning and for LoRA-all, the one learning rate with the best overall accuracy is used (D63); the ceiling is the better of the two per category.
**Rule:** keep a category if, at the medium **or** the small budget, the mean of A and B is **at most 90%** and the ceiling beats it by **at least 3 points**. A − B is recorded at both budgets as a first rough look at whether placement matters; it is not used to decide.
"""),
    code(r'''
sd13 = step_dir('1.3', 'room')
ckpt13 = f'{BIG}/checkpoints/{NB}/step1.3_room'
room = pd.DataFrame(index=pass12)
if pass12:
    tag = hashlib.sha1('|'.join(sorted(pass12)).encode()).hexdigest()[:8]   # file name changes with the category list
    tr13, ev13 = f'{sd13}/screen_train_{tag}.csv', f'{sd13}/screen_eval_{tag}.csv'
    st[st['category'].isin(pass12)].to_csv(tr13, index=False)
    se[se['category'].isin(pass12)].drop(columns='correct').to_csv(ev13, index=False)
    runs13 = {}
    for bname, sfx in (('medium', ''), ('small', '_small')):   # the small budget is a second chance for room (D63)
        for name, ps in zip(['random_A', 'random_B'], RANDOM_SEEDS):
            sel = budget.fill_budget(budget.random_ranking(MODEL, 'module', ps), BUDGETS[bname], MODEL, rank=RANK)
            runs13[name + sfx] = train.run(run_cfg('1.3_room', name, sel.placement, RANDOM_LR, bname, tr13, ev13, 'screen_eval'), RUNS_CSV, ckpt13)
    for name, r in runs13.items():
        room[name] = [float(r[f'acc_{c}']) for c in pass12]
    all32 = {m.name: RANK for m in models.adapter_modules(MODEL)}
    ceil_rows, ceil_lr = [], {}
    for method, placement, lrs in (('full_ft', None, FULL_FT_LRS), ('lora_r32_all', all32, LORA_ALL_LRS)):
        cand = {}
        for lr in lrs:   # the first rate keeps the original run name, so its cached run is reused (D63)
            run_name = method if lr == lrs[0] else f'{method}_lr{lr:g}'
            cand[lr] = train.run(run_cfg('1.3_room', run_name, placement, lr, None, tr13, ev13, 'screen_eval'), RUNS_CSV, ckpt13)
            ceil_rows.append({'method': method, 'lr': lr, 'run': run_name, 'acc': float(cand[lr]['acc'])})
        # one rate per method, by overall accuracy (a per-category max over rates would inflate the ceiling by noise)
        ceil_lr[method] = max(lrs, key=lambda lr: float(cand[lr]['acc']))
        room[method] = [float(cand[ceil_lr[method]][f'acc_{c}']) for c in pass12]
    ceil_tab = pd.DataFrame(ceil_rows)
    ceil_tab['chosen'] = [ceil_lr[m] == lr for m, lr in zip(ceil_tab['method'], ceil_tab['lr'])]
    ceil_tab.to_csv(f'{sd13}/ceiling_lrs.csv', index=False)
    display(ceil_tab)
    print('ceiling learning rates (best overall screen-eval accuracy):', ceil_lr)
    room['base'] = base.loc[pass12, 'base_acc']
    room['ceiling'] = room[['full_ft', 'lora_r32_all']].max(axis=1)
    ok = {}
    for sfx in ('', '_small'):
        room['mean_AB' + sfx] = (room['random_A' + sfx] + room['random_B' + sfx]) / 2
        room['A_minus_B' + sfx] = room['random_A' + sfx] - room['random_B' + sfx]   # recorded, not used to decide
        room['gap' + sfx] = room['ceiling'] - room['mean_AB' + sfx]
        ok[sfx] = (room['mean_AB' + sfx] <= MAX_RANDOM_ACC) & (room['gap' + sfx] >= MIN_GAP)
    room['room_budget'] = np.select([ok[''] & ok['_small'], ok[''], ok['_small']], ['both', 'medium', 'small'], '')
    room['pass_1.3'] = ok[''] | ok['_small']
    room['rank_gap'] = np.fmax(room['gap'].where(ok['']), room['gap_small'].where(ok['_small']))   # step 1.4 ranking
    room.to_csv(f'{sd13}/room.csv')
    display(room.round(1))
    for c in pass12:
        for sfx, b in (('', 'medium'), ('_small', 'small')):
            borderline(f'{c} gap ({b})', room.loc[c, 'gap' + sfx], MIN_GAP, 1.0)
            borderline(f'{c} mean A/B ({b})', room.loc[c, 'mean_AB' + sfx], MAX_RANDOM_ACC, 2.0)
    fig, ax = plt.subplots(figsize=(max(10, 0.9 * len(pass12)), 4))
    cols = ['base', 'random_A', 'random_B', 'random_A_small', 'random_B_small', 'full_ft', 'lora_r32_all']
    labels = cols[:5] + [f'full_ft (lr {ceil_lr["full_ft"]:g})', f'lora_r32_all (lr {ceil_lr["lora_r32_all"]:g})']
    w = 0.8 / len(cols)
    for i, (col, lab) in enumerate(zip(cols, labels)):
        ax.bar(np.arange(len(pass12)) + i * w, room[col], w, label=lab)
    ax.set_xticks(np.arange(len(pass12)) + 0.4 - w / 2, pass12, rotation=60, ha='right', fontsize=7)
    ax.set_ylabel('screen-eval accuracy (%)'); ax.legend(fontsize=7); ax.set_title('Room for placement to matter')
    f13 = save_fig(fig, f'{sd13}/room_bars.png')
    wb_log('1.3', 'room', tables={'room': room.reset_index(names='category'), 'ceiling_lrs': ceil_tab}, figures=[f13],
           summary={f'{m}_lr': lr for m, lr in ceil_lr.items()})
pass13 = [c for c in pass12 if room.loc[c, 'pass_1.3']] if pass12 else []
print(f'{len(pass13)}/{len(pass12)} pass step 1.3:', pass13)
'''),

    md("""
## Step 1.4: Choose the Pythia categories and build the dataset
Keeps the categories that passed both checks; if more than 8, the 8 with the largest gap to the ceiling (the larger gap among the budgets that passed), covering as many task types as possible.
Re-checks each kept category's distinct problems against its calibration need (merge with a kept sibling or drop, as in step 1.1). **If fewer than 2 pass:** fall back to simple Add/Sub up to 300.
Then builds **calibration** (a starting pool that Notebook 2 tops up), **train** 4,500, **validation** 1,000 and **test** 2,000, equal per category, with no screen problem.
"""),
    code(r'''
sd14 = step_dir('1.4', 'dataset')

def pick(cands, gap, k):
    """Largest gaps first, but first one category per task type (most task types covered)."""
    order, chosen = sorted(cands, key=lambda c: -gap[c]), []
    while len(chosen) < min(k, len(order)):
        tasks = {c.split('/')[0] for c in chosen}
        chosen.append(next((c for c in order if c not in chosen and c.split('/')[0] not in tasks), None)
                      or next(c for c in order if c not in chosen))
    return chosen

kept = pick(pass13, room['rank_gap'].to_dict(), MAX_CATEGORIES) if pass13 else []
screen_used = pd.concat([se, st]).groupby('category').size().to_dict()
need_cal = {c: min(CALIB_CAP_PER_CAT, base.loc[c, 'calib_need']) for c in kept}

def need14(c, cs):   # screen problems already used + train/val/test share + calibration need
    return (sum(screen_used.get(x, 0) for x in cells11 if set(cells11[x]) <= set(cs[c]))
            + (TRAIN_TOTAL + VAL_TOTAL + TEST_TOTAL) / len(cs) + need_cal.get(c, CALIB_CAP_PER_CAT))

cells, log14 = merge_short({c: cells11[c] for c in kept}, need14)
fallback = len(cells) < 2
if fallback:
    print(f'only {len(cells)} categories pass: falling back to simple Add/Sub up to 300')
    cells, log14 = FALLBACK_CELLS, log14 + ['fallback to Add/Sub up to 300']
print('\n'.join(log14) or 'distinct-problem re-check: all kept categories have enough problems')
print('cells:', list(cells))

# Calibration starting pool: each cell's expected need (capped at 2,000 per category and ~8,000 in total)
start = {c: int(min(CALIB_CAP_PER_CAT, need_cal.get(c, CALIB_CAP_PER_CAT))) for c in cells}
if sum(start.values()) > CALIB_CAP_TOTAL:
    start = {c: int(n * CALIB_CAP_TOTAL / sum(start.values())) for c, n in start.items()}
sizes = {'train': TRAIN_TOTAL, 'validation': VAL_TOTAL, 'test': TEST_TOTAL, 'calibration': start}
splits = ('train', 'validation', 'test', 'calibration')
if all(os.path.exists(f'{DATA_DIR}/{s}.csv') for s in splits) and \
        set(data.load_set(DATA_DIR, 'train')['category']) == set(cells):
    sets = {s: data.load_set(DATA_DIR, s) for s in splits}
    print('reusing data sets on disk (calibration may already be topped up by Notebook 2)')
else:
    sets = data.build_cell_sets(cells, sizes, SEED + 1, exclude_ids=set(se['id']) | set(st['id']))
    data.save_sets(sets, DATA_DIR)
ids = [set(df['id']) for df in [se, st] + list(sets.values())]
assert sum(map(len, ids)) == len(set().union(*ids)), 'data sets overlap'
per_cell = {s: sets[s].groupby('category').size().to_dict() for s in splits}
display(pd.DataFrame(per_cell))

screen_results = {c: {'base_acc': fin(base.loc[c, 'base_acc']),
                      'calib_need': fin(base.loc[c, 'calib_need']),
                      **({k: float(room.loc[c, k]) for k in ['random_A', 'random_B', 'random_A_small', 'random_B_small', 'full_ft',
                                                             'lora_r32_all', 'mean_AB', 'A_minus_B', 'mean_AB_small', 'A_minus_B_small',
                                                             'ceiling', 'gap', 'gap_small']} if c in room.index else {}),
                      **({'room_budget': room.loc[c, 'room_budget'], 'full_ft_lr': ceil_lr['full_ft'],
                          'lora_r32_all_lr': ceil_lr['lora_r32_all']} if c in room.index else {}),
                      'pass_1.2': bool(c in pass12), 'pass_1.3': bool(c in pass13), 'kept': bool(c in cells)}
                  for c in cells11}
pd.DataFrame(screen_results).T.to_csv(f'{sd14}/screen_results.csv')
D.decide('screen_results', screen_results, f'steps 1.2-1.3 on screen-eval ({MODEL}); {len(pass12)} pass 1.2, {len(pass13)} pass 1.3 '
         f'(room at the medium or small budget; ceiling lrs {ceil_lr if pass12 else None}, best overall screen-eval accuracy, D63)', NB)
D.decide('cells', cells, f"step 1.4: kept {list(cells)}; merges/drops: {'; '.join(merge_log + log14) or 'none'}"
         + ('; FALLBACK (fewer than 2 categories passed)' if fallback else ''), NB)
D.decide('split_sizes', {'data_dir': rel(DATA_DIR), 'screen_eval_per_cat': SCREEN_EVAL_PER_CAT, 'screen_train': SCREEN_TRAIN_TOTAL,
                         'train': TRAIN_TOTAL, 'validation': VAL_TOTAL, 'test': TEST_TOTAL, 'calibration_start': start,
                         'per_cell': per_cell},
         'ROADMAP §1 table; calibration starts at each cell\'s expected need (step 1.2), topped up in step 2.1', NB)
wb_log('1.4', 'dataset', tables={'split_sizes': pd.DataFrame(per_cell).reset_index(names='category')},
       summary={'n_cells': len(cells), 'fallback': fallback})
'''),

    md("""
## Step 1.5: The same checks on Llama-2
Finds out now whether stage 2 can use Llama-2 arithmetic. Base Llama-2 accuracy per category on **screen-eval**; on categories with ≥ 5%, one random placement at Llama-2's medium budget (rank 32, lr 4e-4) and a rank-64 LoRA ceiling on all modules (lr 3e-4, 1e-4 and 5e-5; the rate with the best overall accuracy is used, D63), trained on **screen-train** with checkpoints after 128, 500 and 2,000 problems; each run is timed.
**Rule:** the first option that gives a gap (random ≤ 90% and ceiling ≥ 3 points better) is used for stage 2: (1) harder categories at full training size; (2) the small budget (one extra random run; the ceiling has no budget, so option 1's is reused); (3) less training data, read off the checkpoints per category (at each checkpoint the ceiling uses the rate with the best overall accuracy at that checkpoint; only a checkpoint within the first epoch, n ≤ the eligible screen-train size) and confirmed with one real pair of runs at that size, the ceiling at that checkpoint's rate (only categories with the gap at both are kept). None → stage 2 skips to RAFT data. Gap cells are then checked for room for Notebook 5 (merged with a sibling or dropped, as in step 1.4), and Notebook 5 trains at the per-cell size the gap was found at. Skipped in SMOKE.
"""),
    code(r'''
sd15 = step_dir('1.5', 'llama')
if not RUN_LLAMA:
    print('SMOKE: Llama-2 step skipped; placeholder decisions written')
    D.decide('llama_branch', 'raft_only', 'SMOKE: step 1.5 not run locally', NB)
    D.decide('llama_cells', {}, 'SMOKE: step 1.5 not run locally', NB)
    D.decide('llama_knob', None, 'SMOKE: step 1.5 not run locally', NB)
    D.decide('llama_run_minutes', None, 'SMOKE: step 1.5 not run locally', NB)
else:
    lb_path = f'{sd15}/llama_base_preds.csv'
    if os.path.exists(lb_path):
        _cached = pd.read_csv(lb_path, dtype=str, keep_default_na=False)
        assert _cached['id'].tolist() == se['id'].tolist(), f'{lb_path} was made for other screen-eval problems; delete it'
        lpreds = _cached['pred'].tolist()
    else:
        ltok, llm = load_lm(LLAMA, torch.float16)
        lpreds = evaluate.predict(llm, ltok, list(se['prompt']), evaluate.max_new_tokens_for(ltok, se), batch_size=32)
        pd.DataFrame({'id': se['id'], 'pred': lpreds}).to_csv(lb_path, index=False)
        del llm; free()
    se['llama_correct'] = [evaluate.parse_number(p) == int(a) for p, a in zip(lpreds, se['answer'])]
    lbase = se.groupby('category')['llama_correct'].mean() * 100
    elig = [c for c in cells11 if lbase[c] >= MIN_BASE_ACC]
    print('Llama-2 base accuracy:\n', lbase.round(1).to_string(), '\neligible:', elig)
    LB = models.budgets(LLAMA, LLAMA_RANK)
    tag = hashlib.sha1('|'.join(sorted(elig)).encode()).hexdigest()[:8]
    ltr, lev = f'{sd15}/screen_train_{tag}.csv', f'{sd15}/screen_eval_{tag}.csv'
    st[st['category'].isin(elig)].to_csv(ltr, index=False)
    se[se['category'].isin(elig)].drop(columns=['correct', 'llama_correct']).to_csv(lev, index=False)
    ceil64 = {m.name: LLAMA_CEIL_RANK for m in models.adapter_modules(LLAMA)}
    ck15 = f'{BIG}/checkpoints/{NB}/step1.5_llama'

    def llama_random(budget_name, train_csv, checkpoints=None):
        sel = budget.fill_budget(budget.random_ranking(LLAMA, 'module', RANDOM_SEEDS[0]), LB[budget_name], LLAMA, rank=LLAMA_RANK)
        return train.run(run_cfg('1.5_llama', 'random_A', sel.placement, RANDOM_LR, budget_name, train_csv, lev, 'screen_eval',
                                 model_id=LLAMA, checkpoints_at=checkpoints), RUNS_CSV, ck15)

    def llama_ceiling(lr, train_csv, checkpoints=None):   # the first rate keeps the original run name (cached run reused, D63)
        run_name = 'lora_r64_all' if lr == LLAMA_CEIL_LRS[0] else f'lora_r64_all_lr{lr:g}'
        return train.run(run_cfg('1.5_llama', run_name, ceil64, lr, None, train_csv, lev, 'screen_eval',
                                 model_id=LLAMA, checkpoints_at=checkpoints), RUNS_CSV, ck15)

    def cell_gaps(r, c):
        t = pd.DataFrame({'random': [float(r[f'acc_{x}']) for x in elig], 'ceiling': [float(c[f'acc_{x}']) for x in elig]}, index=elig)
        t['gap'] = t['ceiling'] - t['random']
        t['pass'] = (t['random'] <= MAX_RANDOM_ACC) & (t['gap'] >= MIN_GAP)
        return t

    llama_rows, branch, lcells, knob = [], 'raft_only', [], None
    n_elig = int(st['category'].isin(elig).sum())   # eligible screen-train problems: what options 1-2 train on
    if elig:
        r = llama_random('medium', ltr, LLAMA_CHECKPOINTS)   # option 1: full size
        cands = {lr: llama_ceiling(lr, ltr, LLAMA_CHECKPOINTS) for lr in LLAMA_CEIL_LRS}   # ceiling candidates (D63)
        llama_rows += [r, *cands.values()]
        cand_ck = {lr: json.loads(x['checkpoint_acc']) for lr, x in cands.items()}   # {"<n>": {"acc": .., "acc_<cat>": ..}}
        lceil_tab = pd.DataFrame([{'lr': lr, 'final': float(x['acc']), **{f'n{k}': v['acc'] for k, v in cand_ck[lr].items()}}
                                 for lr, x in cands.items()])   # overall ceiling accuracy per rate, at the end and per checkpoint
        lceil_tab.to_csv(f'{sd15}/ceiling_lrs.csv', index=False); display(lceil_tab.set_index('lr').round(1))
        lceil_lr = max(LLAMA_CEIL_LRS, key=lambda lr: float(cands[lr]['acc']))   # options 1-2: best overall final accuracy
        c = cands[lceil_lr]
        print('ceiling lr (options 1-2):', lceil_lr)
        t1 = cell_gaps(r, c); t1.to_csv(f'{sd15}/option1_medium.csv'); display(t1.round(1))
        if t1['pass'].any():
            branch, lcells, knob = 'arith', list(t1.index[t1['pass']]), {'setting': 'full_size', 'budget': 'medium', 'train_size': n_elig, 'ceiling_lr': lceil_lr}
        else:                                                         # option 2: small budget (the ceiling has no budget: reuse c)
            r2 = llama_random('small', ltr)
            llama_rows += [r2]
            t2 = cell_gaps(r2, c); t2.to_csv(f'{sd15}/option2_small.csv'); display(t2.round(1))
            if t2['pass'].any():
                branch, lcells, knob = 'arith', list(t2.index[t2['pass']]), {'setting': 'small_budget', 'budget': 'small', 'train_size': n_elig, 'ceiling_lr': lceil_lr}
            else:                                                     # option 3: less data, from checkpoints
                rc = json.loads(r['checkpoint_acc'])
                ck_lr = {k: max(LLAMA_CEIL_LRS, key=lambda lr: cand_ck[lr][k]['acc']) for k in rc}   # best ceiling rate at each n
                ck = pd.DataFrame([{'n': int(k), 'category': x, 'ceiling_lr': ck_lr[k], 'random': rc[k][f'acc_{x}'],
                                    'ceiling': cand_ck[ck_lr[k]][k][f'acc_{x}']}
                                   for k in rc for x in elig]).sort_values(['n', 'category'])
                ck['gap'] = ck['ceiling'] - ck['random']
                ck['pass'] = (ck['random'] <= MAX_RANDOM_ACC) & (ck['gap'] >= MIN_GAP)   # gap rule per category
                ck.to_csv(f'{sd15}/option3_checkpoints.csv', index=False); display(ck.round({'random': 1, 'ceiling': 1, 'gap': 1}))
                # a checkpoint counts examples seen over all epochs: only one within the first epoch (n <= n_elig)
                # means n distinct problems and can be confirmed on an n-problem subset (D55)
                ok = sorted(k for k in set(ck.loc[ck['pass'], 'n']) if k <= n_elig)
                if ok:
                    n = max(ok)   # the largest size with a gap departs least from CircuitLoRA's setup
                    ck_cells = list(ck[(ck['n'] == n) & ck['pass']]['category'])
                    sub = st[st['category'].isin(elig)].sample(n=n, random_state=SEED)
                    lsub = f'{sd15}/screen_train_{tag}_n{n}.csv'; sub.to_csv(lsub, index=False)
                    r3, c3 = llama_random('medium', lsub), llama_ceiling(ck_lr[str(n)], lsub)   # the rate chosen at checkpoint n
                    llama_rows += [r3, c3]
                    t3 = cell_gaps(r3, c3); t3.to_csv(f'{sd15}/option3_confirm_n{n}.csv'); display(t3.round(1))
                    confirmed = [x for x in ck_cells if t3.loc[x, 'pass']]   # gap at the checkpoint and in the real pair
                    print(f'{n} problems (ceiling lr {ck_lr[str(n)]:g}): gap at the checkpoint for {ck_cells}; confirmed for {confirmed}')
                    if confirmed:
                        branch, lcells, knob = 'arith', confirmed, {'setting': 'less_data', 'budget': 'medium', 'train_size': int(n),
                                                                    'ceiling_lr': ck_lr[str(n)]}
    lcell_map, log15 = {}, []
    if lcells:   # Notebook 5 trains at the per-cell size the gap was found at (D53) and needs room for it (D54)
        import random
        per_cell = knob['train_size'] / len(elig)
        ltok = AutoTokenizer.from_pretrained(LLAMA)

        def twin_ok_share(m, k=200):   # share of problems with an equal-length twin under Llama-2's tokenizer (as NB5)
            df = data.generate(m, min(k, data.enumerate_space(m) // 2), random.Random(f'drop|{m}'))
            return float(np.mean([data.corrupt(x, ltok) is not None and data.corrupt_circuitlora(x, ltok) is not None
                                  for _, x in df.iterrows()]))
        share = {m: twin_ok_share(m) for x in lcells for m in cells11[x]}
        llama_space = lambda ms: sum(data.enumerate_space(m) * share[m] for m in ms)
        n_from = lambda c, cs: sum(set(cells11[x]) <= set(cs[c]) for x in lcells)   # screened cells merged into c

        def need15(c, cs):   # screen problems already used + NB5 train share + val/test share + starting calibration
            return (sum(screen_used.get(x, 0) for x in lcells if set(cells11[x]) <= set(cs[c]))
                    + per_cell * n_from(c, cs) + (VAL_TOTAL + TEST_TOTAL) / len(cs) + LLAMA_CALIB_START)
        lcell_map, log15 = merge_short({x: cells11[x] for x in lcells}, need15, space=llama_space)
        print('\n'.join(log15) or 'Llama-2 cells: all have enough problems for Notebook 5')
        if log15 or len(lcell_map) <= 2:   # open item (ROADMAP §11): review with Ethan before running Notebook 5
            print('=' * 100 + f'\nREVIEW BEFORE NOTEBOOK 5: gap cells {lcells} -> {list(lcell_map) or "none (Path B)"}. With only 1-2 '
                  'cells, NB5\'s 1,000 validation / 2,000 test problems concentrate on them; how to proceed is an open '
                  'decision (ROADMAP §11), not settled by this rule.\n' + '=' * 100)
        if lcell_map:
            knob['train'] = {c: int(round(per_cell * n_from(c, lcell_map))) for c in lcell_map}   # NB5's train sizes
        else:
            branch, knob = 'raft_only', None
    full_rows = [r, c] if elig else []   # option 1's random placement and chosen ceiling, trained on n_elig problems
    minutes = float(np.mean([float(x['minutes']) for x in full_rows])) if full_rows else None
    if minutes and knob:   # rough projection to Notebook 5's training size (training time ~ problems trained on)
        minutes *= sum(knob['train'].values()) / n_elig
    print('branch:', branch, '| cells:', list(lcell_map), '| knob:', knob, '| minutes per NB5 run (projected):', minutes)
    D.decide('llama_branch', branch, f'step 1.5: {"a setting with a gap was found" if branch == "arith" else "no setting gave a gap; stage 2 uses RAFT data (Path B)"}', NB)
    D.decide('llama_cells', lcell_map, f'step 1.5 ({{cell: members}}, step 1.1 cell map): Llama-2 base accuracy ≥ {MIN_BASE_ACC}% on {elig}; gap rule random ≤ {MAX_RANDOM_ACC}, ceiling ≥ +{MIN_GAP}; gap cells {lcells}; room check for Notebook 5: {"; ".join(log15) or "no merges"}', NB)
    D.decide('llama_knob', knob, 'step 1.5: first option with a gap (full size → small budget → less data); "train" = Notebook 5 train problems per cell, at the per-cell size the gap was found at (D53); "ceiling_lr" = the rank-64 ceiling rate used (D63)', NB)
    D.decide('llama_run_minutes', minutes, f'step 1.5: mean minutes of the {len(full_rows)} option-1 Llama-2 runs (random placement and ceiling, {n_elig if elig else 0} problems), scaled to Notebook 5\'s train size', NB)
    wb_log('1.5', 'llama', tables={'llama_base': lbase.reset_index(name='acc'), **({'ceiling_lrs': lceil_tab} if elig else {})},
           summary={'branch': branch, 'minutes_per_run': minutes or 0, 'ceiling_lr': (knob or {}).get('ceiling_lr', 0)})
'''),
] + final_cells("[f'{OUT}/step1.1_categories/distinct_counts.csv', f'{OUT}/step1.2_base_accuracy/base_accuracy.csv', f'{OUT}/step1.3_room/room.csv', f'{OUT}/step1.4_dataset/screen_results.csv']")


# ============================================================================= NB2

NB2 = [
    md("""
# Notebook 2: Is the success/failure signal real? *(~2.5–4.5 A100-hours; good overnight run)*
Decides whether comparing base-model successes with failures picks out a meaningful, stable set of modules, different from what AttrSize picks (ROADMAP §5), and writes every candidate placement that Notebook 3 will train.
**Data:** the calibration set only. No model is trained or scored here.
"""),
    code(SETUP),
    md("## §0.1 Config"),
    code(r'''
SMOKE = not FULL
NB = 'nb2_signal'
SEED = 0
MODEL = 'EleutherAI/pythia-1.4b-deduped'
RANK = 32                       # §1
MIN_PER_GROUP = 30              # step 2.1: successes and failures per answer-size group
CALIB_CAP_PER_CAT, CALIB_CAP_TOTAL = 2000, 8000   # step 2.1 caps
GROUP_MAX = 1000                # step 2.1: a group needing more problems than this is dropped
CALIB_CAP_OVERRIDE = {'addsub/add/nocarry/301-500': 3200}   # step 2.1 per-cell exception to CALIB_CAP_PER_CAT (D65)
GROUP_MAX_OVERRIDE = {'addsub/add/nocarry/301-500': 1600}   # step 2.1 per-cell exception to GROUP_MAX (D65)
TOPUP_MIN = 100                 # step 2.1: smallest top-up batch per category (ours)
TOPUP_ROUNDS = 10               # step 2.1: label → top up rounds
IG_CHECK_N = 100                # step 2.3: problems for the IG-steps check
IG_STEPS_LOW, IG_STEPS_HIGH = 5, 20   # step 2.3
IG_OVERLAP_MIN = 0.8            # step 2.3: AttrSize top-module overlap (fraction shared) needed to keep 5 steps
IG_RHO_MIN = 0.9                # step 2.3: "high" median per-problem rank correlation (guide)
CIRCUIT_FRAC = 0.05             # step 2.5: top 5% of edges
ATTR_BATCH = 32                 # steps 2.3-2.4: EAP-IG batch on Pythia-1.4B (batching is exact; 8 underuses the A100)
FAITH_N = 100                   # step 2.5: problems per circuit for faithfulness
FAITH_WARN = 50.0               # step 2.5: warn below this faithfulness (%) (guide)
NULL_N = 200                    # step 2.6: label shuffles
BOOT_N = 100                    # step 2.7: resamples for stability
BOOT_NULL_N, NULL_N_BOOT = 20, 50   # step 2.7: null-on stability (resamples, shuffles per resample)
STABILITY_MIN = 0.5             # step 2.7: signal is real if stability (mean Jaccard) ≥ 0.5 ...
OVERLAP_MAX = 0.7               # step 2.7: ... and overlap with AttrSize (fraction shared) ≤ 0.7
NULL_AGREE_MAX = 0.8            # step 2.7: use the null only if it changes the top modules (fraction shared < 0.8) and is more stable
BORDER = 0.05                   # step 2.7: flag results this close to a threshold
DEFINITIONS = ['differ', 'underused', 'missing', 'misleading']   # step 2.6 ("differ" is the default)
RULES = ['source', 'destination', 'half']                         # step 2.6 edge-to-module rules
UNITS = ['module', 'layer']
N_RANDOM = 10                   # step 2.8: fixed random placements per unit and budget (NB3 uses 0–7)
RETRY_SIGNAL = False            # step 2.7: set True after a failed signal check: 20 IG steps and a larger calibration set
RETRY_FACTOR = 1.5              # step 2.7 retry: calibration target, caps and GROUP_MAX × 1.5 (ours)
DROP_CATEGORIES = []            # step 3.1 re-check: categories to leave out of steps 2.5–2.8 (no new attribution)

if SMOKE:
    MODEL = 'EleutherAI/pythia-14m'
    MIN_PER_GROUP, CALIB_CAP_PER_CAT, CALIB_CAP_TOTAL, GROUP_MAX, TOPUP_MIN = 12, 60, 220, 40, 8   # forces top-ups
    IG_CHECK_N, IG_STEPS_LOW, IG_STEPS_HIGH = 8, 2, 4
    FAITH_N, NULL_N, BOOT_N, BOOT_NULL_N, NULL_N_BOOT = 4, 10, 5, 3, 5
if RETRY_SIGNAL:
    MIN_PER_GROUP = int(MIN_PER_GROUP * RETRY_FACTOR)
    CALIB_CAP_PER_CAT, CALIB_CAP_TOTAL = int(CALIB_CAP_PER_CAT * RETRY_FACTOR), int(CALIB_CAP_TOTAL * RETRY_FACTOR)
    GROUP_MAX = int(GROUP_MAX * RETRY_FACTOR)
    CALIB_CAP_OVERRIDE = {c: int(v * RETRY_FACTOR) for c, v in CALIB_CAP_OVERRIDE.items()}
    GROUP_MAX_OVERRIDE = {c: int(v * RETRY_FACTOR) for c, v in GROUP_MAX_OVERRIDE.items()}
BUDGETS = models.budgets(MODEL, RANK)
MODULES = [m.name for m in models.adapter_modules(MODEL)]

shared = select.shared   # "overlap"/"agreement" of two module sets: fraction shared, |A∩B| / max(|A|, |B|) (not Jaccard)
print('SMOKE' if SMOKE else 'FULL', MODEL, BUDGETS, '| retry' if RETRY_SIGNAL else '')
'''),
    code(HELPERS),
    code(CELL_HELPERS),
    md("## §0.2 Prerequisites\nNeeds Notebook 1's categories and data sets."),
    code(r'''
D.require('cells', 'split_sizes')
OVERRIDE_NEGATIVE_RESULT = False   # True: continue past a failed signal check as an honest negative test
cells = D['cells']
DATA_DIR = os.path.join(ROOT, D['split_sizes']['data_dir'])
other_ids = set().union(*[set(data.load_set(DATA_DIR, s)['id']) for s in ('screen_eval', 'screen_train', 'train', 'validation', 'test')])
print('cells:', list(cells))
'''),

    md("""
## Step 2.1: Label the calibration problems
Runs base Pythia on the calibration pool and marks each problem success or failure; the comparison is made within answer-size groups (split at each category's median answer).
**Rule:** keep adding fresh problems until every answer-size group in every category has **≥ 30 successes and ≥ 30 failures**, up to 2,000 per category and ~8,000 in total. A group that would need more than ~1,000 problems, or still falls short, is dropped and reported.
**Exception (D65):** addsub/add/nocarry/301-500 starts at the 2,000 cap with few large-answer successes, so it gets 3,200 per category and a 1,600 group limit.
**Resume:** the dropped groups and exhausted cells (with reasons) are saved next to the calibration set; a re-run with the same settings reloads them and skips the top-up loop, so it uses exactly the same calibration problems.
"""),
    code(r'''
sd21 = step_dir('2.1', 'labels')
cal_path = f'{DATA_DIR}/calibration.csv'
state_path = f'{DATA_DIR}/calibration_state.json'   # dropped groups + exhausted cells, with reasons
cal = data.load_set(DATA_DIR, 'calibration')
cal['success'] = read_bool(cal['success'])
CALIB_TAG = hashlib.sha1(json.dumps({'cells': cells, 'min_per_group': MIN_PER_GROUP, 'caps': [CALIB_CAP_PER_CAT, CALIB_CAP_TOTAL],
                                     'group_max': GROUP_MAX, 'cap_override': CALIB_CAP_OVERRIDE, 'group_max_override': GROUP_MAX_OVERRIDE, 'topup_min': TOPUP_MIN, 'rounds': TOPUP_ROUNDS, 'retry': RETRY_SIGNAL},
                                    sort_keys=True).encode()).hexdigest()[:8]
state = json.load(open(state_path)) if os.path.exists(state_path) else {}
resume = (cal['success'].notna().all() and state.get('tag') == CALIB_TAG
          and (D.get('calib_size') or {}).get('tag') == CALIB_TAG)

def label(df):
    todo = df['success'].isna()
    if todo.any():
        s = evaluate.label_success(lm, tok, df[todo])
        if SMOKE:   # pythia-14m solves almost nothing: use a deterministic half/half split so the pipeline can run
            print(f'SMOKE: real base accuracy {100 * s.mean():.1f}% replaced by id-parity labels')
            s = pd.Series([int(i, 16) % 2 == 0 for i in df.loc[todo, 'id']], index=s.index)
        df.loc[todo, 'success'] = s.values
    assert df['success'].notna().all(), 'unlabelled calibration rows remain'
    df['success'] = df['success'].astype(bool)
    return df

def group_counts(df):
    t = df.groupby(['category', 'group'])['success'].agg(n='size', success='sum')
    t['failure'] = t['n'] - t['success']
    return t

def topup_loop(cal):
    dropped, exhausted = {}, {}   # {(cell, group): reason}, {cell: reason} (exhausted: problem space ran out during a top-up)
    for rnd in range(TOPUP_ROUNDS):
        cal = label(cal)
        cal.to_csv(cal_path, index=False)
        cnt, adds = group_counts(cal), {}
        for c in cells:
            n_cat, need = int((cal['category'] == c).sum()), 0
            cap, gmax = CALIB_CAP_OVERRIDE.get(c, CALIB_CAP_PER_CAT), GROUP_MAX_OVERRIDE.get(c, GROUP_MAX)
            for g in ('small', 'large'):
                if (c, g) in dropped or (c, g) not in cnt.index:
                    continue
                n, s, f = cnt.loc[(c, g), ['n', 'success', 'failure']].astype(int)
                p = s / n
                k_s = 0 if s >= MIN_PER_GROUP else (math.inf if p == 0 else (MIN_PER_GROUP - s) / p)
                k_f = 0 if f >= MIN_PER_GROUP else (math.inf if p == 1 else (MIN_PER_GROUP - f) / (1 - p))
                k = max(k_s, k_f)
                if k > 0 and n + k > gmax:
                    dropped[(c, g)] = f'would need ~{k:.0f} more problems (has {n}; GROUP_MAX {gmax})'; print(f'drop {c}/{g}:', dropped[(c, g)])
                else:
                    need = max(need, 2 * k)   # fresh problems split ~half/half over the two groups
            room_left = min(cap - n_cat, CALIB_CAP_TOTAL - len(cal) - sum(adds.values()))
            if need > 0 and room_left > 0 and c not in exhausted:
                adds[c] = int(min(room_left, max(math.ceil(1.1 * need), TOPUP_MIN)))
        if not adds:
            break
        print(f'round {rnd}: topping up', adds)
        for c, k in adds.items():
            n0 = len(cal)
            cal = data.top_up_cell(cal, c, cells[c], k, SEED, exclude_ids=other_ids)
            if len(cal) - n0 < k:
                exhausted[c] = f'space exhausted ({len(cal) - n0} of {k} added in round {rnd})'; print(f'{c}:', exhausted[c], '; no further top-ups')
    cal = label(cal)   # rows added in the last round (all rounds used) are labelled too
    cal.to_csv(cal_path, index=False)
    for (c, g), r in group_counts(cal).iterrows():   # anything still short is dropped
        if (c, g) not in dropped and min(r['success'], r['failure']) < MIN_PER_GROUP:
            dropped[(c, g)] = f'still short ({r["success"]} successes, {r["failure"]} failures) at the caps'; print(f'drop {c}/{g}:', dropped[(c, g)])
    json.dump({'tag': CALIB_TAG, 'dropped_groups': {f'{c}|{g}': v for (c, g), v in dropped.items()}, 'exhausted_cells': exhausted},
              open(state_path, 'w'), indent=1)
    return cal, dropped, exhausted

if resume:
    dropped = {tuple(k.split('|')): v for k, v in state['dropped_groups'].items()}
    exhausted = state['exhausted_cells']
    print(f'resuming: labelled calibration pool ({len(cal)}) and {state_path} match tag {CALIB_TAG}; top-up loop skipped')
else:
    tok, lm = load_lm(MODEL)
    cal, dropped, exhausted = topup_loop(cal)
    del lm; free()
cnt = group_counts(cal)
cnt['dropped'] = [k in dropped for k in cnt.index]
cnt.to_csv(f'{sd21}/group_counts.csv')
display(cnt)
used = cal[[(c, g) not in dropped for c, g in zip(cal['category'], cal['group'])]].reset_index(drop=True)
no_groups = [c for c in cells if c not in set(used['category'])]
if no_groups:
    print('WARNING: categories with no usable group (no contrast possible):', no_groups)
D.decide('calib_size', {'tag': CALIB_TAG, 'total': len(used), 'pool': len(cal), 'per_cell': used.groupby('category').size().to_dict(),
                        'per_group': {f'{c}|{g}': {k: int(v) for k, v in r.items() if k != 'dropped'} for (c, g), r in cnt.iterrows()},
                        'dropped_groups': {f'{c}|{g}': v for (c, g), v in sorted(dropped.items())}, 'exhausted_cells': exhausted,
                        'cap_override': CALIB_CAP_OVERRIDE, 'group_max_override': GROUP_MAX_OVERRIDE,
                        'path': rel(cal_path), 'state': rel(state_path)},
         f'step 2.1: target ≥ {MIN_PER_GROUP} successes and failures per group; caps {CALIB_CAP_PER_CAT}/category, {CALIB_CAP_TOTAL} total, GROUP_MAX {GROUP_MAX}; per-cell exceptions (D65): caps {CALIB_CAP_OVERRIDE}, GROUP_MAX {GROUP_MAX_OVERRIDE}; {len(dropped)} groups dropped' + (' (resumed from saved state)' if resume else ''), NB)
wb_log('2.1', 'labels', tables={'group_counts': cnt.reset_index()}, summary={'calib_total': len(used), 'n_dropped_groups': len(dropped)})
'''),

    md("""
## Step 2.2: Make corrupted twins
Each calibration problem's twin (one input number changed; the authors' rule for Sequence and Function) was made by `data.py` when the problem was generated.
**Check:** every twin has the same number of tokens and a different answer; any problem that fails is removed and reported.
"""),
    code(r'''
sd22 = step_dir('2.2', 'twins')
tok = AutoTokenizer.from_pretrained(MODEL)
ntok = lambda s: len(tok(s, add_special_tokens=False)['input_ids'])
ok_len = np.array([ntok(p) == ntok(q) for p, q in zip(used['prompt'], used['corrupt_prompt'])])
ok_ans = (used['answer'] != used['corrupt_answer']).to_numpy()
bad = used[~(ok_len & ok_ans)]
bad.to_csv(f'{sd22}/bad_twins.csv', index=False)
print(f'{len(used) - len(bad)}/{len(used)} twins pass (same token count: {ok_len.mean():.3f}, different answer: {ok_ans.mean():.3f})')
used = used[ok_len & ok_ans].reset_index(drop=True)
used.to_csv(f'{sd22}/calibration_used.csv', index=False)
wb_log('2.2', 'twins', summary={'n_ok': len(used), 'n_bad': len(bad)})
'''),

    md("""
## Step 2.3: Is EAP-IG accurate enough at 5 steps?
On 100 calibration problems, runs EAP-IG with 5 and 20 steps and compares (a) each problem's edge scores (rank correlation) and (b) AttrSize's top modules at the medium budget.
**Overlap** of two module sets = fraction shared, |A∩B| / max(|A|, |B|) (not Jaccard).
**Rule:** if AttrSize's top modules overlap by **≥ 80%** (with high per-problem correlation), use 5 steps; otherwise use 20 (~4× longer for step 2.4). A retry after a failed signal check always uses 20.
"""),
    code(r'''
from scipy.stats import spearmanr
sd23 = step_dir('2.3', 'ig_steps')
hooked = attribution.load_hooked(MODEL)

def top_set(vec, unit='module', b='medium'):
    sc = dict(zip(MODULES, vec))
    ranked = select.rank(sc) if unit == 'module' else select.rank(select.layer_scores(sc, MODEL))
    return budget.fill_budget(ranked, BUDGETS[b], MODEL, rank=RANK, unit=unit)

if RETRY_SIGNAL:
    IG_STEPS, ig_ev = IG_STEPS_HIGH, 'step 2.7 retry: 20 IG steps'
else:
    per = math.ceil(IG_CHECK_N / used['category'].nunique())
    chk = pd.concat([d.sample(min(len(d), per), random_state=SEED) for _, d in used.groupby('category')]).head(IG_CHECK_N)
    res = {}
    for k in (IG_STEPS_LOW, IG_STEPS_HIGH):
        d = attribution.per_problem_scores(hooked, chk, f'{BIG}/scores/{NB}_igcheck_s{k}', ig_steps=k, batch_size=ATTR_BATCH)
        res[k] = attribution.load_scores(d)
    (S5, edges, _), (S20, _, _) = res[IG_STEPS_LOW], res[IG_STEPS_HIGH]
    rho = np.array([spearmanr(a, b).statistic for a, b in zip(S5, S20)])
    M_half = scoring.edge_module_matrix(edges, MODEL, 'half')
    sets = [set(top_set(scoring.module_scores(scoring.edge_scores('attrsize', S, chk), M_half)).placement) for S in (S5, S20)]
    overlap = shared(*sets)
    print(f'median per-problem Spearman {np.median(rho):.3f}; AttrSize top-module overlap (fraction shared) {overlap:.2f}')
    borderline('AttrSize overlap', overlap, IG_OVERLAP_MIN, BORDER)
    IG_STEPS = IG_STEPS_LOW if (overlap >= IG_OVERLAP_MIN and np.median(rho) >= IG_RHO_MIN) else IG_STEPS_HIGH
    ig_ev = f'step 2.3 on {len(chk)} problems: AttrSize medium-budget overlap (fraction shared) {overlap:.2f} (need ≥ {IG_OVERLAP_MIN}), median Spearman {np.median(rho):.3f} (guide ≥ {IG_RHO_MIN})'
    pd.DataFrame({'id': chk['id'].values, 'spearman': rho}).to_csv(f'{sd23}/per_problem_spearman.csv', index=False)
    wb_log('2.3', 'ig_steps', summary={'overlap': overlap, 'median_spearman': float(np.median(rho)), 'ig_steps': IG_STEPS})
print('IG steps:', IG_STEPS)
D.decide('ig_steps', IG_STEPS, ig_ev, NB)
'''),

    md("""
## Step 2.4: Score every edge on every calibration problem
Runs EAP-IG one problem at a time (batched only across problems of equal length, which is exact). Each problem's edge scores are divided by the sum of their absolute values, so they become signed shares of that problem's effect.
Saved in chunks on Drive (`big/scores/`); a disconnected run resumes from the finished chunks.
"""),
    code(r'''
t0 = time.time()
scores_dir = f'{BIG}/scores/{NB}_calib_ig{IG_STEPS}' + ('_retry' if RETRY_SIGNAL else '')
attribution.per_problem_scores(hooked, used, scores_dir, ig_steps=IG_STEPS, batch_size=ATTR_BATCH)
S, edges, ids = attribution.load_scores(scores_dir)
meta = used.set_index('id').loc[ids].reset_index()
meta['success'] = meta['success'].astype(bool)
print(f'S: {S.shape[0]} problems x {S.shape[1]} edges ({time.time() - t0:.0f} s); max |row sum - 1| = {np.abs(np.abs(S).sum(1) - 1).max():.3g}')
wb_log('2.4', 'attribution', summary={'n_problems': S.shape[0], 'n_edges': S.shape[1], 'minutes': (time.time() - t0) / 60,
                                      'scores_dir': rel(scores_dir)})
'''),

    md("""
## Step 2.5: Find the success and failure circuits
For each category, the success circuit is the top 5% of edges by average share over its successes, and the failure circuit the same over its failures; each average weights the two answer-size groups equally.
**Check:** faithfulness of each circuit (on its own problems) and the overlap of the two circuits. Low faithfulness is a warning, not a stop.
"""),
    code(r'''
sd25 = step_dir('2.5', 'circuits')
if DROP_CATEGORIES:   # step 3.1's flagged categories, dropped with your OK: steps 2.5–2.8 run without them
    keep = ~meta['category'].isin(DROP_CATEGORIES).to_numpy()
    S, meta = S[keep], meta[keep].reset_index(drop=True)
    print(f'dropped {DROP_CATEGORIES}: {int((~keep).sum())} problems removed, {len(meta)} left')
# cached step 2.6/2.7 files are keyed by the settings that produced them, so a retry or a drop recomputes
CACHE_TAG = (f"ig{IG_STEPS}{'_retry' if RETRY_SIGNAL else ''}_"
             + hashlib.sha1('|'.join(sorted(meta['category'].unique())).encode()).hexdigest()[:8])
print('cache tag:', CACHE_TAG)
circ = scoring.circuits(S, meta, CIRCUIT_FRAC)
rows = []
for c, cc in circ.items():
    r = {'category': c, 'n_edges': len(cc['success']),
         'overlap_jaccard': select.jaccard(cc['success'].tolist(), cc['failure'].tolist())}
    for kind, succ in (('success', True), ('failure', False)):
        sub = meta[(meta['category'] == c) & (meta['success'] == succ)]
        sub = sub.sample(min(len(sub), FAITH_N), random_state=SEED)
        r[f'faith_{kind}'] = scoring.faithfulness(hooked, sub, cc[kind], edges)
    rows.append(r)
faith = pd.DataFrame(rows)
faith.to_csv(f'{sd25}/circuits.csv', index=False)
display(faith.round(3))
low = faith[(faith[['faith_success', 'faith_failure']] < FAITH_WARN).any(axis=1)]
if len(low):
    print(f'WARNING: faithfulness below {FAITH_WARN}% for', list(low['category']))
missing = [c for c in cells if c not in circ and c not in DROP_CATEGORIES]
if missing:
    print('WARNING: no circuit (no group with both successes and failures) for', missing)
np.savez(f'{sd25}/circuits.npz', **{f'{c}|{k}': v for c, cc in circ.items() for k, v in cc.items()})
del hooked; free()
wb_log('2.5', 'circuits', tables={'circuits': faith})
'''),

    md("""
## Step 2.6: Turn edge differences into module scores
Scores every module under the four weak-point definitions (differ, underused, misleading, missing) and AttrSize, for each edge-to-module rule (all to source, all to destination, half each); scores are averaged over answer-size groups, then categories.
**Null comparison:** the success/failure labels are shuffled 200 times within each (category, group), and each module's real score is expressed as a z-score against the shuffled ones.
"""),
    code(r'''
import scipy.sparse as sp
sd26 = step_dir('2.6', 'module_scores')
ms_path = f'{sd26}/module_scores_{CACHE_TAG}.csv'
Ms = {r: scoring.edge_module_matrix(edges, MODEL, r) for r in RULES}
M_all = sp.hstack([Ms[r] for r in RULES]).tocsr()   # one null pass scores all three rules
nm = len(MODULES)
split3 = lambda v: dict(zip(RULES, np.split(np.asarray(v), 3)))
if os.path.exists(ms_path):
    ms = pd.read_csv(ms_path, index_col='module')
    print('reusing', ms_path)
else:
    info = models.module_index(MODEL)
    ms = pd.DataFrame({'layer': [info[m].layer for m in MODULES], 'kind': [info[m].kind for m in MODULES]}, index=pd.Index(MODULES, name='module'))
    for r, v in split3(scoring.module_scores(scoring.edge_scores('attrsize', S, meta), M_all)).items():
        ms[f'attrsize|{r}|raw'] = v
    for d in DEFINITIONS:
        t0 = time.time()
        for r, v in split3(scoring.module_scores(scoring.edge_scores(d, S, meta, circ), M_all)).items():
            ms[f'{d}|{r}|raw'] = v
        for r, v in split3(scoring.null_z(S, meta, d, M_all, n=NULL_N, seed=SEED)).items():
            ms[f'{d}|{r}|z'] = v
        print(f'{d}: {time.time() - t0:.0f} s')
    ms.to_csv(ms_path)
display(ms.filter(like='|half|').sort_values('differ|half|raw', ascending=False).head(10).round(4))
wb_log('2.6', 'module_scores', tables={'module_scores': ms.reset_index()})
'''),

    md("""
## Step 2.7: Is the signal real? (go / no-go)
**Stability:** resample the calibration problems 100 times; stability = mean **Jaccard** |A∩B| / |A∪B| between each resample's medium-budget top modules and the full-data selection. **Difference from AttrSize:** overlap = **fraction shared** |A∩B| / max(|A|, |B|) of each definition's top modules with AttrSize's. **Null on or off:** agreement = fraction shared between the null-on and null-off top modules; the null-on stability uses 20 resamples, each scored against 50 label shuffles, and its full-data reference also uses 50 shuffles, so both sides are equally noisy.
**Rules (guides; borderline results are flagged):** the signal is real if the default ("differ") has **stability ≥ 0.5** and **overlap with AttrSize ≤ 0.7**; if the default fails but another definition passes, continue and flag it. If none passes but one misses each guide by ≤ 0.05, continue as a flagged weak pass (D66). Use the null only if it changes the top modules (agreement < 0.8) **and** makes them more stable. If no definition passes or near-misses: retry with 20 IG steps and a larger calibration set (`RETRY_SIGNAL = True`); if it still fails, continue as an honest negative test.
"""),
    code(r'''
sd27 = step_dir('2.7', 'signal')
st_path = f'{sd27}/stability_{CACHE_TAG}.csv'

def boot_null(d):
    """Null-on stability as scoring.bootstrap_topk(null=True), except that the full-data reference uses the same
    NULL_N_BOOT shuffles as each resample (bootstrap_topk fixes it at 200), so reference and resamples are equally noisy."""
    Sd, rng, rows0 = scoring._on_device(S), np.random.default_rng(SEED), np.arange(len(meta))
    zsel = lambda rows: scoring._top_set(scoring._z(d, Sd, meta, Ms['half'], rows, NULL_N_BOOT, rng, None, CIRCUIT_FRAC),
                                         MODEL, 'medium', 'module', rank=RANK)
    ref, groups = zsel(rows0), list(scoring._cell_index(meta).values())
    return float(np.mean([select.jaccard(ref, zsel(np.concatenate([rng.choice(g, len(g)) for g in groups])))
                          for _ in range(BOOT_NULL_N)]))

if os.path.exists(st_path):
    stab = pd.read_csv(st_path, index_col=0)
else:
    stab = pd.DataFrame({u: {d: scoring.bootstrap_topk(S, meta, d, Ms['half'], MODEL, 'medium', u, n=BOOT_N, seed=SEED)
                             for d in DEFINITIONS + ['attrsize']} for u in UNITS})
    stab['module_null'] = np.nan
    stab.loc['differ', 'module_null'] = boot_null('differ')
    stab.to_csv(st_path)
col = lambda d, r='half', kind='raw': ms[f'{d}|{r}|{kind}'].to_numpy()
tops = lambda d, kind, u='module': set(top_set(col(d, 'half', kind), u).placement)
agree = shared(tops('differ', 'z'), tops('differ', 'raw'))
use_null = bool(agree < NULL_AGREE_MAX and stab.loc['differ', 'module_null'] > stab.loc['differ', 'module'])
print(f"null on vs off agreement {agree:.2f}; stability null-on {stab.loc['differ', 'module_null']:.2f} vs off {stab.loc['differ', 'module']:.2f} -> use_null = {use_null}")
borderline('null agreement', agree, NULL_AGREE_MAX, BORDER)
if use_null:   # stability of the other definitions under the null, as the decision uses it
    for d in DEFINITIONS[1:]:
        if np.isnan(stab.loc[d, 'module_null']):
            stab.loc[d, 'module_null'] = boot_null(d)
    stab.to_csv(st_path)
kind = 'z' if use_null else 'raw'
attr_top = tops('attrsize', 'raw')
sig = pd.DataFrame({'stability': [stab.loc[d, 'module_null' if use_null else 'module'] for d in DEFINITIONS],
                    'stability_layer': [stab.loc[d, 'layer'] for d in DEFINITIONS],
                    'overlap_attrsize': [shared(tops(d, kind), attr_top) for d in DEFINITIONS]}, index=DEFINITIONS)
sig['passes'] = (sig['stability'] >= STABILITY_MIN) & (sig['overlap_attrsize'] <= OVERLAP_MAX)
sig['near_miss'] = ~sig['passes'] & (sig['stability'] >= STABILITY_MIN - BORDER) & (sig['overlap_attrsize'] <= OVERLAP_MAX + BORDER)   # D66
sig.to_csv(f'{sd27}/signal.csv')
display(stab.round(3)); display(sig.round(3))
for d in DEFINITIONS:
    borderline(f'{d} stability', sig.loc[d, 'stability'], STABILITY_MIN, BORDER)
    borderline(f'{d} overlap with AttrSize', sig.loc[d, 'overlap_attrsize'], OVERLAP_MAX, BORDER)
passing = list(sig.index[sig['passes']]) or list(sig.index[sig['near_miss']])   # near-misses count only if nothing passes (D66)
if sig.loc['differ', 'passes']:
    status = 'pass'
elif sig['passes'].any():
    status = 'pass_other_definition'
    print(f'FLAG: the default "differ" fails but {passing} pass; continuing')
elif passing:
    status = 'pass_weak'
    print(f'FLAG: no definition passes, but {passing} miss by ≤ {BORDER}; continuing as a weak pass (D66)')
else:
    status = 'negative_test' if (RETRY_SIGNAL or OVERRIDE_NEGATIVE_RESULT) else 'retry_needed'
D.decide('use_null', use_null, f'step 2.7: null-on/off agreement (fraction shared) {agree:.2f} (use if < {NULL_AGREE_MAX}) and stability (mean Jaccard) null-on {stab.loc["differ", "module_null"]:.2f} '
         f'({BOOT_NULL_N} resamples; reference and each resample {NULL_N_BOOT} shuffles) vs off {stab.loc["differ", "module"]:.2f} ({BOOT_N} resamples)', NB)
D.decide('signal_ok', {'ok': bool(passing), 'status': status, 'passing_definitions': passing,
                       'stability': sig['stability'].round(4).to_dict(), 'overlap_attrsize': sig['overlap_attrsize'].round(4).to_dict(),
                       'retry': RETRY_SIGNAL},
         f'step 2.7 (medium budget, module unit, half rule, null {"on" if use_null else "off"}): stability (mean Jaccard) ≥ {STABILITY_MIN} and AttrSize overlap (fraction shared) ≤ {OVERLAP_MAX}', NB)
wb_log('2.7', 'signal', tables={'stability': stab.reset_index(names='definition'), 'signal': sig.reset_index(names='definition')},
       summary={'status': status, 'use_null': use_null, 'null_agreement': agree})
gate(status != 'retry_needed', 'Signal check failed for every definition: set RETRY_SIGNAL = True (20 IG steps, larger calibration set) '
     'and run again; set OVERRIDE_NEGATIVE_RESULT = True to continue as a negative test instead.')
if status == 'negative_test':
    print('NEGATIVE RESULT: continuing Notebooks 3–4 as an honest negative test; do not recommend ContrastLoRA for RAFT.')
'''),

    md("""
## Step 2.8: Write out every candidate placement
Runs the budget filler for every option Notebook 3 might choose: ContrastLoRA (4 definitions × 3 edge-to-module rules × modules or whole layers × 3 budgets), AttrSize (3 rules × 2 units × 3 budgets) and a fixed set of random placements.
Writes every set with its exact parameter count (`candidate_sets.json`, with the module scores for the update collaborator) and a table of how much the methods' sets overlap at the medium budget.
"""),
    code(r'''
sd28 = step_dir('2.8', 'candidates')
kind = 'z' if use_null else 'raw'
sets = {}
def add(key, sel, **info):
    sets[key] = {**info, 'units': sel.units, 'placement': sel.placement, 'params': sel.params}
for u in UNITS:
    for b in BUDGETS:
        for r in RULES:
            for d in DEFINITIONS:
                add(f'contrast|{d}|{r}|{u}|{b}', top_set(col(d, r, kind), u, b), method='contrast', definition=d, rule=r, unit=u, budget=b)
            add(f'attrsize|{r}|{u}|{b}', top_set(col('attrsize', r, 'raw'), u, b), method='attrsize', definition='attrsize', rule=r, unit=u, budget=b)
        for s in range(N_RANDOM):
            add(f'random|{s}|{u}|{b}', budget.fill_budget(budget.random_ranking(MODEL, u, s), BUDGETS[b], MODEL, rank=RANK, unit=u),
                method='random', seed=s, unit=u, budget=b)
cand_path = f'{sd28}/candidate_sets.json'
ms.to_csv(f'{sd28}/module_scores.csv')
json.dump({'model_id': MODEL, 'rank': RANK, 'budgets': BUDGETS, 'use_null': use_null, 'ig_steps': IG_STEPS,
           'score_kind': kind, 'dropped_categories': DROP_CATEGORIES, 'module_scores': rel(f'{sd28}/module_scores.csv'),
           'key_format': 'contrast|<definition>|<rule>|<unit>|<budget>, attrsize|<rule>|<unit>|<budget>, random|<seed>|<unit>|<budget>',
           'sets': sets}, open(cand_path, 'w'), indent=1)
print(f'{len(sets)} candidate sets ->', cand_path)
ov = []
for u in UNITS:
    names = [f'contrast|{d}|half|{u}|medium' for d in DEFINITIONS] + [f'attrsize|half|{u}|medium', f'random|0|{u}|medium']
    labels = DEFINITIONS + ['attrsize', 'random0']
    ov.append(pd.DataFrame([[select.jaccard(sets[a]['placement'], sets[b]['placement']) for b in names] for a in names],
                           index=[f'{u}:{l}' for l in labels], columns=labels))
overlap = pd.concat(ov)
overlap.to_csv(f'{sd28}/overlap_medium.csv')
display(overlap.round(2))
params = pd.DataFrame([{'key': k, 'params': v['params'], 'budget_target': BUDGETS[v['budget']]} for k, v in sets.items()])
params['rel_error'] = params['params'] / params['budget_target'] - 1
print('largest relative budget miss:', round(float(params['rel_error'].abs().max()), 3))
D.decide('candidate_sets_path', rel(cand_path), f'step 2.8: {len(sets)} sets (null {"on" if use_null else "off"}, {IG_STEPS} IG steps, dropped categories {DROP_CATEGORIES or "none"})', NB)
wb_log('2.8', 'candidates', tables={'overlap_medium': overlap.reset_index(names='set'), 'params': params})
'''),
] + final_cells("[f'{OUT}/step2.1_labels/group_counts.csv', f'{OUT}/step2.5_circuits/circuits.csv', f'{OUT}/step2.7_signal/signal.csv', f'{OUT}/step2.8_candidates/candidate_sets.json', f'{OUT}/step2.8_candidates/module_scores.csv', f'{OUT}/step2.8_candidates/overlap_medium.csv']")


# ============================================================================= NB3

NB3 = [
    md("""
# Notebook 3: Make the remaining choices *(~4.5 A100-hours; good overnight run)*
Decides the learning rate per budget, whether placement matters at all, whether to place adapters on whole layers or single modules, which weak-point definition to use, and which edge-to-module rule (ROADMAP §6).
**Data:** every run trains on **train** and is scored on **validation**; the test set is kept for Notebook 4. Steps run in order because each needs the previous one's answer.
"""),
    code(SETUP),
    md("## §0.1 Config"),
    code(r'''
SMOKE = not FULL
NB = 'nb3_dev'
MODEL = 'EleutherAI/pythia-1.4b-deduped'
RANK = 32                          # §1
EPOCHS = 4                         # plan contract 1.6
LRS = [2e-4, 4e-4, 8e-4]           # step 3.1: centred on CircuitLoRA's 4e-4
LR_CENTER = 4e-4                   # step 3.1: tie-break towards this rate
LR_TIE = 0.5                       # step 3.1: rates within 0.5 points are tied
N_LR_PLACEMENTS = 2                # step 3.1: random module placements per (rate, budget)
FLAG_ACC = 90.0                    # step 3.1 re-check: flag categories above 90% validation accuracy
N_LAYER_PLACEMENTS = 7             # step 3.2: random layer placements (1 seed each)
N_MODULE_PLACEMENTS = 7            # step 3.2: random module placements (1 seed each)
NOISE_SEEDS = 6                    # step 3.2: one placement trained with 6 seeds
SPREAD_FACTOR = 2.0                # step 3.2: placement matters if a spread ≥ 2 × seed noise
N_SMALL_FOLLOWUP = 4               # step 3.2: per unit at the small budget if flat (~8 runs)
DEFINITIONS = ['differ', 'underused', 'missing', 'misleading']   # step 3.3
DEFAULT_DEF = 'differ'
DEF_SEEDS = 2                      # step 3.3
TIE_POINTS = 1.5                   # steps 3.3 / 3.4: within 1.5 points of the default → keep the default
MAP_SEEDS = 2                      # step 3.4
RUN_STEP_3_4 = True                # step 3.4 is the first thing to cut if short on time
if SMOKE:
    MODEL = 'EleutherAI/pythia-14m'
    EPOCHS = 1
    N_LAYER_PLACEMENTS, N_MODULE_PLACEMENTS, NOISE_SEEDS, N_SMALL_FOLLOWUP = 3, 3, 2, 2
    DEF_SEEDS, MAP_SEEDS = 1, 1
BUDGETS = models.budgets(MODEL, RANK)
print('SMOKE' if SMOKE else 'FULL', MODEL, BUDGETS)
'''),
    code(HELPERS),
    md("## §0.2 Prerequisites\nNeeds Notebook 1's categories and data, and Notebook 2's signal check and candidate sets."),
    code(r'''
D.require('cells', 'split_sizes', 'calib_size', 'ig_steps', 'use_null', 'signal_ok', 'candidate_sets_path')
OVERRIDE_NEGATIVE_RESULT = False
DATA_DIR = os.path.join(ROOT, D['split_sizes']['data_dir'])
TRAIN_CSV, VAL_CSV = f'{DATA_DIR}/train.csv', f'{DATA_DIR}/validation.csv'
CAND = json.load(open(os.path.join(ROOT, D['candidate_sets_path'])))
SETS = CAND['sets']
assert CAND['model_id'] == MODEL, f"candidate sets were made for {CAND['model_id']}, this notebook trains {MODEL}"
sig = D['signal_ok']
gate(sig['status'] != 'retry_needed', 'Notebook 2 asked for a retry of the signal check (RETRY_SIGNAL = True); run it first.')
NEGATIVE = sig['status'] == 'negative_test'
if NEGATIVE:
    print('Signal check failed: this notebook continues as an honest negative test.')
CKPT = f'{BIG}/checkpoints/{NB}'
DATA_TAG = cells_tag(D['cells'])   # every run config carries it

def run_set(step, method, key, lr, seed=0):
    """Train one candidate set on train, score on validation (cached in runs.csv)."""
    s = SETS[key]
    return train.run(run_cfg(step, method, s['placement'], lr, s['budget'], TRAIN_CSV, VAL_CSV, 'validation', seed=seed),
                     RUNS_CSV, f'{CKPT}/step{step}')

def row_info(r, **kw):
    return {**kw, 'acc': float(r['acc']), 'n_params': int(r['n_params']), 'minutes': float(r['minutes']),
            **{k: float(v) for k, v in r.items() if k.startswith('acc_')}}
'''),

    md("""
## Step 3.1: Learning rate for each budget (18 runs)
3 learning rates (2e-4, 4e-4, 8e-4) × 3 budgets × 2 random **module** placements.
**Rule:** for each budget, take the rate with the best average validation accuracy; if two are within 0.5 points, take the one closer to 4e-4. **Re-check:** any category above 90% validation accuracy at the chosen rates is flagged. To drop one (with your OK): list it in Notebook 2's `DROP_CATEGORIES` and re-run Notebook 2 from step 2.5 (no new attribution; the cached module scores and stability are keyed by the category list, so they are recomputed), then re-run this notebook.
"""),
    code(r'''
sd31 = step_dir('3.1', 'lr')
rows = []
for b in BUDGETS:
    for lr in LRS:
        for p in range(N_LR_PLACEMENTS):
            r = run_set('3.1_lr', f'random{p:02d}', f'random|{p}|module|{b}', lr)
            rows.append(row_info(r, budget=b, lr=lr, placement=p))
t31 = pd.DataFrame(rows)
t31.to_csv(f'{sd31}/runs.csv', index=False)
mean31 = t31.groupby(['budget', 'lr'])['acc'].mean().unstack()
display(mean31.round(2))
LR = {}
for b in BUDGETS:
    m = mean31.loc[b]
    tied = [lr for lr in LRS if m[lr] >= m.max() - LR_TIE]
    LR[b] = min(tied, key=lambda lr: (round(abs(math.log(lr / LR_CENTER)), 9), -m[lr]))   # equally close: more accurate (D58)
    if len(tied) > 1:
        print(f'{b}: rates {tied} within {LR_TIE} points; taking the one closest to {LR_CENTER}')
print('learning rate per budget:', LR)
chosen = pd.concat([t31[(t31['budget'] == b) & (t31['lr'] == LR[b])] for b in BUDGETS])
cat_acc = chosen.filter(like='acc_').mean().dropna()
cat_acc = cat_acc[[c[4:] in D['cells'] for c in cat_acc.index]]
flagged = [c[4:] for c, v in cat_acc.items() if v > FLAG_ACC]
print('validation accuracy per category at the chosen rates:\n', cat_acc.round(1).to_string())
if flagged:
    print(f'FLAG: above {FLAG_ACC}%: {flagged}. To drop one (with your OK), list it in Notebook 2\'s DROP_CATEGORIES and re-run Notebook 2 from step 2.5.')
fig, ax = plt.subplots(figsize=(5, 3.5))
for b in BUDGETS:
    ax.plot(LRS, mean31.loc[b, LRS], marker='o', label=b)
ax.set_xscale('log'); ax.set_xlabel('learning rate'); ax.set_ylabel('validation accuracy (%)'); ax.legend(); ax.set_title('Step 3.1')
f31 = save_fig(fig, f'{sd31}/lr.png')
D.decide('lr_per_budget', LR, f'step 3.1: mean validation accuracy {mean31.round(2).to_dict("index")}; tie rule {LR_TIE} points → closest to {LR_CENTER}', NB)
D.decide('flagged_categories', flagged, f'step 3.1 re-check: categories above {FLAG_ACC}% validation accuracy at the chosen rates', NB)
wb_log('3.1', 'lr', tables={'runs': t31, 'mean': mean31.reset_index()}, figures=[f31])
'''),

    md("""
## Step 3.2: Does placement matter? Layers or modules? (20 runs, medium budget)
7 random layer placements (2 whole layers each), 7 random module placements, and 1 placement trained with 6 seeds to measure seed noise.
**Rules (rough guides):** spread = standard deviation of validation accuracy over the 7 placements of each unit; seed noise = standard deviation over the 6 seeds. **Placement matters** if either spread is at least **twice** the seed noise. **Unit:** the one with the larger spread; if the spreads differ by less than the seed noise, modules. If placement doesn't matter, repeat at the small budget (~8 runs); still flat → continue, with the claim narrowed to the budget sweep.
"""),
    code(r'''
sd32 = step_dir('3.2', 'pilot')
lr = LR['medium']
rows = []
def pilot_step(unit, i):   # random module placements 0..N_LR_PLACEMENTS-1 are step 3.1's runs at this rate: reused, not retrained
    return '3.1_lr' if unit == 'module' and i < N_LR_PLACEMENTS else '3.2_pilot'

for i in range(N_LAYER_PLACEMENTS):
    rows.append(row_info(run_set('3.2_pilot', f'random_layer{i:02d}', f'random|{i}|layer|medium', lr), unit='layer', placement=i, seed=0, kind='placement'))
for i in range(N_MODULE_PLACEMENTS):
    rows.append(row_info(run_set(pilot_step('module', i), f'random{i:02d}', f'random|{i}|module|medium', lr), unit='module', placement=i, seed=0, kind='placement'))
noise_key = f'random|{N_MODULE_PLACEMENTS}|module|medium'   # a placement not among the 7 above
for s in range(NOISE_SEEDS):
    rows.append(row_info(run_set('3.2_pilot', f'random{N_MODULE_PLACEMENTS:02d}', noise_key, lr, seed=s), unit='module', placement=N_MODULE_PLACEMENTS, seed=s, kind='seed'))
t32 = pd.DataFrame(rows)
pl = t32[t32['kind'] == 'placement']
spread = pl.groupby('unit')['acc'].std()
noise = t32[t32['kind'] == 'seed']['acc'].std()
matters = bool(spread.max() > 0 and spread.max() >= SPREAD_FACTOR * noise)
unit = 'module' if abs(spread['layer'] - spread['module']) < noise or spread['layer'] == spread['module'] else spread.idxmax()
print(f"spread: layer {spread['layer']:.2f}, module {spread['module']:.2f}; seed noise {noise:.2f} → placement matters: {matters}; unit: {unit}")
borderline('max spread / seed noise', spread.max() / noise if noise > 0 else None, SPREAD_FACTOR, 0.3)

# Checks (reported, not used to decide): accuracy vs parameter count; module placements: accuracy vs MLP share
info = models.module_index(MODEL)
def mlp_share(key):
    p = SETS[key]['placement']
    return sum(info[m].cost(r) for m, r in p.items() if info[m].kind in ('mlp_in', 'mlp_out', 'gate', 'up', 'down')) / SETS[key]['params']
pl = pl.assign(mlp_share=[mlp_share(f"random|{int(i)}|{u}|medium") for i, u in zip(pl['placement'], pl['unit'])])
r_params = np.corrcoef(pl['n_params'], pl['acc'])[0, 1]
mod = pl[pl['unit'] == 'module']
r2_mlp = np.corrcoef(mod['mlp_share'], mod['acc'])[0, 1] ** 2
print(f'accuracy vs parameter count: r = {r_params:.2f}; module placements, accuracy vs MLP share: R² = {r2_mlp:.2f}')
if r2_mlp > 0.5:
    print('NOTE: MLP share explains most of the module-level spread: placement effects are partly a module-type effect.')
fig, axs = plt.subplots(1, 2, figsize=(9, 3.5))
for u, g in pl.groupby('unit'):
    axs[0].scatter(g['n_params'], g['acc'], label=u)
axs[0].set_xlabel('trainable parameters'); axs[0].set_ylabel('validation accuracy (%)'); axs[0].legend()
axs[1].scatter(mod['mlp_share'], mod['acc']); axs[1].set_xlabel('share of parameters in MLP modules')
f32 = save_fig(fig, f'{sd32}/checks.png')

small = None
if not matters:
    print('Placement looks flat at the medium budget: repeating at the small budget.')
    rs = [row_info(run_set(pilot_step(u, i), f'random{"_layer" if u == "layer" else ""}{i:02d}', f'random|{i}|{u}|small', LR['small']), unit=u, placement=i)
          for u in ('layer', 'module') for i in range(N_SMALL_FOLLOWUP)]
    ts = pd.DataFrame(rs); ts.to_csv(f'{sd32}/small_budget.csv', index=False)
    ss = ts.groupby('unit')['acc'].std()
    small = {'spread_layer': float(ss['layer']), 'spread_module': float(ss['module']), 'matters': bool(ss.max() > 0 and ss.max() >= SPREAD_FACTOR * noise)}
    print('small budget:', small, '(compared with the medium-budget seed noise)')
t32.to_csv(f'{sd32}/runs.csv', index=False)
pm = {'matters': matters, 'spread_layer': float(spread['layer']), 'spread_module': float(spread['module']), 'seed_noise': float(noise),
      'r_acc_params': fin(r_params), 'r2_acc_mlp_share': fin(r2_mlp), 'small_budget': small,
      'claim': 'placement matters' if matters else ('placement matters at the small budget' if small and small['matters'] else 'narrowed to the budget sweep')}
D.decide('placement_matters', pm, f'step 3.2: max spread ≥ {SPREAD_FACTOR} × seed noise', NB)
D.decide('unit', unit, f"step 3.2: spreads layer {spread['layer']:.2f} / module {spread['module']:.2f}, seed noise {noise:.2f}; modules if they differ by less than the noise", NB)
wb_log('3.2', 'pilot', tables={'runs': t32}, figures=[f32], summary={k: v for k, v in pm.items() if isinstance(v, (bool, float)) and v is not None})
'''),

    md("""
## Step 3.3: Which definition of "weak" works best? (≤ 10 runs)
Trains each definition's medium-budget set, plus AttrSize's, with 2 seeds, using the chosen unit and the half-and-half edge rule; identical sets are trained once.
**Rule:** best average validation accuracy wins; if the winner is within 1.5 points of the default ("differ"), choose "differ". The runner-up is recorded for Notebook 5. **If AttrSize beats every definition by more than 1.5 points:** continue as a negative test.
"""),
    code(r'''
sd33 = step_dir('3.3', 'definition')

def train_sets(step, keys, seeds, lr):
    """{name: mean acc}; a set identical to one already trained reuses its runs."""
    done, res, rows = {}, {}, []
    for name, key in keys.items():
        sig_ = frozenset(SETS[key]['placement'].items())
        if sig_ not in done:
            rs = [run_set(step, name.replace('|', '_'), key, lr, seed=s) for s in range(seeds)]
            done[sig_] = (name, rs)
        first, rs = done[sig_]
        res[name] = float(np.mean([float(r['acc']) for r in rs]))
        rows += [row_info(r, name=name, key=key, trained_as=first, seed=s) for s, r in enumerate(rs)]
    return res, pd.DataFrame(rows)

keys = {f'contrast_{d}': f'contrast|{d}|half|{unit}|medium' for d in DEFINITIONS}
keys['attrsize'] = f'attrsize|half|{unit}|medium'
res33, t33 = train_sets('3.3_definition', keys, DEF_SEEDS, LR['medium'])
t33.to_csv(f'{sd33}/runs.csv', index=False)
acc = {d: res33[f'contrast_{d}'] for d in DEFINITIONS}
best = max(acc, key=acc.get)
definition = DEFAULT_DEF if acc[best] - acc[DEFAULT_DEF] <= TIE_POINTS else best
runner_up = max((d for d in DEFINITIONS if d != definition), key=acc.get)
negative_33 = res33['attrsize'] - max(acc.values()) > TIE_POINTS
print(pd.Series(res33).round(2).to_string())
print(f'definition: {definition} (best {best}); runner-up: {runner_up}')
borderline(f'{best} − {DEFAULT_DEF}', acc[best] - acc[DEFAULT_DEF], TIE_POINTS, 0.3)
if negative_33:
    print(f'NEGATIVE: AttrSize beats every definition by more than {TIE_POINTS} points: continuing as a negative test.')
D.decide('definition', definition, f'step 3.3 ({unit}, half rule, {DEF_SEEDS} seeds): mean validation accuracy {pd.Series(res33).round(2).to_dict()}; '
         f'within {TIE_POINTS} of "{DEFAULT_DEF}" → "{DEFAULT_DEF}"' + ('; AttrSize beats every definition (negative test)' if negative_33 else ''), NB)
D.decide('definition_runner_up', runner_up, 'step 3.3: second-best definition (re-checked on Llama-2 in Notebook 5)', NB)
wb_log('3.3', 'definition', tables={'runs': t33}, summary={**res33, 'negative': negative_33})
'''),

    md("""
## Step 3.4: Which edge-to-module rule? (4 runs; first thing to cut if short on time)
The chosen definition with all-to-source and all-to-destination, 2 seeds each (half-and-half already ran in step 3.3).
**Rule:** best average; within 1.5 points of half-and-half → keep half-and-half. With `RUN_STEP_3_4 = False` the rule stays half-and-half.
"""),
    code(r'''
sd34 = step_dir('3.4', 'mapping')
res34 = {'half': res33[f'contrast_{definition}']}
if RUN_STEP_3_4:
    keys = {r: f'contrast|{definition}|{r}|{unit}|medium' for r in ('source', 'destination')}
    rr, t34 = train_sets('3.4_mapping', keys, MAP_SEEDS, LR['medium'])
    res34.update(rr)
    t34.to_csv(f'{sd34}/runs.csv', index=False)
best_rule = max(res34, key=res34.get)
mapping = 'half' if res34[best_rule] - res34['half'] <= TIE_POINTS else best_rule
print(pd.Series(res34).round(2).to_string(), '\nmapping:', mapping)
D.decide('mapping', mapping, f'step 3.4: mean validation accuracy {pd.Series(res34).round(2).to_dict()}; within {TIE_POINTS} of half → half'
         + ('' if RUN_STEP_3_4 else ' (step 3.4 skipped)'), NB)
wb_log('3.4', 'mapping', summary=res34)
'''),

    md("""
## Step 3.5: The frozen recipe
Prints the full ContrastLoRA recipe: unit, definition, edge-to-module rule, null on/off and the learning rate per budget. **Nothing changes after this.**
"""),
    code(r'''
recipe = {'model_id': MODEL, 'unit': unit, 'definition': definition, 'definition_runner_up': runner_up, 'mapping': mapping,
          'use_null': D['use_null'], 'ig_steps': D['ig_steps'], 'circuit_frac': 0.05, 'rank': RANK, 'lr_per_budget': LR,
          'budgets': BUDGETS, 'cells': list(D['cells']), 'candidate_sets_path': D['candidate_sets_path'],
          'contrast_sets': {b: f'contrast|{definition}|{mapping}|{unit}|{b}' for b in BUDGETS},
          'attrsize_sets': {b: f'attrsize|{mapping}|{unit}|{b}' for b in BUDGETS},
          'placement_matters': D['placement_matters']['matters'], 'negative_test': bool(NEGATIVE or negative_33)}
print(json.dumps(recipe, indent=1))
sd35 = step_dir('3.5', 'recipe')
json.dump(recipe, open(f'{sd35}/frozen_recipe.json', 'w'), indent=1)
D.decide('frozen_recipe', recipe, 'step 3.5: frozen; nothing changes after this', NB)
wb_log('3.5', 'recipe', summary={k: str(v) for k, v in recipe.items()})
'''),
] + final_cells("[f'{OUT}/step3.1_lr/runs.csv', f'{OUT}/step3.2_pilot/runs.csv', f'{OUT}/step3.3_definition/runs.csv', f'{OUT}/step3.5_recipe/frozen_recipe.json']")


if __name__ == "__main__":
    write("NB1_screen.ipynb", NB1)
    write("NB2_signal.ipynb", NB2)
    write("NB3_dev.ipynb", NB3)
