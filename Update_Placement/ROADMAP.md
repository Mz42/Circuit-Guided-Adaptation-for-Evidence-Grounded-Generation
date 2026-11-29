# ContrastLoRA Roadmap

*Written 2026-11-28, after the midway report. This file replaces the notebook plan in `HANDOFF.md` §3. It is meant to be read top to bottom, on its own.*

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
3. **Llama-2-7B on RAFT (HotpotQA).** This is **main evaluation 2**, owned by the RAFT collaborator. We provide the ContrastLoRA pipeline: the library, Llama-2 EAP-IG (tested in stage 2), a notebook skeleton and the frozen recipe.

**Who else depends on this work.** A second collaborator is working out *how* to update the chosen locations (the update method). That work takes our placements as its input. Every experiment in this roadmap uses plain LoRA, so the two lines of work stay separate until they are combined. What we hand over:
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

**Owner:** the RAFT collaborator. **Our part:** a skeleton notebook whose sections call the same library functions as Notebooks 2 and 5, plus the frozen recipe (step 5.8) and the Llama-2 EAP-IG tested in Notebook 5. On RAFT, the comparison with CircuitLoRA and the RAFT baselines runs in the RAFT pipeline.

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

**Still open (team, later):**
- ~~**Llama-2 with only 1–2 gap categories.**~~ **Settled 2026-11-29 (D64):** NB1 found no Llama-2 gap after the D63 retune; stage 2 is Path B (RAFT only).
- RAFT module space: all 7 module types, or `q_proj`/`v_proj` only.
- The RAFT calibration file: a handoff note plus the data file(s), format agreed with your collaborator when Notebook 6 is close.
- Interface with the update collaborator: which outputs (module sets, scores) and in what format; whether the update method plugs into `lora.py`/`train.py` or runs in its own code.
