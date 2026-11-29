# Getting started: before the first Colab run

Do Parts A–C once. Part D is the first run. About 30–45 minutes of setup, most of it waiting for approvals and downloads.

## A. Accounts and access (do these first; some need approval time)

1. **Llama-2 access on Hugging Face** (needed from Notebook 1 step 1.5 on).
   - Sign in at https://huggingface.co, open https://huggingface.co/meta-llama/Llama-2-7b-hf and accept the license / request access. Approval usually takes minutes to hours.
   - Create a token: https://huggingface.co/settings/tokens → **Create new token** → type **Read** → copy it (starts with `hf_`).
   - Check access (optional, on your Mac): `huggingface-cli whoami` after `huggingface-cli login`, or open the model page: it should say you have access.
2. **Weights & Biases.**
   - Copy your API key from https://wandb.ai/authorize.
   - Team `ethantran-carnegie-mellon-university` already exists. Invite collaborators in W&B → team settings → Members if they should see the runs.
3. **Colab compute.**
   - Colab Pro gives ~100 compute units/month; an A100 uses roughly 12 units/hour, so ~8 A100-hours. The plan needs ~24–28 A100-hours. Buy extra units (Colab → **Resources** pane, or https://colab.research.google.com/signup) before starting.
4. **Google Drive space.** Check https://drive.google.com/settings/storage. Needed: ~5 GB for Pythia results; Notebook 5 (Llama-2) wants up to ~25 GB of temporary space for disconnect-safe attribution. With less, Notebook 5 automatically uses Colab's local disk instead and only loses disconnect-resume for that one step.

## B. Your Mac (one time)

1. **Install Google Drive for Desktop**: https://www.google.com/drive/download/. Sign in with the **same Google account Colab uses**. Either "stream" or "mirror" mode works.
2. Check it is mounted:
   ```bash
   ls ~/Library/CloudStorage/
   # expect: GoogleDrive-<your account>
   ```
3. **Create the project folder** (either in the Drive web UI or in Finder): `My Drive/ContrastLoRA/`. The sync script creates `code/` and `outputs/` inside it.
4. **Optional sanity check of the code** (2 minutes):
   ```bash
   cd ~/CMU/F26/Gen-Ai-Project
   source ~/miniconda3/etc/profile.d/conda.sh && conda activate contrastlora
   python -m pytest Update_Placement/tests -q -m "not slow"
   # expect: all passed, 3 xfailed
   ```

## C. Colab secrets (one time; available to every notebook)

1. Open any notebook at https://colab.research.google.com.
2. Left sidebar → **key icon (Secrets)** → **Add new secret**, twice:

   | Name | Value |
   |---|---|
   | `HF_TOKEN` | the `hf_...` token from A.1 |
   | `WANDB_API_KEY` | the key from A.2 |

3. Switch **Notebook access** on for both. Never paste these keys into a notebook, the repo or Drive.

## D. First run: Notebook 1

1. **Push the code to Drive** (close any open Colab tabs first, so an old notebook can't autosave over the new one):
   ```bash
   cd ~/CMU/F26/Gen-Ai-Project
   ./Update_Placement/sync.sh push
   ```
   It prints the files it copied. Wait until Drive for Desktop shows the sync finished (menu-bar icon), then check in the Drive web UI that `ContrastLoRA/code/lib/`, `code/notebooks/` and `code/RAFT/` exist.
2. **Open the notebook:** Drive web → `ContrastLoRA/code/notebooks/NB1_screen.ipynb` → right-click → **Open with → Google Colab**.
3. **Pick the machine:** Runtime → **Change runtime type** → **A100 GPU** (or **H100**), **High-RAM** on, **Runtime version: Latest** (Python 3.13) → Save. Then Runtime → **Connect**.
4. **Run all** (Runtime → Run all). What happens:
   - Drive mount: approve the Google popup.
   - Libraries install, then the runtime **restarts once** and prints a banner "Run all AGAIN". After it reconnects: **Runtime → Run all** again. (Only on a fresh machine.)
   - The config cell prints `SMOKE = False` (it is automatically off on Colab). If it says `True`, stop: you're not on Colab.
5. **First 10 minutes, check:**
   - The setup cell prints `GPU: ... 79 GiB` (A100 80GB) or the H100. Colab silently hands out an L4 (22 GiB) or a 40 GB A100 when no 80GB card is free; the setup cell then stops with "need an 80GB GPU". Runtime → Disconnect and delete runtime → reconnect (or try H100 / off-peak hours).
   - W&B: https://wandb.ai → team `ethantran-carnegie-mellon-university` → project `ContrastLoRA` shows runs in group `nb1_screen`.
   - Drive: `ContrastLoRA/outputs/nb1_screen/` starts filling.
6. **Leaving it overnight** (Colab Pro has no background execution):
   - Keep the Colab tab open; plug in the Mac and run `caffeinate -dims` in a terminal (stop with Ctrl+C in the morning).
   - The notebook's last cell unmounts Drive and releases the GPU, so billing stops when it finishes.
   - If it disconnects: reopen the notebook and **Run all**. Finished steps and training runs are skipped.
7. **What Notebook 1 should take:** ~2 A100-hours. The Pythia part (steps 1.1–1.4) is quick; step 1.5 (Llama-2 screening) is the long part and the first real Llama-2 test, so watch it once.

## D-alt. First run on another GPU host (if Colab gives no 80GB GPU)
Works on any Linux machine with an A100 80GB / H100 and Jupyter. Example: RunPod.
1. **Create storage and the machine** (RunPod web): Storage → **Network Volume** (~100 GB, in a region that has A100 80GB/H100). Then Pods → **Deploy** on that volume: GPU **A100 80GB** (SXM or PCIe) or **H100**, template **RunPod PyTorch** (any image with Jupyter), *Secure Cloud* for reliability.
2. **Keys** (before starting the pod): in the pod's **Environment Variables**, add `HF_TOKEN` and `WANDB_API_KEY` (RunPod: use its Secrets and reference them). Don't put them in files. (If you skip this, the notebook asks for them once per kernel start.)
3. **SSH**: add your Mac's public key in RunPod settings → SSH Public Keys (`cat ~/.ssh/id_ed25519.pub`, or create one with `ssh-keygen -t ed25519`). The pod's **Connect** tab shows `ssh root@<ip> -p <port>`.
4. **Push the code** from the Mac:
   ```bash
   cd ~/CMU/F26/Gen-Ai-Project
   SSH_OPTS="-p <port>" ./Update_Placement/sync.sh push-remote root@<ip>:/workspace/ContrastLoRA
   ```
5. **Set up the machine** (once per pod; in the pod's web terminal or over ssh, ~5 min):
   ```bash
   bash /workspace/ContrastLoRA/code/remote_setup.sh /workspace/ContrastLoRA 'runpodctl stop pod $RUNPOD_POD_ID'
   ```
   Check it prints your GPU, `cuda True` and `numpy 2.5.5`. The second argument makes each notebook's last cell stop the pod (billing stops; the volume keeps everything). Leave it out to keep the pod running.
6. **Run**: open Jupyter (pod → Connect → Jupyter), go to `/workspace/ContrastLoRA/code/notebooks/NB1_screen.ipynb`, choose kernel **contrastlora (py3.13)**, Run all. The setup cell must print `GPU: ... 79 GiB` (or the H100) and the config cell `SMOKE = False`. You may see one kernel restart after the install; then Run all again. The tab can be closed: the kernel keeps running on the pod.
7. **Steps already done on Colab** (optional): copy them over instead of re-running (minutes):
   ```bash
   cd ~/Library/CloudStorage/GoogleDrive-*/My\ Drive/ContrastLoRA && tar czf - outputs | ssh -p <port> root@<ip> "tar xzf - -C /workspace/ContrastLoRA"
   ```
8. **Pull results** afterwards: `SSH_OPTS="-p <port>" ./Update_Placement/sync.sh pull-remote root@<ip>:/workspace/ContrastLoRA` (the pod must be running; restart it on the same volume if it stopped).

## E. After Notebook 1 finishes

1. Pull the small results to your Mac:
   ```bash
   ./Update_Placement/sync.sh pull
   ```
   They land in `Update_Placement/results/` (decisions, tables, figures).
2. Read the decision summary at the end of the notebook (or `results/decisions.json`): which categories were kept, whether Llama-2 has a gap (`llama_branch`), minutes per Llama-2 run.
3. Then open `NB2_signal.ipynb` the same way (no new push needed unless code changed).

## If something goes wrong

| Symptom | Likely cause / fix |
|---|---|
| `SecretNotFoundError` | Secret name typo, or Notebook access off for that secret (Part C). |
| 401 / "gated repo" when loading Llama-2 | HF access not approved yet, or the token belongs to another account (A.1). |
| `ModuleNotFoundError: lib` | `sync.sh push` not run or Drive not finished syncing (D.1). |
| Restarts more than once in a row | pip failed; read the error above the banner. |
| `AssertionError: Colab runtime is Python 3.x` | Runtime version is not **Latest** (D.3). |
| `W&B init failed ...; logging this run offline` | Bad `WANDB_API_KEY` or W&B down. Runs continue; fix the secret, Restart session, and later `wandb sync` the offline runs. |
| `pip did not install the pins` | pip failed or another package forced a different numpy/pandas; read the pip output in the setup cell. |
| CUDA out of memory | You got a 40 GB A100 (D.5), or High-RAM/A100 not selected (D.3). |
| A notebook stops with `SystemExit: ...` | A go/no-go check failed on purpose; the message says why. Bring it here before overriding. |
| Notebook changes don't show up in Colab | Close the Colab tab, re-run `sync.sh push`, reopen. Edit notebooks only through the builders (`notebooks/_build_*.py`). |
