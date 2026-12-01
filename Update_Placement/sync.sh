#!/bin/bash
# Colab (Google Drive for Desktop):
#   ./sync.sh push   → copy lib/ and notebooks/ to Google Drive (My Drive/ContrastLoRA/code/)
#   ./sync.sh pull   → copy small results (json/csv/png/md) back into the repo
# Any other GPU machine over SSH (RunPod, Vast, Lambda, ...); extra ssh flags in SSH_OPTS, e.g. SSH_OPTS="-p 22101 -i ~/.ssh/id_ed25519":
#   ./sync.sh push-remote user@host:/workspace/ContrastLoRA   → code to <ROOT>/code (then run remote_setup.sh there once)
#   ./sync.sh pull-remote user@host:/workspace/ContrastLoRA   → small results from <ROOT>/outputs into results/
# See ROADMAP.md section 2 and GETTING_STARTED.md.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
case "$1" in
  push-remote|pull-remote)
    DEST="${2:?usage: ./sync.sh push-remote|pull-remote user@host:/path/to/ContrastLoRA}"
    HOST="${DEST%%:*}"; RPATH="${DEST#*:}"
    # tar over ssh, not rsync: many GPU images have no rsync installed.
    if [ "$1" = push-remote ]; then
      ( cd "$HERE" && COPYFILE_DISABLE=1 tar --exclude __pycache__ -czf - lib notebooks remote_setup.sh -C "$HERE/.." \
          RAFT/raft_circuitlora_train_eval.py RAFT/configs RAFT/calibration ) |
        ssh $SSH_OPTS "$HOST" "mkdir -p '$RPATH/code' '$RPATH/outputs' && rm -rf '$RPATH/code/lib' && tar -xzf - -C '$RPATH/code'"
      echo "pushed lib/, notebooks/, remote_setup.sh and the RAFT harness to $DEST/code"
    else
      mkdir -p "$HERE/results"
      ssh $SSH_OPTS "$HOST" "cd '$RPATH' && find outputs -type f \( -name '*.json' -o -name '*.csv' -o -name '*.png' -o -name '*.md' \) -print0 | tar --null -T - -czf -" |
        tar -xzf - -C "$HERE/results" --strip-components=1
      echo "pulled small results into $HERE/results"
    fi
    exit 0 ;;
esac
DRIVE_ROOT="$(ls -d "$HOME"/Library/CloudStorage/GoogleDrive-*/My\ Drive 2>/dev/null | head -1)"
if [ -z "$DRIVE_ROOT" ]; then echo "Google Drive for Desktop not found under ~/Library/CloudStorage"; exit 1; fi
DRIVE="$DRIVE_ROOT/ContrastLoRA"
mkdir -p "$DRIVE/code" "$DRIVE/outputs"
case "$1" in
  push)
    rsync -a --delete --exclude '__pycache__' "$HERE/lib/" "$DRIVE/code/lib/"
    # No -u: the builders in the repo are the source of truth. Close Colab tabs before pushing,
    # or an open tab may autosave the old notebook over the new one.
    rsync -a --itemize-changes --exclude '__pycache__' "$HERE/notebooks/" "$DRIVE/code/notebooks/"
    # The RAFT harness (NB6 manifests) and R2's calibration prompts (NB6), pushed as read-only copies.
    mkdir -p "$DRIVE/code/RAFT"
    rsync -a "$HERE/../RAFT/raft_circuitlora_train_eval.py" "$DRIVE/code/RAFT/"
    rsync -a "$HERE/../RAFT/configs/" "$DRIVE/code/RAFT/configs/"
    rsync -a "$HERE/../RAFT/calibration/" "$DRIVE/code/RAFT/calibration/"   # NB6 R2 check reads real RAFT prompts
    echo "pushed lib/, notebooks/ and the RAFT harness to $DRIVE/code" ;;
  pull)
    # Notebooks are NOT pulled back: the builders are the source of truth and Colab copies carry outputs.
    mkdir -p "$HERE/results"
    rsync -a --include='*/' --include='*.json' --include='*.csv' --include='*.png' --include='*.md' \
          --exclude='*' "$DRIVE/outputs/" "$HERE/results/"
    echo "pulled small results into $HERE/results" ;;
  *) echo "usage: ./sync.sh push|pull|push-remote|pull-remote [user@host:/path]" ;;
esac
