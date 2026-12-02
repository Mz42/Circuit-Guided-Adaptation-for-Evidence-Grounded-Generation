#!/bin/bash
#SBATCH --account=bjop-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=113G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --output=/projects/bjop/raft_nb6/logs/raft-baselines-%j.out
#SBATCH --error=/projects/bjop/raft_nb6/logs/raft-baselines-%j.err
set -euo pipefail
source /projects/bjop/raft_nb6/env/nb6_env.sh
export WANDB_MODE=offline
export HF_TOKEN="$(cat "$HF_HOME/token")"
mkdir -p /projects/bjop/raft_nb6/logs /projects/bjop/raft_nb6/outputs/raft_baselines_eval1000
trap 'echo "BASELINE_SIGNAL; partial outputs remain under /projects/bjop/raft_nb6/outputs/raft_baselines_eval1000"' USR1 TERM INT
exec python /projects/bjop/raft_nb6/repo/RAFT/delta_baseline_eval_runner.py
