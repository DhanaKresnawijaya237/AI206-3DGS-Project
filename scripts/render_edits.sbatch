#!/usr/bin/env bash
#SBATCH --job-name=streetgs-edit
#SBATCH --account=gpulab02
#SBATCH --partition=a100
#SBATCH --qos=a100
#SBATCH --nodelist=l40gpu001
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/logs/%x-%j.log
set -euo pipefail
ulimit -c 0
cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/miniconda3/envs/ai206-streetgs/bin:$HOME/cuda-11.7/bin:$PATH"
export PYTHONPATH="$PWD:$PWD/third_party/street_gaussians${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
phase="${1:-pilot}"
case "$phase" in pilot|clip) ;; *) exit 1 ;; esac
status="outputs/logs/editing-$phase.status"
trap 'printf "FAILED: job %s at line %s\n" "$SLURM_JOB_ID" "$LINENO" > "$status"' ERR
printf 'RUNNING: %s, job %s\n' "$phase" "$SLURM_JOB_ID" > "$status"
python -m unittest discover -s tests -p test_object_editing.py
options=()
if [ "$phase" = pilot ]; then options+=(--pilot); fi
python -u scripts/render_edits.py "${options[@]}"
printf 'COMPLETE: %s editing renders verified, job %s\n' "$phase" "$SLURM_JOB_ID" > "$status"
