#!/usr/bin/env bash
#SBATCH --job-name=streetgs-002
#SBATCH --account=gpulab02
#SBATCH --partition=titan
#SBATCH --qos=titan
#SBATCH --nodelist=titanrtx01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=outputs/logs/%x-%j.log
set -euo pipefail
ulimit -c 0
cd "$SLURM_SUBMIT_DIR"
scene="${1:-002}"
case "$scene" in 002|031) ;; *) echo 'Scene must be 002 or 031' >&2; exit 1 ;; esac
run="waymo_$scene"
config="configs/$run.yaml"
export BASELINE_RUN="$run"
export PATH="$PWD/scripts:$HOME/miniconda3/envs/ai206-streetgs/bin:$HOME/cuda-11.7/bin:$PATH"
export PYTHONPATH="$PWD/third_party/street_gaussians${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_HOME="$HOME/cuda-11.7"
export MAX_JOBS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export QT_QPA_PLATFORM=offscreen
# shortcut: status tracks one run, use per-scene status files before concurrent jobs.
trap 'printf "FAILED: job %s at line %s; see Slurm log\n" "$SLURM_JOB_ID" "$LINENO" > outputs/logs/baseline.status' ERR
patch_file="$PWD/patches/streetgs-heldout-init.patch"
if ! git -C third_party/street_gaussians apply --reverse --check "$patch_file" 2>/dev/null; then
  git -C third_party/street_gaussians apply "$patch_file"
fi
python tests/validate_baseline_split.py --config "$config"
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# The RTX 2080 Ti VMs hide CPU instructions needed by Open3D; use titanrtx01.
python tests/validate_cuda.py
printf 'RUNNING: %s geometry preparation and 100-iteration pilot\n' "$run" > outputs/logs/baseline.status
# Fail early on data, geometry, CUDA or optimization errors before the full run.
python -u third_party/street_gaussians/train.py --config "$config" \
  train.iterations 100 train.test_iterations '[100]' \
  train.save_iterations '[100]' train.checkpoint_iterations '[100]' \
  2>&1 | tee "outputs/logs/${run}_pilot.log"
printf 'RUNNING: %s 30000-iteration baseline training\n' "$run" > outputs/logs/baseline.status
train_start=$SECONDS
python -u third_party/street_gaussians/train.py --config "$config" \
  2>&1 | tee "outputs/logs/${run}_train.log"
printf '%s\n' "$((SECONDS - train_start))" > "outputs/metrics/${run}_train_seconds.txt"
printf 'RUNNING: %s held-out rendering and evaluation\n' "$run" > outputs/logs/baseline.status
python -u third_party/street_gaussians/render.py --config "$config" \
  mode evaluate eval.skip_train True 2>&1 | tee "outputs/logs/${run}_render.log"
python -u third_party/street_gaussians/metrics.py --config "$config" \
  mode evaluate 2>&1 | tee "outputs/logs/${run}_metrics.log"
python - <<'PY'
import json,re,os
from pathlib import Path
root=Path('outputs')
run=os.environ['BASELINE_RUN']
scores=json.loads((root/'checkpoints'/run/'results_test.json').read_text())['ours_30000']
render_log=(root/'logs'/f'{run}_render.log').read_text()
mean_ms=float(re.findall(r'average rendering time:\s+([0-9.eE+-]+)',render_log)[-1])
assert mean_ms>0 and all(key in scores for key in ['PSNR','SSIM','LPIPS'])
scores.update(render_mean_ms=mean_ms,render_fps=1000/mean_ms,
              render_protocol='held-out views; upstream synchronized timing excluding first view',
              train_elapsed_seconds=int((root/'metrics'/f'{run}_train_seconds.txt').read_text()))
(root/'metrics'/f'{run}.json').write_text(json.dumps(scores,indent=2)+'\n')
print(json.dumps(scores,indent=2))
PY
printf 'COMPLETE: %s baseline training, held-out renders and metrics saved\n' "$run" > outputs/logs/baseline.status
