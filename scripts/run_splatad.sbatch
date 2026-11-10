#!/usr/bin/env bash
#SBATCH --job-name=splatad-181
#SBATCH --account=gpulab02
#SBATCH --partition=a100
#SBATCH --qos=a100
#SBATCH --nodelist=l40gpu001
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=outputs/logs/%x-%j.log
set -euo pipefail
ulimit -c 0
cd "$SLURM_SUBMIT_DIR"
root="$PWD"
batchlogs="$root/outputs/logs/splatad-benchmark"
logs="$batchlogs/$SLURM_JOB_ID"
mkdir -p "$logs" "$root/outputs/metrics"
export PATH="$HOME/miniconda3/envs/ai206-splatad/bin:$HOME/cuda-11.8/bin:$PATH"
export CUDA_HOME="$HOME/cuda-11.8" PYTHONPATH="$root:$root/third_party/neurad-studio"
export TCNN_CUDA_ARCHITECTURES=89 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 WANDB_MODE=disabled QT_QPA_PLATFORM=offscreen
trap 'printf "FAILED: job %s at line %s\n" "$SLURM_JOB_ID" "$LINENO" > "$logs/status"' ERR
patch_file="$root/patches/splatad-waymo-sensor.patch"
# Check once before submitting parallel jobs; do not race applying the patch.
git -C third_party/neurad-studio apply --reverse --check "$patch_file"
hostname
python -c "import tinycudann; from importlib.metadata import version; assert version('tinycudann') == '1.6'"
python -m pip check
python -m pip freeze > "$logs/environment.freeze.txt"
python tests/validate_splatad_geometry.py
python tests/validate_splatad_metrics.py
python tests/validate_splatad_waymo.py
python tests/validate_splatad_scenes.py
if [ "$#" -eq 0 ]; then set -- 181; fi
for scene in "$@"; do
  case "$scene" in 006|026|090|105|108|134|150|181) ;; *) echo 'Invalid benchmark scene' >&2; exit 1 ;; esac
  if [ -f "outputs/metrics/splatad_${scene}_full.json" ]; then
    echo "Scene $scene already evaluated; preserving its results"
    continue
  fi
  logs="$root/outputs/logs/splatad/$scene"
  if [ "$scene" = 181 ]; then logs="$root/outputs/logs/splatad"; fi
  mkdir -p "$logs"
  printf '%s\n' "$SLURM_JOB_ID" > "$logs/job_id.txt"
  nvidia-smi --query-gpu=name,memory.total,uuid,driver_version --format=csv,noheader | tee "$logs/gpu.txt"
  printf 'RUNNING: raw TOP LiDAR and camera conversion\n' > "$logs/status"
  if [ ! -f "data/processed/splatad/$scene/metadata.json" ]; then
    "$HOME/miniconda3/envs/ai206-streetgs/bin/python" -u scripts/prepare_splatad_181.py --scene "$scene" 2>&1 | tee "$logs/data-conversion.log"
  fi
  printf 'RUNNING: actual SplatAD sensor loader validation\n' > "$logs/status"
  python -u scripts/validate_splatad_data.py --scene "$scene" 2>&1 | tee "$logs/data-validation.log"
  full="$root/outputs/checkpoints/splatad_waymo$scene/splatad/full"
  if [ ! -f "$full/nerfstudio_models/step-000029999.ckpt" ]; then
    # shortcut: partial full runs stop for review; add checkpoint resume if one is interrupted.
    test ! -d "$full"
    printf 'RUNNING: 100-update pilot\n' > "$logs/status"
    python -u scripts/train_splatad_181.py pilot --scene "$scene" 2>&1 | tee "$logs/pilot.log"
    python -u scripts/evaluate_splatad_181.py pilot --scene "$scene" 2>&1 | tee "$logs/pilot-eval.log"
    printf 'RUNNING: 30000-update full training\n' > "$logs/status"
    start=$SECONDS
    python -u scripts/train_splatad_181.py full --scene "$scene" 2>&1 | tee "$logs/train.log"
    printf '%s\n' "$((SECONDS-start))" > "$logs/train_seconds.txt"
  fi
  test -f "$logs/train_seconds.txt"
  printf 'RUNNING: held-out camera and LiDAR evaluations\n' > "$logs/status"
  python -u scripts/evaluate_splatad_181.py full --scene "$scene" 2>&1 | tee "$logs/evaluation.log"
  printf 'COMPLETE: scene %s trained, RGB and LiDAR evaluated\n' "$scene" > "$logs/status"
done
