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
logs="$root/outputs/logs/splatad"
mkdir -p "$logs" "$root/outputs/metrics"
export PATH="$HOME/miniconda3/envs/ai206-splatad/bin:$HOME/cuda-11.8/bin:$PATH"
export CUDA_HOME="$HOME/cuda-11.8" PYTHONPATH="$root:$root/third_party/neurad-studio"
export TCNN_CUDA_ARCHITECTURES=89 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 WANDB_MODE=disabled QT_QPA_PLATFORM=offscreen
trap 'printf "FAILED: job %s at line %s\n" "$SLURM_JOB_ID" "$LINENO" > "$logs/status"' ERR
patch_file="$root/patches/splatad-waymo-sensor.patch"
if ! git -C third_party/neurad-studio apply --reverse --check "$patch_file" 2>/dev/null; then
  git -C third_party/neurad-studio apply "$patch_file"
fi
printf '%s\n' "$SLURM_JOB_ID" > "$logs/job_id.txt"
hostname
nvidia-smi --query-gpu=name,memory.total,uuid,driver_version --format=csv,noheader | tee "$logs/gpu.txt"
printf 'RUNNING: raw TOP LiDAR and camera conversion\n' > "$logs/status"
if [ ! -f data/processed/splatad/181/metadata.json ]; then
  "$HOME/miniconda3/envs/ai206-streetgs/bin/python" -u scripts/prepare_splatad_181.py 2>&1 | tee "$logs/data-conversion.log"
fi
printf 'WAITING: Python dependency installation\n' > "$logs/status"
for attempt in $(seq 1 180); do
  if [ -f "$logs/dependencies.complete" ]; then break; fi
  sleep 10
done
test -f "$logs/dependencies.complete"
printf 'RUNNING: native CUDA builds\n' > "$logs/status"
if ! python -c "import tinycudann; from importlib.metadata import version; assert version('tinycudann') == '1.6'"; then
  python -m pip install --no-deps --no-build-isolation ./outputs/dependencies/tiny-cuda-nn/bindings/torch 2>&1 | tee "$logs/tcnn-build.log"
fi
python -m pip check
python -m pip freeze > "$logs/environment.freeze.txt"
python tests/validate_splatad_geometry.py
python tests/validate_splatad_metrics.py
python tests/validate_splatad_waymo.py
printf 'RUNNING: actual SplatAD sensor loader validation\n' > "$logs/status"
python -u scripts/validate_splatad_data.py 2>&1 | tee "$logs/data-validation.log"
printf 'RUNNING: 100-update pilot and CUDA rasterizer compilation\n' > "$logs/status"
python -u scripts/train_splatad_181.py pilot 2>&1 | tee "$logs/pilot.log"
python -u scripts/evaluate_splatad_181.py pilot 2>&1 | tee "$logs/pilot-eval.log"
test ! -d outputs/checkpoints/splatad_waymo181/splatad/full
printf 'RUNNING: 30000-update full training\n' > "$logs/status"
start=$SECONDS
python -u scripts/train_splatad_181.py full 2>&1 | tee "$logs/train.log"
printf '%s\n' "$((SECONDS-start))" > "$logs/train_seconds.txt"
printf 'RUNNING: 40 held-out camera and LiDAR evaluations\n' > "$logs/status"
python -u scripts/evaluate_splatad_181.py full 2>&1 | tee "$logs/evaluation.log"
printf 'COMPLETE: SplatAD 181 trained, RGB and LiDAR rendered, point-cloud and depth metrics saved\n' > "$logs/status"
