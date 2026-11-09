#!/usr/bin/env bash
#SBATCH --job-name=emernerf-181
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
logs="$root/outputs/logs/emernerf"
export PATH="$HOME/miniconda3/envs/ai206-emernerf/bin:$HOME/cuda-11.8/bin:$PATH"
export CUDA_HOME="$HOME/cuda-11.8"
export TCNN_CUDA_ARCHITECTURES=89 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 WANDB_MODE=disabled
export PYTHONPATH="$root/third_party/EmerNeRF"
trap 'printf "FAILED: job %s at line %s\n" "$SLURM_JOB_ID" "$LINENO" > "$logs/status"' ERR
hostname
nvidia-smi --query-gpu=name,memory.total,uuid,driver_version --format=csv,noheader | tee "$logs/gpu.txt"
patch_file="$root/patches/emernerf-matched-comparison.patch"
if ! git -C third_party/EmerNeRF apply --reverse --check "$patch_file" 2>/dev/null; then
  git -C third_party/EmerNeRF apply "$patch_file"
fi
printf 'RUNNING: native CUDA builds\n' > "$logs/status"
if ! python -c "import tinycudann, nerfacc; from importlib.metadata import version; assert version('tinycudann') == '1.6' and version('nerfacc') == '0.5.0'"; then
  python -m pip install --no-deps --no-build-isolation ./outputs/dependencies/nerfacc ./outputs/dependencies/tiny-cuda-nn/bindings/torch 2>&1 | tee "$logs/native-build.log"
fi
python -m pip check
python -m pip freeze > "$logs/environment.freeze.txt"
python tests/validate_emernerf_patch.py
test -f data/processed/emernerf/181/source.json
cd "$root/third_party/EmerNeRF"
printf 'RUNNING: matched dataset validation\n' > "$logs/status"
python "$root/scripts/evaluate_emernerf_181.py" --validate-only 2>&1 | tee "$logs/data-validation.log"
printf 'RUNNING: 100-update pilot\n' > "$logs/status"
python train_emernerf.py --config_file "$root/configs/emernerf_181.yaml" --project ai206 --run_name emernerf_181_pilot \
  --output_root "$root/outputs/checkpoints" optim.num_iters=100 logging.vis_freq=100000 \
  optim.cache_rgb_freq=50 2>&1 | tee "$logs/pilot.log"
python "$root/scripts/evaluate_emernerf_181.py" --run emernerf_181_pilot --step 100 --one-view 2>&1 | tee "$logs/pilot-render.log"
printf 'RUNNING: 30000-update full training\n' > "$logs/status"
start=$SECONDS
python train_emernerf.py --config_file "$root/configs/emernerf_181.yaml" --project ai206 --run_name emernerf_181 \
  --output_root "$root/outputs/checkpoints" 2>&1 | tee "$logs/train.log"
printf '%s\n' "$((SECONDS-start))" > "$logs/train_seconds.txt"
printf 'RUNNING: held-out RGB rendering and common evaluation\n' > "$logs/status"
python "$root/scripts/evaluate_emernerf_181.py" 2>&1 | tee "$logs/render.log"
cd "$root"
export PYTHONPATH="$root/third_party/street_gaussians"
"$HOME/miniconda3/envs/ai206-streetgs/bin/python" scripts/time_streetgs_181.py 2>&1 | tee "$logs/streetgs-timing.log"
"$HOME/miniconda3/envs/ai206-streetgs/bin/python" scripts/compare_nerf_metrics.py 2>&1 | tee "$logs/common-metrics.log"
printf 'COMPLETE: EmerNeRF trained, 40 held-out views rendered; common metrics and same-allocation FPS saved\n' > "$logs/status"
