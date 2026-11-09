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
batchlogs="$root/outputs/logs/emernerf-benchmark"
logs="$batchlogs/$SLURM_JOB_ID"
mkdir -p "$logs" "$root/outputs/metrics"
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
if ! python -c "import tinycudann, nerfacc; from importlib.metadata import version; assert version('tinycudann') == '1.6' and version('nerfacc') == '0.5.0'"; then
  python -m pip install --no-deps --no-build-isolation ./outputs/dependencies/nerfacc ./outputs/dependencies/tiny-cuda-nn/bindings/torch 2>&1 | tee "$logs/native-build.log"
fi
python -m pip check
python -m pip freeze > "$logs/environment.freeze.txt"
python tests/validate_emernerf_patch.py
python tests/validate_nerf_scenes.py
if [ "$#" -eq 0 ]; then set -- 181; fi
for scene in "$@"; do
  case "$scene" in 006|026|090|105|108|134|150|181) ;; *) echo 'Invalid benchmark scene' >&2; exit 1 ;; esac
  cd "$root"
  if [ -f "outputs/metrics/nerf_comparison_$scene.json" ]; then
    echo "Scene $scene already evaluated; preserving its results"
    continue
  fi
  logs="$root/outputs/logs/emernerf/$scene"
  if [ "$scene" = 181 ]; then logs="$root/outputs/logs/emernerf"; fi
  mkdir -p "$logs"
  printf '%s\n' "$SLURM_JOB_ID" > "$logs/job_id.txt"
  nvidia-smi --query-gpu=name,memory.total,uuid,driver_version --format=csv,noheader > "$logs/gpu.txt"
  read -r first last < <(python -c 'import sys; sys.path.insert(0,"scripts"); from nerf_scene import scene_split; print(*scene_split(sys.argv[1])["selected_frames_inclusive"])' "$scene")
  if [ ! -f "data/processed/emernerf/$scene/source.json" ]; then
    printf 'RUNNING: matched input conversion\n' > "$logs/status"
    "$HOME/miniconda3/envs/ai206-streetgs/bin/python" scripts/prepare_emernerf_181.py --scene "$scene" 2>&1 | tee "$logs/data-conversion.log"
  fi
  cd "$root/third_party/EmerNeRF"
  printf 'RUNNING: matched dataset validation\n' > "$logs/status"
  python "$root/scripts/evaluate_emernerf_181.py" --scene "$scene" --validate-only 2>&1 | tee "$logs/data-validation.log"
  printf 'RUNNING: 100-update pilot\n' > "$logs/status"
  overrides=("data.scene_idx=$((10#$scene))" "data.start_timestep=$first" "data.end_timestep=$last")
  python train_emernerf.py --config_file "$root/configs/emernerf_181.yaml" --project ai206 --run_name "emernerf_${scene}_pilot" \
    --output_root "$root/outputs/checkpoints" "${overrides[@]}" optim.num_iters=100 logging.vis_freq=100000 \
    optim.cache_rgb_freq=50 2>&1 | tee "$logs/pilot.log"
  python "$root/scripts/evaluate_emernerf_181.py" --scene "$scene" --run "emernerf_${scene}_pilot" --step 100 --one-view 2>&1 | tee "$logs/pilot-render.log"
  full="$root/outputs/checkpoints/ai206/emernerf_$scene"
  if [ ! -f "$full/checkpoint_30000.pth" ]; then
    # shortcut: partial full runs stop for review; add checkpoint resume if one is interrupted.
    if compgen -G "$full/checkpoint_*.pth" > /dev/null; then
      printf 'FAILED: partial checkpoint exists; refusing to overwrite scene %s\n' "$scene" > "$logs/status"
      exit 1
    fi
    printf 'RUNNING: 30000-update full training\n' > "$logs/status"
    start=$SECONDS
    python train_emernerf.py --config_file "$root/configs/emernerf_181.yaml" --project ai206 --run_name "emernerf_$scene" \
      --output_root "$root/outputs/checkpoints" "${overrides[@]}" 2>&1 | tee "$logs/train.log"
    printf '%s\n' "$((SECONDS-start))" > "$logs/train_seconds.txt"
  fi
  test -f "$logs/train_seconds.txt"
  printf 'RUNNING: held-out rendering and common evaluation\n' > "$logs/status"
  python "$root/scripts/evaluate_emernerf_181.py" --scene "$scene" 2>&1 | tee "$logs/render.log"
  cd "$root"
  PYTHONPATH="$root/third_party/street_gaussians" "$HOME/miniconda3/envs/ai206-streetgs/bin/python" scripts/time_streetgs_181.py --scene "$scene" 2>&1 | tee "$logs/streetgs-timing.log"
  PYTHONPATH="$root/third_party/street_gaussians" "$HOME/miniconda3/envs/ai206-streetgs/bin/python" scripts/compare_nerf_metrics.py --scene "$scene" 2>&1 | tee "$logs/common-metrics.log"
  printf 'COMPLETE: scene %s trained, rendered and evaluated\n' "$scene" > "$logs/status"
done
