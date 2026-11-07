#!/usr/bin/env bash
#SBATCH --job-name=streetgs-preprocess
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
upstream="$root/third_party/street_gaussians"
logs="$root/outputs/logs/benchmark-preprocessing"
models="$root/outputs/checkpoints/preprocessing"
processed="$root/data/processed/waymo/validation"
mkdir -p "$logs" "$processed"
export PATH="$root/scripts:$HOME/miniconda3/envs/ai206-streetgs/bin:$HOME/cuda-11.7/bin:$PATH"
export PYTHONPATH="$upstream${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_HOME="$HOME/cuda-11.7"
export TORCH_CUDA_ARCH_LIST='8.6+PTX'
export MAX_JOBS=4
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export QT_QPA_PLATFORM=offscreen
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
trap 'printf "FAILED: job %s at line %s; inspect Slurm log\n" "$SLURM_JOB_ID" "$LINENO" > "$logs/status"' ERR
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c 'import torch,open3d; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0),open3d.__version__)'
printf 'RUNNING: building GroundingDINO CUDA extension\n' > "$logs/status"
python -m pip install --no-deps --no-build-isolation "$root/third_party/GroundingDINO" 2>&1 | tee "$logs/build-groundingdino.log"
python -m pip check
patch_file="$root/patches/streetgs-heldout-init.patch"
if ! git -C "$upstream" apply --reverse --check "$patch_file" 2>/dev/null; then
  git -C "$upstream" apply "$patch_file"
fi
if [ ! -f "$logs/conversion.complete" ]; then
  printf 'RUNNING: upstream TFRecord conversion for all eight scenes\n' > "$logs/status"
  python -u "$upstream/script/waymo/waymo_converter.py" \
    --root_dir "$root/data/raw/waymo/validation" --save_dir "$processed" \
    --split_file "$upstream/script/waymo/waymo_splits/val_dynamic.txt" \
    --segment_file "$upstream/script/waymo/waymo_splits/segment_list_val.txt" \
    --track_file "$root/data/raw/waymo/tracking/result.json" \
    2>&1 | tee "$logs/conversion.log"
  touch "$logs/conversion.complete"
fi
for scene in 006 026 090 105 108 134 150 181; do
  datadir="$processed/$scene"
  if [ ! -f "$logs/$scene.depth.complete" ]; then
    printf 'RUNNING: scene %s LiDAR depth\n' "$scene" > "$logs/status"
    python -u "$upstream/script/waymo/generate_lidar_depth.py" --datadir "$datadir" \
      2>&1 | tee "$logs/$scene.depth.log"
    touch "$logs/$scene.depth.complete"
  fi
  if [ ! -f "$logs/$scene.sky.complete" ]; then
    printf 'RUNNING: scene %s GroundingDINO Swin-B and SAM ViT-H sky masks\n' "$scene" > "$logs/status"
    python -u "$upstream/script/waymo/generate_sky_mask.py" --datadir "$datadir" \
      --sam_checkpoint "$models/sam_vit_h_4b8939.pth" --ignore_exists \
      2>&1 | tee "$logs/$scene.sky.log"
    touch "$logs/$scene.sky.complete"
  fi
  printf 'RUNNING: scene %s upstream COLMAP and point-cloud initialization\n' "$scene" > "$logs/status"
  python -u - --config "$upstream/configs/experiments_waymo/waymo_val_$scene.yaml" \
    source_path "$datadir" model_path "$root/outputs/checkpoints/waymo_val_$scene" \
    record_dir "$logs/$scene.tensorboard" gpus '[-1]' <<'PY' 2>&1 | tee "$logs/$scene.geometry.log"
from lib.config import cfg
from lib.utils.waymo_utils import generate_dataparser_outputs
assert cfg.data.split_test == 4 and cfg.data.use_tracker
generate_dataparser_outputs(cfg.source_path, selected_frames=cfg.data.selected_frames,
                           cameras=cfg.data.cameras, build_pointcloud=True)
PY
  python tests/validate_benchmark_preprocessing.py --scene "$scene" \
    2>&1 | tee "$logs/$scene.validation.log"
  touch "$logs/$scene.complete"
done
printf 'COMPLETE: all eight scenes converted, depth/masks/geometry generated and validated; no training\n' > "$logs/status"
