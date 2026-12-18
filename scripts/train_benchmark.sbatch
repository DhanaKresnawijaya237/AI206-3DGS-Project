#!/usr/bin/env bash
#SBATCH --job-name=streetgs-benchmark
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
phase="$1"
shift
case "$phase" in pilot|full|fixed_tracks|emd_coarse|emd_dual|emd_full) ;; *) echo 'Unknown StreetGS training phase' >&2; exit 1 ;; esac
logs="$root/outputs/logs/benchmark-training"
mkdir -p "$logs" "$root/outputs/metrics"
export PATH="$root/scripts:$HOME/miniconda3/envs/ai206-streetgs/bin:$HOME/cuda-11.7/bin:$PATH"
export PYTHONPATH="$root/third_party/street_gaussians${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_HOME="$HOME/cuda-11.7"
export TORCH_CUDA_ARCH_LIST='7.5;8.6+PTX'
export MAX_JOBS=4 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" QT_QPA_PLATFORM=offscreen
scene=setup
trap 'printf "FAILED: %s scene %s, job %s at line %s\n" "$phase" "$scene" "$SLURM_JOB_ID" "$LINENO" > "$logs/$phase.$scene.status"' ERR
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ "$phase" = pilot ]; then
  if ! python -u tests/validate_cuda.py > "$logs/cuda-initial.log" 2>&1; then
    cat "$logs/cuda-initial.log"
    # CUDA extensions built on a TITAN may lack kernels for the L40.
    grep -Eq 'no kernel image|invalid device function' "$logs/cuda-initial.log"
    python -m pip install --force-reinstall --no-deps --no-build-isolation \
      ./third_party/street_gaussians/submodules/diff-gaussian-rasterization \
      ./third_party/street_gaussians/submodules/simple-knn \
      2>&1 | tee "$logs/cuda-build.log"
    python -u tests/validate_cuda.py 2>&1 | tee "$logs/cuda-validation.log"
  else
    cp "$logs/cuda-initial.log" "$logs/cuda-validation.log"
    cat "$logs/cuda-validation.log"
  fi
fi
for scene in "$@"; do
  case "$scene" in 006|026|090|105|108|134|150|181) ;; *) echo 'Invalid benchmark scene' >&2; exit 1 ;; esac
  test -f "$root/outputs/logs/benchmark-preprocessing/$scene.complete"
  run="waymo_val_$scene"
  model_path="$root/outputs/checkpoints/$run"
  iterations=30000
  train_options=(train.checkpoint_iterations '[7000,15000,30000]')
  if [ "$phase" = pilot ]; then
    model_path="$root/outputs/checkpoints/benchmark_pilot_$scene"
    mkdir -p "$model_path"
    for folder in colmap input_ply; do
      if [ ! -e "$model_path/$folder" ]; then
        ln -s "$root/outputs/checkpoints/$run/$folder" "$model_path/$folder"
      fi
    done
    iterations=100
    train_options=(train.iterations 100 train.test_iterations '[100]' \
                   train.save_iterations '[100]' train.checkpoint_iterations '[100]')
  fi
  prefix="$phase.$scene"
  if [ -f "$logs/$prefix.complete" ]; then continue; fi
  extra_options=()
  if [[ "$phase" == fixed_tracks || "$phase" == emd_* ]]; then
    # Keep the original initialization. ActorPose has no optimizer to serialize
    # in non-final checkpoints when track refinement is disabled.
    test "$(df -Pk outputs | awk 'END {print $4}')" -gt 10485760
    model_path="$root/outputs/checkpoints/${phase}_$scene"
    mkdir -p "$model_path"
    for folder in colmap input_ply; do
      test -d "$root/outputs/checkpoints/$run/$folder"
      ln -sfnT "$root/outputs/checkpoints/$run/$folder" "$model_path/$folder"
    done
    if [[ "$phase" == emd_* ]]; then
      export PYTHONPATH="$root:$PYTHONPATH"
      extra_options=(model.nsg.emd "${phase#emd_}")
    else
      extra_options=(model.nsg.opt_track False)
    fi
    train_options=(train.checkpoint_iterations '[30000]')
  fi
  options=(--config "$root/third_party/street_gaussians/configs/experiments_waymo/$run.yaml" \
    source_path "$root/data/processed/waymo/validation/$scene" model_path "$model_path" \
    record_dir "$logs/$prefix.tensorboard" gpus '[-1]' "${extra_options[@]}")
  python tests/validate_baseline_split.py "${options[@]}"
  printf 'RUNNING: %s scene %s training to %s iterations, job %s\n' "$phase" "$scene" "$iterations" "$SLURM_JOB_ID" > "$logs/$prefix.status"
  train_start=$SECONDS
  python -u third_party/street_gaussians/train.py "${options[@]}" "${train_options[@]}" \
    2>&1 | tee "$logs/$prefix.train.log"
  printf '%s\n' "$((SECONDS - train_start))" > "$logs/$prefix.train_seconds"
  printf 'RUNNING: %s scene %s held-out rendering and metrics\n' "$phase" "$scene" > "$logs/$prefix.status"
  python -u third_party/street_gaussians/render.py "${options[@]}" \
    mode evaluate loaded_iter "$iterations" eval.skip_train True \
    2>&1 | tee "$logs/$prefix.render.log"
  python -u third_party/street_gaussians/metrics.py "${options[@]}" mode evaluate \
    2>&1 | tee "$logs/$prefix.metrics.log"
  export BENCHMARK_PHASE="$phase" BENCHMARK_SCENE="$scene" BENCHMARK_MODEL="$model_path" BENCHMARK_ITERATIONS="$iterations"
  python - <<'PY'
import json,math,os,re
from pathlib import Path
import torch
phase,scene=os.environ['BENCHMARK_PHASE'],os.environ['BENCHMARK_SCENE']
iterations=int(os.environ['BENCHMARK_ITERATIONS'])
model=Path(os.environ['BENCHMARK_MODEL'])
logs=Path('outputs/logs/benchmark-training')
prefix=f'{phase}.{scene}'
checkpoint=torch.load(model/'trained_model'/f'iteration_{iterations}.pth',map_location='cpu')
assert checkpoint['iter']==iterations
if phase=='fixed_tracks':
    assert not checkpoint['actor_pose']
if phase.startswith('emd_'):
    motion = checkpoint['actor_pose']['params']
    assert any(k.endswith('pose.weight') and v.abs().max() > 0 for k,v in motion.items())
scores=json.loads((model/'results_test.json').read_text())[f'ours_{iterations}']
assert all(math.isfinite(scores[k]) for k in ['PSNR','SSIM','LPIPS'])
render_log=(logs/f'{prefix}.render.log').read_text()
mean_ms=float(re.findall(r'average rendering time:\s+([0-9.eE+-]+)',render_log)[-1])
assert math.isfinite(mean_ms) and mean_ms>0
split=json.loads(Path(f'data/splits/waymo_val_{scene}.json').read_text())
renders=model/'test'/f'ours_{iterations}'
assert len(list(renders.glob('*_rgb.png')))==len(split['test_frames'])
assert len(list(renders.glob('*_gt.png')))==len(split['test_frames'])
scores.update(scene=scene,phase=phase,iterations=iterations,
              train_frames=len(split['train_frames']),test_frames=len(split['test_frames']),
              render_mean_ms=mean_ms,render_fps=1000/mean_ms,
              render_protocol='upstream synchronized held-out timing, first view excluded; concurrent jobs may share the GPU host',
              train_elapsed_seconds=int((logs/f'{prefix}.train_seconds').read_text()),
              gpu=torch.cuda.get_device_name(0),job_id=os.environ['SLURM_JOB_ID'])
destination={'full':'waymo_val','pilot':'benchmark_pilot'}.get(phase,phase)+'_'+scene
Path(f'outputs/metrics/{destination}.json').write_text(json.dumps(scores,indent=2)+'\n')
print(json.dumps(scores,indent=2))
PY
  printf 'COMPLETE: %s scene %s trained, rendered and evaluated\n' "$phase" "$scene" > "$logs/$prefix.status"
  touch "$logs/$prefix.complete"
done
