#!/usr/bin/env bash
#SBATCH --job-name=sc090
#SBATCH --account=gpulab02
#SBATCH --partition=titan
#SBATCH --qos=titan
#SBATCH --nodelist=rtx8000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=54G
#SBATCH --time=16:00:00
#SBATCH --output=outputs/logs/%x-%j.log
set -euo pipefail
ulimit -c 0
cd "$SLURM_SUBMIT_DIR"
root=$PWD
d=$root/outputs/dependencies/streetcrafter
logs=$root/outputs/logs
export CUDA_HOME="$d/cuda"
export PATH="$d/env/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib/stubs:${LIBRARY_PATH:-}"
site=$d/env/lib/python3.9/site-packages
export CPATH="$site/nvidia/cusparse/include:$site/nvidia/cublas/include:$site/nvidia/cusolver/include:$site/nvidia/curand/include:$site/nvidia/cufft/include:${CPATH:-}"
export TORCH_EXTENSIONS_DIR="$d/torch_extensions"
export TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS=3 OMP_NUM_THREADS=4
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
# gsplat reads UTF-8 CUDA sources lazily, even after libraries change the locale.
export PYTHONUTF8=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd third_party/street_crafter
export PYTHONPATH="$d/vendor/datapipelines:$d/vendor/EasyVolcap:$d/vendor/gsplat:$d/vendor/nvdiffrast:$d/vendor/CLIP:$PWD:$PWD/video_diffusion"
stage=validation
trap 'echo "FAILED $stage at line $LINENO" >&2' ERR
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
python -u - --config ../../configs/streetcrafter_090.yaml <<'PY'
import torch
from simple_knn._C import distCUDA2
from diff_point_rasterization import _C
from gsplat.rendering import rasterization
from street_gaussian.config import cfg
from safetensors import safe_open
from video_diffusion.sample_condition import VideoDiffusionModel

with safe_open(cfg.diffusion.ckpt_path, framework="pt") as weights:
    assert any("open_clip.model.visual." in key for key in weights.keys())
xyz = torch.rand(32, 3, device="cuda") + 1
assert torch.isfinite(distCUDA2(xyz)).all()
xyz.requires_grad_()
rgb, alpha, _ = rasterization(
    xyz, torch.randn(32, 4, device="cuda"), torch.full_like(xyz, 0.1),
    torch.full((32,), 0.5, device="cuda"), torch.rand_like(xyz),
    torch.eye(4, device="cuda")[None],
    torch.tensor([[[10., 0., 8.], [0., 10., 8.], [0., 0., 1.]]], device="cuda"),
    32, 32, packed=False)
rgb.sum().backward()
assert alpha.max() > 0 and xyz.grad.isfinite().all() and xyz.grad.abs().max() > 0
print("PASS GPU rasterization, gradients, KNN and checkpoint header")
PY

control=$root/outputs/checkpoints/streetcrafter_control_090
for stage in streetcrafter_control_090 streetcrafter_090; do
    cfg="../../configs/$stage.yaml"
    model="$root/outputs/checkpoints/$stage"
    mkdir -p "$model/trained_model"
    if [[ "$model" != "$control" && ! -e "$model/trained_model/iteration_7000.pth" ]]; then
        # Start both branches from the same fit before diffusion supervision.
        cp "$control/trained_model/iteration_7000.pth" "$model/trained_model/"
    fi
    if [[ ! -s "$model/trained_model/iteration_30000.pth" ]]; then
        python -u train.py --config "$cfg" 2>&1 | tee "$logs/$stage-$SLURM_JOB_ID.train.log"
    fi
    test -s "$model/trained_model/iteration_30000.pth"
    echo "TRAINED $stage"
done

for stage in streetcrafter_control_090 streetcrafter_090; do
    for mode in novel_view trajectory; do
        python -u render.py --config "../../configs/$stage.yaml" mode "$mode" loaded_iter 30000
    done
    for shift in 2.0 3.0; do
        test -s "$root/outputs/checkpoints/$stage/novel_view/test/$shift/color.mp4"
    done
    echo "RENDERED $stage"
done
