# AI206 - 3DGS Project

Course project for dynamic driving-scene reconstruction with Street Gaussians
(Street-GS). Project code is not implemented yet; upstream source is pinned as a
Git submodule.

## Layout

```text
configs/              Experiment and scene configurations
data/
  raw/                Original dataset files (local only)
  processed/          Prepared images, poses, tracks and point clouds (local only)
  splits/             Versioned train/test frame lists
models/               Project model code and StreetGS modifications, not weights
scripts/              Data preparation, training, rendering and evaluation entry points
evaluation/           Image-quality and rendering-speed evaluation code
utils/                Shared project utilities
tests/                Checks for project code
third_party/          Pinned upstream Street Gaussians source
outputs/
  checkpoints/        Trained weights and saved Gaussian scenes (local only)
  renders/            Rendered images and videos (local only)
  metrics/            Per-run evaluation results (local only)
  logs/               Training and execution logs (local only)
reports/
  figures/            Selected figures for the report and presentation
```

Empty directories contain `.gitkeep` placeholders so Git preserves the layout.
Dataset files under `data/raw/` and `data/processed/`, and generated files under
`outputs/`, are ignored. Keep train/test split definitions and experiment configs
in Git. Copy final tables and selected figures into `reports/` when preparing
deliverables.

## Project scope

- Select one driving sequence and hold out frames for evaluation.
- Train Street Gaussians and render the held-out views.
- Report PSNR, SSIM, LPIPS and rendering FPS.
- Analyze moving-vehicle artifacts, floaters and distant regions.

The course brief identifies `zju3dv/street_gaussians` as the upstream project.
It is included unchanged at commit `c343613afadcb0006b1dfd1ffa8597132f662d26`
under `third_party/street_gaussians/`, with its original license. Initialize it
after cloning with `git submodule update --init --recursive`.

## Remote setup

The working clone on `ssh haoqi` is located at:

```text
/lab/haoq_lab/cse12312032/projects/AI206-3DGS-Project
```

An isolated Conda environment named `ai206-streetgs` uses Python 3.8, matching
upstream. The intended PyTorch versions are pinned in
`configs/constraints-haoqi.txt`; CUDA toolkit 11.7 is available on this account.
Installation logs are kept in `outputs/logs/` on the remote machine.

Environment installation commands, run from the repository root:

```bash
conda create -n ai206-streetgs python=3.8 pip
conda activate ai206-streetgs
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
pip install -c configs/constraints-haoqi.txt torch torchvision torchaudio

# Install the CUDA-11-era nvdiffrast release separately from upstream's unpinned URL.
sed '/^git+https:\/\/github.com\/NVlabs\/nvdiffrast.git/d' \
  third_party/street_gaussians/requirements.txt > outputs/logs/requirements-python.txt
pip install -c configs/constraints-haoqi.txt -r outputs/logs/requirements-python.txt
pip install git+https://github.com/NVlabs/nvdiffrast.git@729261dc64c4241ea36efda84fbf532cc8b425b8
```

The native rasterization and nearest-neighbor extensions still require a CUDA
build before training. Do not treat package downloads as GPU validation.

The remote clone was transferred through a Git bundle because that account has
no authentication for the private GitHub repository. Its `origin` points to
GitHub, but direct fetch/push still requires remote GitHub authentication.

The upstream sample-data folder provides `002.zip` and `031.zip`. Both returned
Google Drive download-quota errors during setup on 2026-11-06. Google Drive
connections also timed out from the cluster. No dataset has been downloaded or
selected for the final experiment.

The SSH target is a cluster login node. Training, preprocessing, rendering,
evaluation and GPU tests have not been run. GPU work must use an appropriate
compute-node allocation later.

As work is added, document the upstream revision, reused code, project changes,
environment setup, data preparation and exact commands for each reported result.
Keep the written report, presentation materials and team contribution statement
under `reports/`.
