# AI206 - 3DGS Project

Course project for dynamic driving-scene reconstruction with Street Gaussians
(Street-GS). This repository currently contains only the project skeleton.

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
third_party/          Upstream code integrations, to be selected later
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
No upstream code, dependencies, dataset or trained weights have been added.
Dataset selection, environment setup and runnable commands are pending.

As work is added, document the upstream revision, reused code, project changes,
environment setup, data preparation and exact commands for each reported result.
Keep the written report, presentation materials and team contribution statement
under `reports/`.
