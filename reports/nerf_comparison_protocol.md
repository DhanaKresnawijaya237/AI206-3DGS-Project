# StreetGS and EmerNeRF comparison protocol

This experiment compares the existing StreetGS scene 181 checkpoint with
EmerNeRF on the same held-out views. It is a matched-input course experiment,
not a reproduction of either paper's aggregate benchmark table.

| Setting | Both methods |
| --- | --- |
| Waymo validation segment | `8398516118967750070_3958_000_3978_000` |
| Frames | 0 through 160 inclusive |
| Camera | FRONT, Waymo camera 0 in the prepared dataset |
| Resolution | 1600 x 1066 |
| Training/test images | 121 / 40, exact IDs in `data/splits/waymo_val_181.json` |
| Holdout | Frames 4, 8, ..., 160; frame 0 is training |
| Optimization budget | 30,000 updates, seed 0 |
| Slurm resources | One NVIDIA L40 48 GB, 8 CPU cores, 64 GB host RAM |
| Node and account | `l40gpu001`, partition/QoS `a100`, account `gpulab02` |
| Quality evaluation | Same saved ground-truth PNGs and StreetGS PSNR, SSIM, AlexNet LPIPS code |
| Render timing | Both checkpoints in the same GPU allocation, synchronized wall time, one warm-up, first measured view excluded |

Rendering time excludes image loading, ray/camera preparation and image writing.
Both methods produce all 40 full-resolution held-out RGB views. The metric script
scores saved 8-bit PNGs for both methods. Training time is full training-command
wall time including each method's startup, cache updates, logging and checkpoint
overhead. It excludes installation, conversion, the separate pilot and final
common evaluation. Training occurred in separate L40 allocations, so host/GPU
contention can affect training-time comparisons. Equal update counts do not
imply equal computation or equal convergence.

## Revisions and environments

- StreetGS: `c343613afadcb0006b1dfd1ffa8597132f662d26`, Python 3.8,
  PyTorch 1.13.1 with CUDA 11.7.
- EmerNeRF: `8c051d7cccbad3b52c7b11a519c971b8ead97e1a`, Python 3.9,
  PyTorch 2.0.0 with CUDA 11.7, extensions compiled with toolkit 11.8 for SM89.
- nerfacc: `8340e19daad4bafe24125150a8c56161838086fa`.
- tiny-cuda-nn: v1.6, `8e6e242f36dd197134c9b9275a8e5108a8e3af78`.
- EmerNeRF training dependencies: `configs/requirements-emernerf.txt`.
  The resolved environment is saved remotely in
  `outputs/logs/emernerf/environment.freeze.txt` after native builds succeed.

The models retain their own optimizers, learning rates, ray/splat sampling,
losses and scene representations. EmerNeRF uses 8192 rays per update with
dynamic, flow, shadow and sky branches enabled. Feature lifting is disabled
because this experiment compares RGB reconstruction. Its LiDAR depth and
line-of-sight supervision remain enabled. StreetGS uses its upstream scene 181
configuration, including tracks and optimized actor poses. EmerNeRF does not
use those tracks. These method differences must accompany any results table.

## Matched input adapter and upstream patch

`scripts/prepare_emernerf_181.py` reuses the existing lossless RGB images, masks
and camera-time poses. It reconstructs EmerNeRF LiDAR records from the retained
TFRecord and asserts that every point matches the existing StreetGS point cloud.
The adapter preserves the existing first-return, five-laser geometry, including
the existing reader's treatment of TOP LiDAR motion. It does not substitute the
different motion-compensated geometry produced by the stock EmerNeRF converter.
Unavailable flow/ground labels are marked unknown; flow and occupancy evaluation
are disabled. Predicted flow is learned through EmerNeRF's own training losses.

`patches/emernerf-matched-comparison.patch` adds opt-in camera-time poses and
StreetGS's uniform-width intrinsics scaling. It excludes held-out LiDAR from
scene bounds and held-out RGB from training error-map normalization. It also
uses exactly 30,000 updates, matches the tiny-cuda-nn v1.6 binding import,
and removes the mandatory import of the unused nuScenes SDK. The config and
complete patch are tracked for review.

Conversion checks all 40 ground-truth images at the evaluation resolution.
GPU preflight then checks the exact split, camera poses, intrinsics and sampled
held-out images through EmerNeRF's actual loader. A separate 100-update pilot
exercises CUDA training, error-map cache updates and one finite full-resolution
held-out render before the independent full run begins.

## Running and checking the experiment

The data adapter runs in the existing StreetGS environment. The training job
uses the separate `ai206-emernerf` environment and stops on any failed stage.
From the repository root on haoqi:

```bash
tmux new-session -s ai206-emernerf
sbatch --parsable --wait scripts/run_emernerf.sbatch 2>&1 | tee outputs/logs/emernerf/submission.log
```

The current launch uses tmux session `ai206-emernerf`. Read
`outputs/logs/emernerf/status` for the stage and `train.log` for full-run progress.
Slurm owns the allocation, so laptop shutdown and SSH disconnection do not stop
training. Do not submit this command again while the current job is running.

Launch on 2026-11-09: Slurm job `97124` passed the GPU dataset checks,
100-update pilot, both training-only error-cache updates and a finite
full-resolution held-out render before entering the independent full run.

Completed on 2026-11-10: all 30,000 updates and 40 held-out renders finished.
The full training command took 7,222 seconds. Both checkpoints were timed in
job `97124`. Its last metrics stage failed because an upstream import looked
for a relative default config. After fixing config initialization, metrics-only
job `97125` completed without retraining or rerendering. The validated common
results are saved in `reports/nerf_comparison_181.json`.

## Remaining benchmark scenes

The same scripts now accept `--scene` with a three-digit benchmark ID. Existing
script names retain `_181` for compatibility. `configs/emernerf_181.yaml` remains
the common hyperparameter template; the launcher overrides only scene ID and
the selected frame range from each recorded StreetGS split. EmerNeRF saves the
resolved config with every pilot and full checkpoint directory.

The remaining scenes are `006`, `026`, `090`, `105`, `108`, `134`, and `150`.
Run `bash scripts/launch_emernerf_benchmark.sh` in remote tmux to start two L40
allocations, each processing its scenes sequentially. Each scene gets matched
conversion, validation of all held-out RGB images, a separate 100-update pilot,
30,000 full updates, held-out rendering, same-allocation StreetGS timing and
common metric evaluation. Offsets map relative EmerNeRF indices back to absolute
Waymo frame IDs, including scenes starting at frames 20, 96 and 106.

Scene 181's existing checkpoints and results are reused. Per-scene progress is
in `outputs/logs/emernerf/<scene>/status`; the controller is under
`outputs/logs/emernerf-benchmark/`. The final eight-scene arithmetic means and
individual results are written to `outputs/metrics/nerf_benchmark_summary.json`.
Completed scenes are skipped on a later launch. An interrupted full run with
partial checkpoints stops for review instead of overwriting those checkpoints.

The 2026-11-10 launch uses tmux `ai206-emernerf-benchmark` and Slurm jobs
`97127` for scenes 006, 090, 108, 150 and `97126` for scenes 134, 026, 105.
Scenes 006 and 134 passed conversion and actual GPU loader checks, including
all held-out RGB images, using distinct L40 GPU UUIDs. Later scenes repeat
the checks and pilot before their full runs.

All eight scenes completed on 2026-11-10. Both batch jobs exited successfully:
`97126` in 6:30:16 and `97127` in 8:36:17. Every scene has a 30,000-update
checkpoint and common quality metrics for its exact held-out split, totaling
223 held-out views. Per-scene results and unweighted eight-scene means are
saved locally in `reports/nerf_benchmark_summary.json`. Scene 026 showed large
flow norms and cycle loss during training; its final RGB metrics are finite,
but these checks do not establish reliable scene flow or visual quality.

Final outputs are `outputs/checkpoints/ai206/emernerf_181/`,
`outputs/renders/emernerf_181/`, and
`outputs/metrics/nerf_comparison_181.json`. The same job re-times the existing
StreetGS checkpoint and computes common metrics after EmerNeRF finishes.
