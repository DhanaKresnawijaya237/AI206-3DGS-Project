# SplatAD LiDAR rendering on Waymo scene 181

The separate SplatAD experiment completed 30,000 updates on an NVIDIA L40.
Slurm job `97133` exited successfully after 1:18:07, including startup, pilot
and evaluation. The full training command took 4,271 seconds, or 1:11:11.

Both sensors use the same recorded split: 121 training timestamps and 40
held-out timestamps, frames 4, 8, ..., 160. All 40 RGB views and 40 TOP LiDAR
scans were rendered and evaluated. Final checkpoint step 29999 represents
30,000 zero-based updates.

## Held-out averages

Each row is the arithmetic mean across the 40 corresponding held-out frames.
FPS is computed from mean synchronized render time after warm-up, excluding
the first measured frame. Metrics and file writing are outside the timing.

| Metric | Result |
| --- | ---: |
| Squared Chamfer, symmetric sum of directional means | 1.597151 m² |
| Upstream target-count-normalized squared Chamfer | 1.599567 m² |
| Depth MAE over observed returning rays | 0.753529 m |
| Depth RMSE over observed returning rays | 4.438894 m |
| Ray-drop accuracy | 95.8122% |
| Intensity RMSE, per-scan normalized intensity | 0.007305 |
| LiDAR rendering FPS | 16.0597 |
| Camera PSNR, native implementation | 37.58395 dB |
| Camera SSIM, native implementation | 0.956548 |
| Camera LPIPS, native implementation | 0.091619 |
| Camera rendering FPS at 1600 x 1066 | 22.7736 |

The two Chamfer definitions use different denominators when predicted and
ground-truth cloud sizes differ. They are squared distances in square meters,
not distances in meters. Depth errors include observed returns the model
incorrectly classifies as dropped. This prevents evaluating depth only on
the model's successful returns.

## Checks and limitations

- Actual parser outputs matched the exact 121/40 split for both sensors.
- All held-out input RGB images matched the saved StreetGS ground truth.
- Projection tests covered calibrated half-pixel rays, range conservation,
  per-beam poses, nonidentity extrinsics, missing rays and time offsets.
- KD-tree Chamfer matched a small independent brute-force reference.
- All final per-frame reported metrics are finite. All 40 expected RGB files
  and 40 expected point-cloud files exist, alongside the final checkpoint.
- Visual spot checks covered the RGB render at frame 4 and top-down point
  clouds at frames 4 and 160. Nearby road structure aligns, while some distant
  returns are missing or misplaced. The much larger RMSE than MAE indicates
  significant depth outliers; full spatial error analysis remains undone.
- This is one scene and one seed. It uses a custom TFRecord adapter and the
  current official SplatAD configuration, with a small upstream Waymo sensor
  lookup patch. It is not a reproduction of the paper's aggregate benchmark.
- Camera metrics use SplatAD's native implementation. They have not been
  rescored with the common StreetGS/EmerNeRF metric implementation.
- Evaluation covers held-out timestamps at recorded sensor poses. Arbitrary
  LiDAR sensor relocation and editing have not been tested.

![LiDAR geometry spot checks](figures/splatad_181_geometry.png)

The figure displays every tenth point within the plotted ±80 m axes. Numerical
metrics use all points, including outliers outside that displayed region.

## Saved artifacts

- Full per-frame results: `reports/splatad_181_results.json`.
- Exact resolved environment: `reports/splatad_environment.freeze.txt`.
- Adapter, settings, patches and commands: `reports/splatad_protocol.md`.
- Remote final config:
  `outputs/checkpoints/splatad_waymo181/splatad/full/config.yml`.
- Remote checkpoint:
  `outputs/checkpoints/splatad_waymo181/splatad/full/nerfstudio_models/step-000029999.ckpt`.
- Remote renders and predicted/ground-truth point clouds:
  `outputs/renders/splatad_181/full/`.

Implementation credit: the model and renderer are from
[neurad-studio](https://github.com/georghess/neurad-studio) and the authors'
[SplatAD gsplat fork](https://github.com/carlinds/splatad). Our additions are
the retained-TFRecord adapter, exact split handling, sensor compatibility patch,
evaluation orchestration and checked point-cloud metrics.
