# Eight-scene method comparison

Unweighted arithmetic mean across eight per-scene means; 223 held-out FRONT views at 1600x1066.

All RGB quality scores below use the same evaluator and saved ground-truth PNGs. They supersede direct comparisons with SplatAD native RGB scores.

| Method | PSNR, dB, higher | SSIM, higher | AlexNet LPIPS, lower | RGB FPS, higher |
| --- | ---: | ---: | ---: | ---: |
| StreetGS | 34.793 | 0.9389 | 0.0774 | 53.428 |
| EmerNeRF | 31.755 | 0.9108 | 0.1243 | 0.116 |
| SplatAD | 34.070 | 0.9338 | 0.0733 | 24.172 |

StreetGS leads PSNR, SSIM and rendering speed. SplatAD has the lowest LPIPS, with a small advantage over StreetGS. EmerNeRF trails both on these measured RGB scores and rendering speed. These observations are specific to our setup, not a ranking of the papers.

## SplatAD LiDAR results

| Metric | Eight-scene mean |
| --- | ---: |
| Squared symmetric Chamfer, m2 | 0.4739 |
| Native target-normalized Chamfer, m2 | 0.4775 |
| Depth MAE, m | 0.5731 |
| Mean of per-scan depth RMSE, m | 3.0506 |
| Per-scan normalized intensity RMSE | 0.00861 |
| Ray-drop accuracy | 94.96% |
| LiDAR FPS | 15.33 |

Only SplatAD has held-out LiDAR synthesis evaluation here; no comparative LiDAR scores for StreetGS or EmerNeRF.

## Interpretation limits

SplatAD is a separate sensor experiment: per-beam motion compensation, rolling-shutter timing, per-axis intrinsics scaling, TOP first return and Waymo GT actor tracks. StreetGS/EmerNeRF share their earlier processed geometry, camera calibration and split; EmerNeRF does not use actor tracks. This is not a strictly matched-input three-method ablation.

Sensor FPS uses synchronized forward passes, excluding metrics and IO. Concurrent jobs may share the GPU host. No eight-scene training-time mean is reported because scene 090 diagnostic instrumentation adds overhead.

Scene 090 uses the first diagnostic repeat, with the same inputs, seed and training hyperparameters. The original run became nonfinite; its checkpoint and evidence remain preserved. The repeat completed 30000 updates and all 25 held-out camera/LiDAR pairs with finite metrics. This is a recovered eight-scene result, not eight successful initial runs. Other seven scenes use their original successful full runs.

No repeated seeds or confidence intervals are available. The small LPIPS gap is not evidence of statistical significance. EmerNeRF scene 026 had finite RGB metrics despite large flow/cycle values; this comparison does not validate its scene flow.

StreetGS training-command wall time averaged 43.47 minutes per scene and EmerNeRF 120.51 minutes. These include startup/cache/logging/checkpoints and came from different allocations. SplatAD training time is omitted from the three-way ranking because its 090 repeat includes diagnostic overhead.

Machine-readable values and per-scene RGB results: [three_method_comparison.json](three_method_comparison.json). Full SplatAD per-view/native metrics and recovery record: [splatad_benchmark_recovered_summary.json](splatad_benchmark_recovered_summary.json).

Common SplatAD scoring was verified for all 223 held-out images in successful Slurm job 97246, with matching dimensions/splits and finite metrics.
