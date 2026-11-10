# SplatAD LiDAR experiment on Waymo scene 181

This is a separate SplatAD experiment for the project's LiDAR-rendering extension.
It uses the official model from neurad-studio, pinned as a Git submodule at
`8ba9b5116b8a2822a80c64f63a4ae64c5871aa68`, and SplatAD's gsplat fork
`6e31ad766d39e0c33f9034a2ed772d51364b2343`. It does not modify the completed
StreetGS or EmerNeRF runs.

`patches/splatad-waymo-sensor.patch` fills the missing WOD64 cases in the
upstream sensor lookup functions, using its existing Waymo elevation table,
0.140625-degree azimuth tiling and 10 Hz revolution. The upstream Waymo parser
declares this sensor type, but the SplatAD data manager otherwise rejects it.

## Data and sensor conventions

- Raw validation segment: `8398516118967750070_3958_000_3978_000`.
- Frames 0 through 160 inclusive, FRONT camera and TOP LiDAR first return.
- The recorded StreetGS split applies to both sensors: 121 training timestamps
  and 40 held-out timestamps, 4, 8, ..., 160. Frame 0 is training.
- RGB images are reused losslessly and resized once to 1600 x 1066. The adapter
  validates all held-out pixels against the saved StreetGS ground truth.
- LiDAR is reconstructed from the retained TFRecord, including missing beams,
  per-scan min/max intensity normalization, actual beam inclinations and
  extrinsics. No Waymo v2 download is needed for this adapter.
- The conversion follows the Waymo SDK's half-pixel azimuth and per-beam pose
  transformations. This corrects the missing motion compensation and different
  azimuth sampling in the simple reader used by our earlier RGB experiments.
  The previous datasets remain intact; the new cache is `data/processed/splatad/181`.
- As in the official neurad-studio Waymo parser, per-ray time is approximated
  from azimuth at 10 Hz, scan timestamps use a +50 ms center offset, and camera
  poses are adjusted to the center of rolling-shutter exposure. The adapter
  uses an orthonormal rotation exponential instead of a first-order rotation.
- Camera projection is pinhole, as in the official Waymo parser. Each axis of
  the intrinsics scales with its image dimension. This is a separate sensor
  experiment, not a replacement for the matched StreetGS/EmerNeRF RGB benchmark.
- Dynamic actor trajectories use Waymo ground-truth cuboids, dimensions and
  speeds. Cuboid timestamps use the mean capture time of returns inside each box.
  Held-out actor poses are known motion input; held-out point clouds and RGB
  are excluded from initialization and training sampling by the parser split.

## Training and validation

The new `ai206-splatad` environment uses Python 3.10 and PyTorch 2.0.1 with
CUDA 11.7 runtime, with native extensions built by toolkit 11.8 for SM89.
Version constraints are in `configs/constraints-splatad.txt`; resolved packages
will be saved in `outputs/logs/splatad/environment.freeze.txt`.
Tiny-cuda-nn uses the existing pinned v1.6 source from the EmerNeRF setup.

The job requests one NVIDIA L40, eight CPU cores, 64 GB RAM and up to 24 hours.
It converts the data, checks actual parser outputs and sensor splits, compiles
CUDA extensions, then runs a separate 100-update pilot. The pilot must render
one finite full-resolution RGB view and one nonempty LiDAR point cloud, with
finite Chamfer/depth metrics, before full training starts.

Full training uses 30,000 updates, seed 0 and the official SplatAD optimizer
and loss configuration. Zero-based final checkpoint step 29999 means 30,000
updates. Intermediate held-out evaluation and FID are disabled; final held-out
evaluation runs separately. Resolved configs are saved alongside checkpoints.
The launcher refuses to overwrite an existing full-run output directory.

## Evaluation

Each of the 40 held-out timestamps gets RGB and LiDAR rendering. Point clouds
are compared in the same sensor coordinate system, in meters, with predicted
ray drops applied to the reconstructed cloud.

- Standard squared Chamfer is the sum of the mean squared nearest-neighbor
  distances in both directions, in square meters.
- The official implementation's target-count-normalized Chamfer is also
  reported. It uses a different denominator when cloud sizes differ.
- Depth MAE and RMSE are reported in meters over observed returning rays,
  including rays the model incorrectly predicts as dropped. Native depth,
  intensity and ray-drop metrics are retained too.
- Exact CPU KD-tree nearest-neighbor searches replace the quadratic distance
  matrices for evaluation only. A small brute-force reference verifies both
  Chamfer definitions. The model and training losses are unchanged.
- Camera PSNR/SSIM/LPIPS use SplatAD's native metric code. They should not be
  silently mixed with the common StreetGS/EmerNeRF metric implementation.
  The later [three-method comparison](three_method_comparison.md) separately
  rescores SplatAD's saved RGB PNGs with that common evaluator. Its quality
  comparison uses those recomputed scores, preserving the native scores here.
- Sensor rendering FPS uses synchronized forward-pass timing, one warm-up,
  and excludes the first measured view. Metrics and file writing are excluded.

Run from the repository root inside remote tmux:

```bash
sbatch --parsable --wait scripts/run_splatad.sbatch
```

Progress: `outputs/logs/splatad/status`. Final metrics:
`outputs/metrics/splatad_181_full.json`. Rendered RGB, predicted/ground-truth
point clouds and depth arrays: `outputs/renders/splatad_181/full/`.

## Initial setup findings

The official PyTorch wheel host timed out from haoqi. The Tsinghua mirror
successfully installed the CUDA 11.7 PyTorch build. An incomplete `retrying`
package metadata directory in the new environment was repaired during package
installation. Actual CUDA/pilot outcomes are recorded in the job logs; no
full-run result is claimed until those checks pass.

Launch on 2026-11-10: remote tmux session `ai206-splatad`, Slurm job `97131`.
Raw conversion finished for all 161 frames and all 40 held-out RGB comparisons
passed. The isolated environment passed `pip check`. Native CUDA builds and
the actual parser/pilot checks run next in that allocation.

Completed on 2026-11-10 in job `97133`, which reused the converted data and
compiled bindings after the serializer pin and WOD64 sensor lookup fixes.
The pilot passed RGB and LiDAR rendering and finite point-cloud metrics.
The full run completed all 30,000 updates and all 40 held-out evaluations for
both sensors. Results, visual spot checks and limitations are recorded in
`reports/splatad_results.md`; complete per-frame results are in
`reports/splatad_181_results.json`.

## Remaining seven scenes

The same scripts accept `--scene` with any of the eight three-digit benchmark
IDs. Existing `_181` filenames and `Waymo181Config`/`Waymo181` class names
remain for compatibility with the completed scene 181 checkpoint's YAML.
The sensor builders now preserve absolute frame IDs and variable sequence
lengths. The recorded split is the source of truth; the parent parser's
fraction/linspace settings are overridden by explicit frame membership.

`bash scripts/launch_splatad_benchmark.sh` starts two remote L40 allocations:
one processes 006, 090, 108, 150; the other processes 134, 026, 105.
Each scene receives conversion and calibration checks, pixel-exact held-out
input RGB checks, actual camera/LiDAR split validation, a separate 100-update
pilot and its held-out rendering check, then 30,000 updates and full held-out
evaluation. All hyperparameters, sensor choices, seed and allocated resources
match the completed scene 181 experiment. Only the scene and its frame range
change. No additional Waymo download is required.

The native libraries are already installed and compiled; the batch jobs check
the environment without modifying it concurrently. The controller applies
the tracked Waymo sensor patch once before launching parallel jobs.
Scene 181's results are reused and its outputs are preserved.

Progress lives under `outputs/logs/splatad/<scene>/status` and the controller
under `outputs/logs/splatad-benchmark/`. Per-scene configs/checkpoints are in
`outputs/checkpoints/splatad_waymo<scene>/splatad/{pilot,full}/`.
The final equal-scene-weight summary, including the existing scene 181 result,
will be saved to `outputs/metrics/splatad_benchmark_summary.json`.
An interrupted full run with an existing output directory stops for review
instead of silently overwriting its checkpoint. Completed full checkpoints
can proceed to evaluation when the recorded training time is present.

The seven-scene launch uses remote tmux `ai206-splatad-benchmark`, job `97136`
for 006, 090, 108, 150 and job `97137` for 134, 026, 105. Before submission,
all eight real sensor builders passed frame/split tests, all source files and
held-out RGB references were present, and the environment passed `pip check`.
The raw TOP sensor headers were also checked for all eight sequences: each
has a 64 x 2650 range image, 64 calibrated inclinations, per-beam poses and
both returning and missing rays.

The first scenes, 006 and 134, passed raw conversion, pixel-exact input checks,
actual 65/21 and 70/23 camera/LiDAR split checks, and 100-update pilots with
finite held-out RGB and nonempty LiDAR output. They then entered independent
30,000-update full runs. Later scenes repeat these checks as they start.

### Interrupted lane and recovery

Job `97136` completed scenes 006 and the training of 090, then stopped during
090's first held-out LiDAR evaluation. Job `97137` completed 134, 026 and 105.
The existing scene 181 result remains intact, giving five fully evaluated scenes.

An evaluation-only diagnostic job `97151` reused 090's final checkpoint and
confirmed that held-out frame 4 had zero predicted returns because all 327,680
ray-drop logits were NaN. Its 152,459 ground-truth points were finite, as were
the rendered depth values. TensorBoard scalars show the first logged nonfinite
training loss at step 23,450, persisting through the end of training. This is
a numerical failure of that run, not a valid zero-error or empty-target result.
The precise cause has not been established. No replacement Chamfer score or
eight-scene average is reported for this failed reconstruction.

The checkpoint and diagnostic arrays are preserved. Job `97150`, launched in
tmux `ai206-splatad-recovery`, resumes scenes 108 and 150 independently. The
batch launcher now reuses completed full checkpoints for evaluation without
retraining the pilot or replacing the trained model.

Further read-only audits found all 103 cached scans finite and sampled LiDAR
geometry consistent with the official Waymo SDK. The final checkpoint contains
nonfinite learned parameters and optimizer states. A separate instrumented
repeat, job `97155`, is investigating the first failing operation. See
[scene 090 investigation](splatad_090_diagnosis.md) for evidence and limits.

The recovery is now complete. Scene 150 passed evaluation and job 97150 exited
successfully. Scene 090's instrumented repeat completed without reproducing
the numerical failure, then passed all 25 held-out RGB/LiDAR pairs in job 97181.
The explicitly labeled [recovered eight-scene summary](splatad_benchmark_recovered_summary.json)
uses that repeat for 090, preserves the original failure, and omits a combined
training-time mean because diagnostic overhead makes 090's timing different.
