# Street Gaussians on and beyond the recorded camera path

[Read the review draft](reports/latex/report-review.pdf) | [LaTeX source](reports/latex/report-review.tex) | [Setup](#setup) | [Evaluation downloads](#evaluation-downloads)

**What can a driving-scene model show when a vehicle moves or the camera changes lanes?**
We study this question on eight Waymo scenes. StreetGS gives the highest
PSNR on the recorded route. For a camera shifted 3 m sideways, StreetCrafter
with diffusion gives the lowest FID. Against its matched control, diffusion improves shifted views at a cost of
0.47 dB on the original route.

## Reconstructing the recorded route

We held out 223 FRONT images and scored all three models against the same
reference images. Each scene contributes equally to the means.

| Method | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | FPS ↑ |
| --- | ---: | ---: | ---: | ---: |
| StreetGS | **34.793** | **0.9389** | 0.0774 | **53.428** |
| EmerNeRF | 31.755 | 0.9108 | 0.1243 | 0.116 |
| SplatAD | 34.070 | 0.9338 | **0.0733** | 24.172 |

StreetGS and SplatAD both represent vehicles explicitly. EmerNeRF learns
motion without vehicle tracks. The [RGB comparison](reports/three_method_comparison.md)
documents the different inputs and timing protocol.

## Moving a vehicle

Whole-image scores hide some of the largest differences. Refining StreetGS
tracks improved PSNR by **2.16 dB inside moving-vehicle boxes** and 0.04 dB
on background pixels. The vehicle gain held in all eight scenes, although
individual frames still showed placement errors.

![Scene 181 at frame 56. The original SUV, its removal and a one-metre translation.](reports/latex/figures/editing_181.png)

Removing the SUV reveals road markings and a traffic island. The [edit](reports/object_editing.md)
changes one actor at render time. It uses no inpainting or retraining.
Moving a vehicle can reveal surfaces that the camera barely saw, and
the original shadows can remain.

## Moving the camera

A lateral camera shift exposes new surfaces throughout the image.
We kept the traffic on its recorded tracks and rendered the same 909
timestamps at 2 m and 3 m offsets. The shifted paths have no ground-truth
images, so we measure visual similarity to real footage and consistency
between frames.

### What diffusion adds

We adapted [StreetCrafter](https://arxiv.org/abs/2412.13188) to the same
Waymo splits. Its two branches share a StreetGS-based implementation
and a 7,000-update checkpoint per scene. One continues training on recorded
views. The other also learns from diffusion-generated views. Both finish
at 30,000 updates on an RTX 8000. This pair isolates the effect of adding
diffusion. The original StreetGS run uses a different implementation and
initialization.

| Model | FID 2 m ↓ | FID 3 m ↓ | Warp 2 m ↓ | Warp 3 m ↓ |
| --- | ---: | ---: | ---: | ---: |
| StreetGS | 92.60 | 115.10 | 8.77 | 9.41 |
| EmerNeRF | 122.40 | 146.95 | 8.93 | **9.28** |
| SplatAD | 93.13 | 122.72 | 8.72 | 9.46 |
| StreetCrafter without diffusion | 90.19 | 112.72 | 9.54 | 10.84 |
| StreetCrafter with diffusion | **82.31** | **98.23** | **8.61** | 9.62 |

Fréchet Inception Distance (FID) compares the shifted videos to real FRONT footage. No camera recorded
the shifted poses. Warp is optical-flow-aligned RGB error multiplied by
1,000. All five models share a visibility mask, so these values differ from
the earlier two-model evaluation. We excluded 8 of 901 adjacent pairs at
2 m and 23 at 3 m with no shared pixels. FID uses every frame.

![Five renderings of Waymo scene 026 at frame 50, shifted 3 m. The bright road streak left of the pickup in the control disappears with diffusion.](reports/latex/figures/shift026.png)

**At 3 m, diffusion reduced FID in all eight scenes**, lowering the mean by
12.86% against its control. At 2 m the mean fell by 8.74%, with six scenes
improving. EmerNeRF had the lowest 3 m warp error despite the blurred pickup
in the example above. A low temporal error can also reflect smooth images.

### What changes on the original route?

We returned both branches to the same 223 held-out views and timed their
Gaussian renderers on an L40. Adding diffusion reduced held-out PSNR by
0.47 dB. SSIM and LPIPS also worsened.

| Recorded-route evaluation | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | FPS ↑ |
| --- | ---: | ---: | ---: | ---: |
| Without diffusion | 31.519 | 0.9050 | 0.0382 | 36.93 |
| With diffusion | 31.048 | 0.8997 | 0.0423 | 38.24 |

Near stops, small changes in apparent travel direction can reverse the
camera offset. On the four scenes without reversals, the 3 m FID improvement
persists. At 2 m the paired 95% interval includes zero. These results
support using diffusion for adjacent-lane imagery, with no guarantee that
the newly visible surfaces are geometrically accurate.

[Per-scene results, coverage and bootstrap intervals](reports/novel_views.json)
include the original StreetGS (`street`), EmerNeRF (`emer`), SplatAD (`splat`)
and the two StreetCrafter branches (`control`, `enhanced`). The JSON stores
warp error on the original 0 to 1 scale. The earlier evaluation release covers
the original experiments only.

## Complementary LiDAR study

SplatAD also predicts TOP LiDAR returns. Scene 181, the SUV editing example,
has the highest mean squared symmetric Chamfer distance in the sensor study
(1.5972 m² versus 0.4739 m² across scenes). Some distant returns are
missing or shortened. We evaluated SplatAD independently using its own
camera and LiDAR outputs. The [eight-scene sensor results](reports/splatad_benchmark_recovered_summary.json)
include the diagnostic repeat for scene 090.

## Evaluation downloads

Sign in with a GitHub account that has read access to this private repository.
The [evaluation release](https://github.com/DhanaKresnawijaya237/AI206-3DGS-Project/releases/tag/ai206-evaluation-v1)
includes [SHA-256 checksums](https://github.com/DhanaKresnawijaya237/AI206-3DGS-Project/releases/download/ai206-evaluation-v1/release-sha256.txt).

- [AI206-metrics.zip](https://github.com/DhanaKresnawijaya237/AI206-3DGS-Project/releases/download/ai206-evaluation-v1/AI206-metrics.zip) contains per-scene inputs for [rebuilding the original benchmark tables](#rebuild-the-report) without a GPU.
- [StreetGS-181.zip](https://github.com/DhanaKresnawijaya237/AI206-3DGS-Project/releases/download/ai206-evaluation-v1/StreetGS-181.zip) contains the [scene 181 checkpoint and 40 predictions](#scene-181-evaluation-without-training). Read the included notice and agreement before use. The model and predictions are released under the [Waymo Dataset License Agreement for Non-Commercial Use](https://waymo.com/open/terms/), including its restrictions on downstream use and modification.

## Experiment settings

The settings below describe the original StreetGS, EmerNeRF and SplatAD runs.

| Setting | Value |
| --- | --- |
| Dataset | Waymo validation scenes `006`, `026`, `090`, `105`, `108`, `134`, `150`, `181` |
| Camera | FRONT, 1600 x 1066 pixels |
| Test split | Every fourth relative frame after frame 0; 223 held-out views in total |
| Training | 30,000 updates, seed 0 |
| Hardware | NVIDIA L40, 48 GB VRAM |
| RGB evaluation | PSNR, SSIM, AlexNet LPIPS, rendering FPS |
| LiDAR evaluation | Squared Chamfer distance, depth error, intensity error, ray-drop accuracy |

Exact frame ranges and train/test IDs are recorded in
[`data/splits/`](data/splits/). Results are averaged equally across scenes.
StreetGS and EmerNeRF share the prepared camera inputs. SplatAD uses a separate
sensor adapter with motion compensation and rolling-shutter timing; its inputs
are described in the [SplatAD protocol](reports/splatad_protocol.md).

## Setup

Training runs on Linux with Conda, an NVIDIA GPU, a CUDA toolkit, and COLMAP.
The batch scripts use Slurm. Run commands from the repository root unless noted.

```bash
git clone --recurse-submodules https://github.com/DhanaKresnawijaya237/AI206-3DGS-Project.git
cd AI206-3DGS-Project
mkdir -p outputs/logs outputs/dependencies
```

Use separate environments for the three methods:

| Environment | Python | PyTorch / torchvision | Installation reference |
| --- | --- | --- | --- |
| `ai206-streetgs` | 3.8 | 1.13.1 / 0.14.1, CUDA 11.7 | [StreetGS](third_party/street_gaussians/README.md) |
| `ai206-emernerf` | 3.9 | 2.0.0 / 0.15.1, CUDA 11.7 | [EmerNeRF](third_party/EmerNeRF/README.md#installation) |
| `ai206-splatad` | 3.10 | 2.0.1 / 0.15.2, CUDA 11.7 | [neurad-studio](third_party/neurad-studio/README.md#1-installation-setup-the-environment) |

### StreetGS and preprocessing

Run the installation and GPU checks inside a compute-node allocation.

```bash
conda create -n ai206-streetgs python=3.8 pip
conda activate ai206-streetgs
export CUDA_HOME="$HOME/cuda-11.7"
export PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS=4
export TORCH_CUDA_ARCH_LIST='8.6+PTX'

pip install -c configs/constraints-haoqi.txt torch torchvision torchaudio
sed '/^git+https:\/\/github.com\/NVlabs\/nvdiffrast.git/d' \
  third_party/street_gaussians/requirements.txt > outputs/logs/streetgs-dependencies.txt
pip install -c configs/constraints-haoqi.txt -r outputs/logs/streetgs-dependencies.txt
pip install git+https://github.com/NVlabs/nvdiffrast.git@729261dc64c4241ea36efda84fbf532cc8b425b8
pip install -c configs/constraints-haoqi.txt -r configs/requirements-preprocessing.txt
pip install ./third_party/street_gaussians/submodules/simple-waymo-open-dataset-reader
pip install ninja
pip install --no-deps --no-build-isolation \
  ./third_party/street_gaussians/submodules/diff-gaussian-rasterization \
  ./third_party/street_gaussians/submodules/simple-knn
python tests/validate_cuda.py
```

Preprocessing builds the pinned GroundingDINO extension automatically.

### EmerNeRF and SplatAD

Create `ai206-emernerf` and `ai206-splatad` using the Python versions above and
follow their linked installation guides with the project dependency pins:

- EmerNeRF: [`configs/requirements-emernerf.txt`](configs/requirements-emernerf.txt).
- SplatAD: [`configs/constraints-splatad.txt`](configs/constraints-splatad.txt),
  passed with `pip install -c configs/constraints-splatad.txt ...` when installing
  the pinned neurad-studio source and its dependencies.

Build their native extensions with CUDA toolkit 11.8. Both environments use
**tiny-cuda-nn v1.6**, commit `8e6e242f36dd197134c9b9275a8e5108a8e3af78`.
EmerNeRF uses **nerfacc**, commit `8340e19daad4bafe24125150a8c56161838086fa`.
SplatAD uses the **carlinds/splatad gsplat fork**, commit
`6e31ad766d39e0c33f9034a2ed772d51364b2343`. Set
`TCNN_CUDA_ARCHITECTURES=89` for the L40 when building tiny-cuda-nn.
The resolved SplatAD packages are in
[`reports/splatad_environment.freeze.txt`](reports/splatad_environment.freeze.txt).

The supplied launchers expect Conda environments under
`$HOME/miniconda3/envs/`, CUDA under `$HOME/cuda-11.7` and `$HOME/cuda-11.8`,
and the project's Slurm account/node settings. For another server, update these
paths and the `#SBATCH` settings. Also set the COLMAP binary path in
[`scripts/colmap`](scripts/colmap).

## Data preparation

The raw sequence filenames, download locations, hashes, and selected frame
ranges are listed in
[`data/benchmark_waymo_sources.json`](data/benchmark_waymo_sources.json).
Place the eight TFRecords in `data/raw/waymo/validation/`.

For the existing `haoqi` SSH setup, the following command downloads and verifies
the files locally, then transfers them to the server. Run it on the workstation:

```bash
python -u scripts/download_benchmark.py
```

Download the authors' [tracking predictions](https://drive.google.com/file/d/1bMDOMtZdyP3m8qY1Phb5Sr6Po-QWFIWk/view)
as `data/raw/waymo/tracking/result.json` on the training server. The downloader
uses the existing server path in `scripts/download_benchmark.py`; adjust it if
using a different checkout.

Before preprocessing, prepare the models listed in
[`data/preprocessing_models.json`](data/preprocessing_models.json):

- SAM ViT-H at `outputs/checkpoints/preprocessing/sam_vit_h_4b8939.pth`.
- GroundingDINO Swin-B weights and config in the Hugging Face cache.
- The `bert-base-uncased` tokenizer and model in the Hugging Face cache.

The preprocessing job runs offline, so cache these files first. Then run:

```bash
sbatch --wait scripts/preprocess_benchmark.sbatch
```

This converts the sequences, generates LiDAR depth and sky masks, prepares
COLMAP geometry, and validates the frame splits. Prepared StreetGS data is
saved in `data/processed/waymo/validation/<scene>/`. The EmerNeRF and SplatAD
jobs generate their own adapters from these inputs and the retained TFRecords.

## Training and rendering

Use a remote tmux session so the controller survives an SSH disconnect:

```bash
tmux new -s ai206-project
```

Run the following stages in order. StreetGS checkpoints and renders are used
by the later comparisons and editing commands.

### StreetGS

```bash
bash scripts/launch_benchmark.sh
```

The controller runs a pilot, trains all eight scenes, renders their held-out
views, and evaluates image quality and rendering speed.

### EmerNeRF

```bash
sbatch --wait scripts/run_emernerf.sbatch 181
bash scripts/launch_emernerf_benchmark.sh
```

The first command runs scene 181. The controller processes the other seven
scenes and computes the eight-scene summary. Each scene includes data
validation, a pilot, training, held-out rendering, and common RGB evaluation.

### SplatAD

Apply the Waymo sensor patch once, then run scene 181 and the remaining scenes:

```bash
git -C third_party/neurad-studio apply --reverse --check \
  "$PWD/patches/splatad-waymo-sensor.patch" 2>/dev/null || \
  git -C third_party/neurad-studio apply "$PWD/patches/splatad-waymo-sensor.patch"
sbatch --wait scripts/run_splatad.sbatch 181
bash scripts/launch_splatad_benchmark.sh
```

Each scene includes sensor conversion, validation, a pilot, training, and
held-out RGB/LiDAR evaluation. Scene 090's archived result uses a successful
diagnostic repeat after the original run became nonfinite. Its checkpoint is
kept separately as `diagnostic-first-failure`; the original failure is retained.
See the [failure analysis](reports/splatad_090_diagnosis.md).

### StreetCrafter training

The [StreetCrafter implementation](third_party/street_crafter) supplies the
dynamic Gaussian model and diffusion supervision. Use the upstream
[setup and pretrained weights](https://github.com/zju3dv/street_crafter)
with the [RTX 8000 compatibility patch](patches/streetcrafter-rtx8000.patch).
The lab launcher expects its Python environment, CUDA toolkit, vendored
dependencies and `vista_condition_multi_cameras.safetensors` under
`outputs/dependencies/streetcrafter/`. Adapt those paths and Slurm settings
for other systems.

The checked-in launcher covers scene 090. After Waymo preprocessing, run
the conversion once in the StreetCrafter environment, then submit the job.

```bash
python scripts/prepare_streetcrafter.py 090
sbatch scripts/train_streetcrafter.sbatch
```

The [enhanced configuration](configs/streetcrafter_090.yaml) and
[control](configs/streetcrafter_control_090.yaml) share the FRONT split
and predicted tracks. The adapter blanks held-out LiDAR and sky guidance.
For the other scenes we substituted each split's inclusive frame range,
scene ID and output paths. The full five-model rendering and scoring jobs
ran on the lab server. Their archived results are included in this checkout.

### Scene 090 checks

From the repository root, the first command audits the original full checkpoint,
optimizer state, TensorBoard events and 103 prepared scans. The second compares
raw frames 0, 4, 50 and 102 against the cache using the official Waymo SDK.
The SDK environment used Python 3.9, TensorFlow 2.11.0 and
`waymo-open-dataset-tf-2-11-0==1.6.0`. Change the environment paths as needed.

```bash
CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/ai206-splatad/bin/python scripts/diagnose_splatad_090.py
CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/InvRGBL/bin/python scripts/check_splatad_090_sdk.py
```

Both checks write JSON under `outputs/logs/splatad-benchmark/recovery/`.
The original failed checkpoint is needed to reproduce its nonfinite counts.
The SDK check runs independently. Neither command trains a model.

To reproduce the instrumented repeat in a fresh experiment directory, run the
following in an L40 allocation after preparing SplatAD scene 090. The trace
command starts a new 30,000-update run and refuses to overwrite earlier evidence.
Skip it when evaluating an existing diagnostic checkpoint.

```bash
export PATH="$HOME/miniconda3/envs/ai206-splatad/bin:$HOME/cuda-11.8/bin:$PATH"
export CUDA_HOME="$HOME/cuda-11.8" PYTHONPATH="$PWD:$PWD/third_party/neurad-studio"
export TCNN_CUDA_ARCHITECTURES=89 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4
export OMP_NUM_THREADS=8 WANDB_MODE=disabled QT_QPA_PLATFORM=offscreen
python -u scripts/trace_splatad_090.py
python -u scripts/evaluate_splatad_181.py diagnostic-first-failure --scene 090
```

Detach from tmux with **Ctrl-b**, then **d**. Reconnect with
`tmux attach -t ai206-project`.

## Common RGB evaluation

To rescore the archived RGB renders with the same PSNR, SSIM, and AlexNet LPIPS
implementation, activate `ai206-streetgs` inside an L40 allocation and run:

```bash
for scene in 006 026 090 105 108 134 150 181; do
  python scripts/compare_nerf_metrics.py --scene "$scene"
  python scripts/compare_splatad_metrics.py --scene "$scene"
done
```

These commands use the saved renders, ground-truth images, and timing files.
The SplatAD scorer expects the separately saved diagnostic repeat for scene 090.
For a new successful standard run, use `python scripts/compare_splatad_metrics.py --scene 090 --full-090`
in place of that scene's SplatAD command. Omit `--recovered` when aggregating
fresh full runs. This writes `splatad_benchmark_summary.json` separately from
the archived recovery results.
They do not retrain or rerender models. Rendering FPS excludes metric
calculation and image writing; training time excludes data preparation and
separate pilots. The full protocols are in the
[NeRF comparison](reports/nerf_comparison_protocol.md) and
[three-method comparison](reports/three_method_comparison.md).

## Track refinement and failure analysis

After the baseline runs, train StreetGS with fixed tracks. This reuses the
original per-scene initialization and writes separate checkpoints. The switch
also changes held-out pose interpolation. Run the scoring commands from the
repository root in the StreetGS environment with all three methods' renders.

```bash
sbatch --wait scripts/train_benchmark.sbatch fixed_tracks 006 026 090 105 108 134 150 181
python scripts/region_psnr.py --fixed
python scripts/failure_analysis.py
# In an L40 allocation with the StreetGS CUDA extensions
python scripts/probe_sky.py
cp outputs/failure_review/{case_108,case_181,probe}.png reports/latex/figures/
```

The region scorer prints equal-scene PSNR means and saves per-view scores in
`outputs/metrics/region_psnr_*_fixed.json`. Vehicle masks use projected Waymo
boxes moving at least 1 m/s. Empty vehicle regions are skipped. The background
excludes moving boxes of every class.

The failure script computes RGB errors by camera depth at projected LiDAR
samples and saves counts and squared errors in
`outputs/metrics/streetgs_depth_errors.json`. Review the sequence strips in
`outputs/failure_review/` from left to right as reference, StreetGS and fixed
tracks. The traffic-light rows correspond to frames 120 through 144 in steps
of four. The scene 026 probe compares individual Gaussian removals with a local change
to sky color. It restores the baseline render and never saves model changes.

## Object-level editing

Using the trained StreetGS scene 181 checkpoint:

```bash
sbatch --wait scripts/render_edits.sbatch pilot
sbatch --wait scripts/render_edits.sbatch clip
```

[`configs/editing_waymo_181.yaml`](configs/editing_waymo_181.yaml) selects a
vehicle and renders the original scene, removal, and translations of 0.5 m and
1 m. Outputs include comparison images, a video, and validation records under
`outputs/renders/editing/waymo_181/`. See the
[editing results](reports/object_editing.md) for the observations and limitations.

## Rebuild the report

The draft builds as `report-review.pdf` beside the original `report.pdf`.

Run from the repository root. With the committed summaries and figures, Python
3.10+, Matplotlib and a LaTeX installation are sufficient for the following
commands. The shift chart uses [the archived results](reports/novel_views.json).
The regional table and fixed-track SSIM and LPIPS use
[`diagnostics.json`](reports/diagnostics.json), `reports/fixed_tracks_*.json`
and [the baseline results](reports/benchmark_results.json).

```bash
python scripts/report_tables.py
python scripts/plot_per_scene_psnr.py
python scripts/plot_shift_fid.py
python tests/test_report_tables.py
(cd reports/latex && pdflatex -interaction=nonstopmode -halt-on-error report-review.tex && pdflatex -interaction=nonstopmode -halt-on-error report-review.tex)
```

To verify the regional and distance breakdowns against the committed per-view
files in `reports/`, run this from the repository root.

```bash
PYTHONPATH=scripts python -c "import json; from aggregate_results import ROOT, diagnostics; p = ROOT / 'reports'; assert diagnostics(p) == json.loads((p / 'diagnostics.json').read_text())"
```

To rebuild the numerical summaries from the original per-scene JSON, use
the completed evaluation outputs or unpack the separate `AI206-metrics.zip`
in a clean checkout. This step needs no GPU or images.

```bash
python scripts/aggregate_results.py --recovered --diagnostics
python scripts/report_tables.py --summaries outputs/summaries
```

The first command writes `three_method_comparison.json`,
`splatad_benchmark_recovered_summary.json` and `diagnostics.json` under
`outputs/summaries/`. The second rebuilds the split, RGB, LiDAR, paired
bootstrap and region tables. All quality scores use eight scenes. SplatAD
training time averages the seven successful standard runs, excluding the
instrumented repeat. The published comparison uses Tables 1 and 3 and
Figure 1 of [Yan et al., ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/09243.pdf).

With the original renders, run `python scripts/report_figures.py` after editing
to rebuild the two RGB comparisons, vehicle edit and LiDAR figure using
Matplotlib, NumPy and Pillow. The preceding failure-analysis commands produce
the vehicle, sky and signal crops. Recompile the PDF after regenerating assets.

## Scene 181 evaluation without training

The separate `StreetGS-181.zip` contains the 30,000-update StreetGS checkpoint,
40 predicted FRONT images, checksums and the [Waymo terms](https://waymo.com/open/terms/).
Read its notice first. For noncommercial evaluation, prepare the data and
geometry above with your own authorized Waymo access. Unpack into that checkout
before training. Use an empty results directory to avoid mixing experiments.
In a StreetGS GPU allocation, regenerate the views and references and score them.

```bash
sha256sum -c SHA256SUMS
# Upstream checks this directory even when loading an explicit iteration.
mkdir -p outputs/checkpoints/waymo_val_181/point_cloud
export PYTHONPATH="$PWD/third_party/street_gaussians:$PYTHONPATH"
opts=(--config "$PWD/third_party/street_gaussians/configs/experiments_waymo/waymo_val_181.yaml"
      source_path "$PWD/data/processed/waymo/validation/181"
      model_path "$PWD/outputs/checkpoints/waymo_val_181" gpus '[-1]' mode evaluate)
python third_party/street_gaussians/render.py "${opts[@]}" loaded_iter 30000 eval.skip_train True
python third_party/street_gaussians/metrics.py "${opts[@]}"
```

## Results and files

| Location | Contents |
| --- | --- |
| `configs/` | Experiment settings and dependency pins |
| `data/splits/` | Exact train/test frame IDs |
| `models/` | Sensor adapters, editing code, and metric helpers |
| `scripts/` | Data preparation, training, rendering, and evaluation |
| `patches/` | Changes applied to upstream code |
| `third_party/` | Pinned upstream source and original licenses |
| `outputs/checkpoints/` | Trained models and prepared geometry |
| `outputs/renders/` | RGB images, LiDAR clouds, and editing videos |
| `outputs/metrics/` | Per-scene evaluation results and generated summaries |
| `outputs/logs/` | Execution logs and stage status files |
| `reports/` | Archived metrics, protocols, analysis, and selected figures |

Datasets, checkpoints, and generated outputs are excluded from Git. Archived
results are available in the [three-method comparison](reports/three_method_comparison.md),
[StreetGS/EmerNeRF metrics](reports/nerf_benchmark_summary.json), and
[SplatAD RGB/LiDAR metrics](reports/splatad_benchmark_recovered_summary.json).

## Code attribution

StreetGS, StreetCrafter, EmerNeRF, neurad-studio/SplatAD, and GroundingDINO are reused as pinned
Git submodules. Model architectures, training losses, and native renderers come
from these projects and retain their original licenses.

| Project work | Files |
| --- | --- |
| Downloads, splits, conversion | `scripts/download_benchmark.py`, `data/splits/`, `scripts/preprocess_benchmark.sbatch`, `scripts/colmap` |
| StreetGS training, timing and held-out initialization | `scripts/launch_benchmark.sh`, `scripts/train_benchmark.sbatch`, `scripts/time_streetgs_181.py`, `patches/streetgs-heldout-init.patch` |
| Novel-view preparation and paired training | `scripts/prepare_streetcrafter.py`, `scripts/train_streetcrafter.sbatch`, `configs/streetcrafter*.yaml`, `patches/streetcrafter-rtx8000.patch` |
| EmerNeRF inputs and evaluation | `scripts/nerf_scene.py`, `scripts/prepare_emernerf_181.py`, `scripts/evaluate_emernerf_181.py`, `scripts/run_emernerf.sbatch`, `scripts/launch_emernerf_benchmark.sh`, `patches/emernerf-matched-comparison.patch` |
| SplatAD geometry, sensors and point-cloud metrics | `models/splatad_{data,geometry,metrics}.py`, `scripts/{prepare,train,evaluate}_splatad_181.py`, `scripts/validate_splatad_data.py`, `scripts/run_splatad.sbatch`, `scripts/launch_splatad_benchmark.sh`, `patches/splatad-waymo-sensor.patch` |
| Object translation and upstream removal controls | `models/object_editing.py`, `configs/editing_waymo_181.yaml`, `scripts/render_edits.py`, `scripts/render_edits.sbatch` |
| Scoring and analysis | `scripts/compare_{nerf,splatad}_metrics.py`, `scripts/region_psnr.py`, `scripts/failure_analysis.py`, `scripts/probe_sky.py`, `scripts/aggregate_results.py` |
| Report generation | `scripts/report_tables.py`, `scripts/plot_per_scene_psnr.py`, `scripts/report_figures.py`, `reports/latex/` |

Preprocessing reuses GroundingDINO Swin-B, SAM ViT-H and BERT base uncased
([checkpoint manifest](data/preprocessing_models.json)), the authors' tracking
predictions and COLMAP. LPIPS uses pretrained AlexNet features. The scene
reconstruction checkpoints were trained for this study. Editing reuses our
scene 181 StreetGS checkpoint, and the sky probe uses our scene 026 checkpoint.

Waymo Open Dataset: An autonomous driving dataset. Waymo LLC, 2019-2025.
[Dataset and access](https://www.waymo.com/open).
