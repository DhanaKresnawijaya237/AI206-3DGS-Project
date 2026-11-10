# AI206 - 3DGS Project

Course project for dynamic driving-scene reconstruction with Street Gaussians
(Street-GS). Upstream source is pinned as a Git submodule, with project configs,
a fixed held-out split and a Slurm training/evaluation pipeline.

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
It is pinned at commit `c343613afadcb0006b1dfd1ffa8597132f662d26`
under `third_party/street_gaussians/`, with its original license. Initialize it
after cloning with `git submodule update --init --recursive`.
The baseline launcher applies `patches/streetgs-heldout-init.patch` to exclude
held-out RGB frames from LiDAR point-cloud coloring during initialization.
This produces an expected local modification inside the submodule.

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

Build and validate native CUDA extensions inside a compute-node allocation:

```bash
srun --account=gpulab02 --partition=rtx2080ti --qos=rtx2080ti \
  --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:30:00 --pty bash
cd ~/projects/AI206-3DGS-Project
conda activate ai206-streetgs
export CUDA_HOME="$HOME/cuda-11.7"
export PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS=4
pip install ninja
pip install --no-build-isolation --no-deps \
  ./third_party/street_gaussians/submodules/diff-gaussian-rasterization \
  ./third_party/street_gaussians/submodules/simple-knn
python tests/validate_cuda.py
```

The validation checks GPU matrix multiplication, nearest-neighbor distances,
Gaussian rasterization and gradients, and nvdiffrast texture sampling and
gradients. Its first nvdiffrast call compiles the CUDA plugin. It does not load
data or train a model.

Validated on 2026-11-06 on `gpu027`, using an RTX 2080 Ti, NVIDIA driver
570.133.20, PyTorch 1.13.1+cu117 and CUDA toolkit 11.7. Both native extensions
built successfully. All checks in `tests/validate_cuda.py`, both upstream
rasterizer smoke tests and `pip check` passed. Logs are in
`outputs/logs/build-cuda.log` and `outputs/logs/validate-cuda.log` on haoqi.

The full scene pipeline uses `titanrtx01` and a TITAN RTX. Open3D cannot load on
the RTX 2080 Ti virtual machines because those VMs hide required CPU instruction
features. Open3D imports and all CUDA validation checks passed on `titanrtx01`.
COLMAP 3.8 is reused from the existing `gaussian_grouping` environment through
`scripts/colmap`, which selects CPU feature extraction and matching.

The remote clone was transferred through a Git bundle because that account has
no authentication for the private GitHub repository. Its `origin` points to
GitHub, but direct fetch/push still requires remote GitHub authentication.

The [upstream sample-data folder](https://drive.google.com/drive/folders/1ghpE_kBwqXiWgiSWAajByjPsmj1y0l1H)
provides `002.zip` and `031.zip`. The user downloaded both, and they were
transferred to haoqi and extracted into `data/processed/waymo/` on 2026-11-07.
Both archives passed local/remote SHA256 verification and extraction CRC checks.
Each scene has 199 frames from five cameras, plus LiDAR points, tracks, camera
calibration, poses, sky masks and depth maps. File hashes and source links are
in `data/prepared_waymo_sources.json`. Original local ZIPs are retained and
ignored by Git. GroundingDINO and SAM preprocessing are not needed for these
prepared scenes. COLMAP geometry is prepared when the baseline first loads.

An alternative download route is a public, community-hosted
[Waymo 1.4.2 mirror](https://huggingface.co/datasets/huangyuan123/waymo_open_dataset_v_1_4_2).
It contains raw TFRecords for the exact sequences behind demos `002` and `031`,
as identified by upstream's `script/waymo/waymo_splits/demo.txt` and
`segment_list_train.txt`. File paths, sizes and published SHA256 hashes are
recorded in `data/waymo_sources.json`. Local downloads go under
`data/raw/waymo/training/`, then transfer to the same relative path on haoqi.
These files still require preprocessing; they do not include the prepared
demo masks, depth maps or point-cloud initialization.

The raw TFRecords were used as a fallback on 2026-11-06. After the prepared
archives and their required contents were verified, the two redundant raw
TFRecords were deleted on both Windows and haoqi on 2026-11-07. The raw source
manifest remains available for provenance.

## Paper benchmark downloads

The eight benchmark scenes are validation indices `006`, `026`, `090`, `105`,
`108`, `134`, `150` and `181`, as listed in the upstream experiment configs.
They are separate from demos `002` and `031`.
`data/benchmark_waymo_sources.json` records their exact sequence names, selected
frame ranges, source revision, byte sizes and published SHA256 hashes from the
public Waymo 1.4.2 validation mirror. The eight raw files total 7,808,593,998
bytes. Their prepared images, masks and geometry were generated and validated
by the preprocessing job described below.
All eight downloads and transfers completed on 2026-11-07. Local and server
SHA256 checks passed, along with sequence identity and frame-range validation.

To download locally and transfer to haoqi, run from this repository on Windows:

```powershell
python -u scripts/download_benchmark.py
```

Run one downloader instance at a time. It downloads two different sequences in
parallel, resumes incomplete files, verifies each hash, then transfers each
verified file to `data/raw/waymo/validation/` on haoqi. It checks the transferred
hash, first-frame sequence identity and coverage of the configured frame range
using StreetGS's reader. Files are retained locally under the same relative
path. Progress is saved in `outputs/logs/benchmark-download.status.json`.

The authors' separate [tracking predictions](https://drive.google.com/file/d/1bMDOMtZdyP3m8qY1Phb5Sr6Po-QWFIWk/view)
were downloaded manually and transferred to
`data/raw/waymo/tracking/result.json` on haoqi. The 395,642,770-byte file has
SHA256 `8f524aa615f933a576a1f43737b10ccc4fcd2027f4bed868ff4411700bfb343b`.
Local and server hashes match. Server validation confirmed predictions for all
eight benchmark sequences and every selected frame.
No preprocessing or benchmark training is started by the downloader.

## Benchmark preprocessing

`scripts/preprocess_benchmark.sbatch` follows the upstream validation-scene
pipeline: the original converter with `val_dynamic.txt`, `segment_list_val.txt`
and the authors' tracking predictions, then LiDAR depth and GroundingDINO
Swin-B/SAM ViT-H sky masks with the upstream default thresholds. All frames and
five cameras are converted. It also prepares COLMAP geometry and initial point
clouds through the upstream data parser, using each experiment config's frame
range, front camera and every-fourth-frame holdout. It runs no optimization.

The job uses an NVIDIA L40 with 48 GB VRAM on `l40gpu001`, eight CPU cores and
64 GB RAM. The 48 GB RTX 8000 node failed Slurm's hostname lookup. Model source
revisions and verified checkpoint hashes are in `data/preprocessing_models.json`.
The existing SAM checkpoint and cached BERT model are reused; GroundingDINO is
pinned as a second Git submodule and built for CUDA 11.7 with forward-compatible
PTX for the L40. Additional Python dependencies are pinned in
`configs/requirements-preprocessing.txt`. The existing held-out initialization
patch is retained. COLMAP feature extraction and matching use the CPU wrapper.

Launch from the repository root on haoqi:

```bash
sbatch scripts/preprocess_benchmark.sbatch
cat outputs/logs/benchmark-preprocessing/status
```

Job `96954` completed successfully on 2026-11-08 at 00:48:10 after 3h 46m 17s.
All eight scenes passed validation, covering 7,875 camera images. Processed data
occupies about 48 GB on haoqi. The completion summary is saved locally and on
haoqi as `outputs/metrics/benchmark_preprocessing.json`. No training was run.
Stage markers and per-scene logs are
under `outputs/logs/benchmark-preprocessing/`; the Slurm log is
`outputs/logs/streetgs-preprocess-96954.log`. Outputs go under
`data/processed/waymo/validation/{scene}` and geometry under
`outputs/checkpoints/waymo_val_{scene}`. The validator checks camera/frame
coverage, calibration, predicted tracks, sampled masks/depth/point clouds, and
geometry before marking a scene complete. Completed conversion/depth/mask
stages can be resumed by submitting the same script after a failure. Run only
one instance at a time. Raw inputs are retained until preprocessing is verified.

## Benchmark training

`scripts/launch_benchmark.sh` runs a separate 100-iteration pilot with held-out
rendering and metrics. After it passes, two Slurm jobs process all eight scenes
on separate 48 GB L40 GPUs. Each job trains four scenes in sequence, fitting
the account's two-job/two-GPU limit. Each full run uses its original upstream
experiment config, with project data/output paths and Slurm's GPU assignment.
The selected frames, front camera, tracker predictions, every-fourth-frame
holdout and 30,000-iteration optimization settings are preserved.

The pilot writes to `outputs/checkpoints/benchmark_pilot_006` and reuses the
prepared geometry through symlinks. Full runs start independently at iteration
zero. Checkpoints at 7,000, 15,000 and 30,000 allow a failed full run to resume;
rerunning the controller skips completed scenes. Exact frame splits are
versioned in `data/splits/waymo_val_*.json` and checked before each run. The
existing held-out initialization patch remains applied. CUDA forward/backward
checks run before the pilot, rebuilding the extensions for L40 compatibility
only if the installed kernels do not support it.

Launch once from the repository root on haoqi, inside tmux:

```bash
tmux new -s ai206-benchmark
bash scripts/launch_benchmark.sh
# Detach with Ctrl-b, then d. Reattach after reconnecting:
tmux attach -t ai206-benchmark
```

The remote tmux controller and Slurm jobs continue when the laptop is off.
The current controller started on 2026-11-08 in session `ai206-benchmark`.
Pilot job `96979` passed its 100 iterations, 21 held-out renders and metric
checks. The CUDA extensions were rebuilt and passed forward/backward tests on
the L40. Full jobs `96981` and `96980` started at iteration zero, processing
scenes `006,090,108,150` and `026,105,134,181` respectively.
Both full jobs completed with exit code zero on 2026-11-08; the last finished
at 04:24:22, after 3h 9m 37s of parallel full-run processing. All eight final
checkpoints and 223 held-out render/ground-truth pairs were verified, along
with the per-view metric counts. The unweighted scene means are PSNR 34.7935,
SSIM 0.93894, LPIPS 0.07743 and 51.61 rendering FPS on L40 hardware.
`reports/benchmark_results.json` archives the per-scene results, aggregation,
job completion records and verification scope. Visual artifact review remains
outstanding.
Controller, per-scene status files, training logs and TensorBoard events are in
`outputs/logs/benchmark-training/`. Each scene is rendered and evaluated after
training, saving its metrics in `outputs/metrics/waymo_val_{scene}.json` and
held-out views under `outputs/checkpoints/waymo_val_{scene}/test/ours_30000/`.
`outputs/metrics/benchmark_summary.json` is written after all eight pass.
Rendering FPS uses upstream synchronized timing with the first view excluded;
the shared L40 host differs from the paper's hardware. No data is deleted.

## Object-level editing

`scripts/render_edits.py` loads the existing scene `181` checkpoint and edits
the silver SUV `obj_001` at rendering time. It uses upstream's object exclusion
for removal, and adds a translation to that actor's world-space centers after
its optimized pose is composed. Other actors and the background stay in place.
It performs no retraining or inpainting. Original checkpoint files are read only.

`configs/editing_waymo_181.yaml` selects frames 44 through 104 and translations
of 0.5 m and 1 m along the reference ego vehicle's left axis at frame 56. This
direction is converted once to world coordinates and held fixed across the
clip, so offsets do not accumulate or turn with the camera.

From remote tmux, first run the pilot, inspect its three frames, then render
the clip:

```bash
sbatch --wait scripts/render_edits.sbatch pilot
sbatch --wait scripts/render_edits.sbatch clip
```

Results are under `outputs/renders/editing/waymo_181/{pilot,clip}/`: four
full-resolution variants, selected comparison PNGs, a 10 FPS comparison video
for the full clip, and `validation.json`. Checks cover target-only translation,
excluded Gaussian counts, zero-offset restoration, agreement with saved
held-out renders within PNG quantization, and an unchanged checkpoint SHA256.
The edited views have no matching ground truth, so changes are not evaluated
as reconstruction PSNR. Revealed background, residual shadows/reflections and
temporal artifacts must be assessed visually.
Pilot job `97111` and full-clip job `97112` completed successfully. All 61
frames and the 6.1-second video passed the checks. Selected figures and the
video are available locally; full-resolution variant sequences remain on haoqi.
Results and limitations are recorded in `reports/object_editing.md`, with
machine-readable checks in `reports/object_editing_validation.json`.

## NeRF comparison

EmerNeRF is configured for the same Waymo scene 181, front-camera images,
121/40 train/test split, 1600 x 1066 resolution, seed 0 and 30,000 updates as
the completed StreetGS run. The launcher uses one L40, eight CPU cores and
64 GB RAM, with a separate environment and a 100-update pilot before full
training. It runs remotely in tmux session `ai206-emernerf` under Slurm.

The input checks, environment pins, commands, timing protocol and model-specific
differences are recorded in [the comparison protocol](reports/nerf_comparison_protocol.md).
Progress is in `outputs/logs/emernerf/status`; common metrics will be written to
`outputs/metrics/nerf_comparison_181.json` after training and rendering finish.

Scene 181 is complete, with results in `reports/nerf_comparison_181.json`.
The remaining seven scenes run through `bash scripts/launch_emernerf_benchmark.sh`
in remote tmux session `ai206-emernerf-benchmark`. Two L40 allocations process
the scenes sequentially, using the same hyperparameters and each scene's exact
StreetGS frame range and split. Each scene has its own pilot and automatic
evaluation. Status is in `outputs/logs/emernerf/<scene>/status`; the final
eight-scene summary is `outputs/metrics/nerf_benchmark_summary.json`.

## LiDAR rendering extension

SplatAD completed scene 181 with the same 121/40 timestamp split, using the
FRONT camera and TOP LiDAR first return. It trained for 30,000 updates on an
L40 and rendered all 40 held-out RGB views and LiDAR scans. The retained
TFRecord adapter includes per-beam motion compensation, intensity and missing
returns. See [results and limitations](reports/splatad_results.md) and the
[reproduction protocol](reports/splatad_protocol.md).

The remaining seven scenes run in two L40 jobs through remote tmux
`ai206-splatad-benchmark`. The controller is
`bash scripts/launch_splatad_benchmark.sh`; each scene gets conversion,
validation, a pilot, full training and held-out RGB/LiDAR evaluation.
Per-scene status is `outputs/logs/splatad/<scene>/status`, and the eventual
eight-scene averages are `outputs/metrics/splatad_benchmark_summary.json`.

## Baseline experiment

Run from the repository root on haoqi:

```bash
sbatch scripts/run_baseline.sbatch
# Run the other prepared scene:
sbatch --job-name=streetgs-031 scripts/run_baseline.sbatch 031
```

The launcher uses the `titan` partition/QoS on `titanrtx01`, with one GPU, eight
CPU cores and 64 GB RAM. It validates CUDA, prepares COLMAP geometry, runs a
100-iteration pilot, then resumes toward 30,000 iterations, renders held-out
views and computes PSNR, SSIM, LPIPS and rendering FPS. It stops if any stage
fails. CPU COLMAP preparation can be slower than GPU feature matching.

`configs/waymo_002.yaml` selects scene `002`, frames 98 through 198 inclusive,
and the front camera. Every tenth relative frame starting at index 10 is held
out, giving 91 training frames and 10 test frames. The exact absolute frame IDs
are recorded in `data/splits/waymo_002.json`. Held-out images are excluded from
COLMAP feature extraction and initial LiDAR point coloring. The upstream camera
loader resizes these views to 1600 x 1066 pixels. This is a course baseline, not
a claim of reproducing the paper's reported numbers.

Scene `002` completed in job `96942`; its final metric summary is
`outputs/metrics/waymo_002.json`. Scene `031` is submitted as job `96951` using
`configs/waymo_031.yaml`, which preserves its upstream scene-specific model and
optimization settings. It uses frames 0 through 198 and the same front-camera,
every-tenth-frame holdout rule, giving 180 training frames and 19 test frames.
Its split is recorded in `data/splits/waymo_031.json`.

The current run's status is in `outputs/logs/baseline.status`. Stage logs use
the `waymo_002_` or `waymo_031_` prefix; new Slurm logs use the job name and ID.
Models and renders are saved under `outputs/checkpoints/waymo_<scene>/`; metric
summaries are saved as `outputs/metrics/waymo_<scene>.json` after evaluation.
Rendering FPS uses upstream's synchronized per-view timing and excludes the
first view as warm-up. Training elapsed time records the resumed full-run
command and excludes the initial geometry/pilot stage.

As work is added, document the upstream revision, reused code, project changes,
environment setup, data preparation and exact commands for each reported result.
Keep the written report, presentation materials and team contribution statement
under `reports/`.
