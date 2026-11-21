# AI206 - 3DGS Project

Dynamic driving-scene reconstruction with Street Gaussians, an EmerNeRF
comparison, object-level vehicle editing, and joint RGB/LiDAR rendering with
SplatAD.

## Experiments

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
They do not retrain or rerender models. Rendering FPS excludes metric
calculation and image writing; training time excludes data preparation and
separate pilots. The full protocols are in the
[NeRF comparison](reports/nerf_comparison_protocol.md) and
[three-method comparison](reports/three_method_comparison.md).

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

StreetGS, EmerNeRF, neurad-studio/SplatAD, and GroundingDINO are reused as pinned
Git submodules. Model architectures, training losses, and native renderers come
from these projects and retain their original licenses.

Project additions include the Waymo scene adapters and fixed splits, Slurm
pipelines, common metric evaluation, LiDAR metric helpers, and vehicle-editing
code. The tracked patches exclude held-out RGB from StreetGS initialization,
match EmerNeRF inputs to the StreetGS experiment, and enable the Waymo sensor
cases used by SplatAD.
