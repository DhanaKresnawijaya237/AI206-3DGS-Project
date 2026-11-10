# Scene 090 numerical failure investigation

The evidence points to a training numerical failure. No preprocessing defect
has been found in the checks below. The first operation that produced a bad
value is still unknown; the final checkpoint alone cannot establish it.

## Input checks

Read-only audit job 97153 checked all 103 cached scans. Coordinates, ranges,
intensities, per-point times, calibration and inclinations were finite.
Return masks matched positive raw ranges, intensities were within [0, 1],
and per-point offsets were within 50 ms. Camera/LiDAR poses were finite with
orthonormal rotations. Camera times, intrinsics and readout times were finite.
All five dynamic actor trajectories had finite poses, positive dimensions and
strictly increasing timestamps.

An independent check used the installed official `waymo_open_dataset` SDK
in the `InvRGBL` environment, rather than our projection helper. It decoded
the original TFRecord for frames 0, 4, 50 and 102 and projected all 169,600
beams per frame with calibrated inclinations, sensor extrinsics and per-beam
motion compensation. Cached returned coordinates agreed within 0.00000417 m;
all coordinates, including the synthetic 2,000 m missing rays, agreed within
0.00008713 m. Raw ranges and return masks matched exactly. Time offsets agreed
within 1e-8 s.

This independently validates sampled LiDAR geometry, not every aspect of the
adapter or every frame. Existing held-out RGB pixel and split checks also passed.

## Training evidence

The last finite logged total loss was 0.02101 at step 23,400. The first logged
NaN was at step 23,450; the original loss logging interval was 50 steps.
The exact failing update is not recorded. NaNs persisted through the end.

The original final checkpoint contains nonfinite learned parameters:

- Gaussian opacity values: 2,354,502 of 5,000,000.
- Gaussian scale components: 7,063,506 of 15,000,000.
- Gaussian feature, position and quaternion parameters were also affected.
- All 2,560 LiDAR decoder weights were nonfinite.
- All learned actor position and rotation components were nonfinite.
- Linear velocity adjustments, one timing adjustment and one sensor's
  appearance embedding were also affected.

Corresponding optimizer moment tensors were nonfinite too. This is evidence
of corruption during training, not only a problem in the evaluation metric.

At held-out frame 4, all 327,680 ray-drop logits were NaN. The return selector
therefore produced no predicted points even though the 152,459 target points
were finite. The metric correctly rejected that invalid reconstruction.

The pinned native trainer sums losses, runs backward and applies optimizer
updates without an explicit finite-loss check. Its native SplatAD config has
`mixed_precision=False`, so its disabled GradScaler does not protect updates
by skipping nonfinite gradients. The LiDAR MLP still uses tiny-cuda-nn's native
implementation. These facts explain why training could continue after a
numerical failure; they do not identify what first caused the failure.

No evidence currently isolates the first fault to the decoder, CUDA rendering
backward, optimizer or MCMC refinement. Changing learning rates, blaming FP16,
or changing preprocessing would be premature.

## Diagnostic repeat

Job 97155 repeats scene 090 separately with the same seed, inputs, model,
losses, optimizer settings and iteration budget. Only diagnostic checks and
checkpoint retention change. It checks losses, gradients, parameters after
optimizer updates and parameters after MCMC relocation/addition/noise.
PyTorch anomaly detection is enabled from step 22,000 to obtain a backward
stack if the failure recurs. It stops on the first detected nonfinite value.
CUDA nondeterminism means the original failure need not recur at the same step.

The run was observed RUNNING on an L40 and had reached step 300.
It is submitted through remote tmux `ai206-splatad-recovery` and Slurm, so
it survives a laptop disconnect. Original benchmark outputs are preserved.
Scenes 108 and 150 continue independently in job 97150.

Server evidence paths, relative to the project root:

- `outputs/logs/splatad-benchmark/recovery/090_checkpoint_audit.json`
- `outputs/logs/splatad-benchmark/recovery/090_sdk_check.json`
- `outputs/logs/splatad-benchmark/recovery/trace-97155.log`
- `outputs/logs/splatad-benchmark/recovery/090_first_failure.json`, if detected
- `outputs/renders/splatad_090/full/000004_lidar_failure.npz`
- `outputs/checkpoints/splatad_waymo090/splatad/diagnostic-first-failure/`

The read-only audits and trace scripts are preserved under `outputs/` on the
server. At launch, the diagnostic repeat was kept separate from benchmark
results pending successful evaluation.

## Completion update, November 11

Diagnostic training job 97155 completed all 30,000 updates without triggering
the nonfinite checks. Its logged total, depth, intensity and ray-drop losses
remained finite. The original failure was not reproduced, so its first failing
operation is still unknown.

Separate evaluation job 97181 completed successfully. All 25 held-out camera
and LiDAR pairs produced finite metrics and valid nonempty point clouds.
Scene 150 also finished training and evaluation in job 97150, which completed
with exit code 0. All eight scenes now have evaluated results, covering 223
held-out camera/LiDAR pairs.

The [recovered summary](splatad_benchmark_recovered_summary.json) explicitly uses
the diagnostic repeat for 090 and the seven original successful full runs.
The original failed checkpoint is preserved and is not assigned a numeric score.
No eight-scene training-time average is reported because the diagnostic checks
add overhead. This recovery is not a repeated-seed experiment or eight
successful initial attempts. The instrumented repeat's successful training and
evaluation support a training instability interpretation; they do not prove
that every possible preprocessing issue is absent.
