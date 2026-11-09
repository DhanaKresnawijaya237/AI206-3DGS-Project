# Object-level editing: scene 181

We edited the separately reconstructed silver SUV `obj_001` using the existing
30,000-iteration StreetGS checkpoint. Frames 44-104 cover 61 camera views. The
four variants are the original scene, vehicle removal, a 0.5 m translation, and
a 1 m translation. All cameras, timestamps and other actors are preserved.

Removal uses the upstream renderer's `exclude_list`. Translation is our small
render-time addition to the target actor's world-space Gaussian centers after
its optimized tracked pose is composed. The fixed direction is the reference
ego vehicle's left axis at frame 56, converted to world coordinates. Offsets
are applied independently for each frame and do not accumulate. There is no
retraining, generative inpainting or checkpoint modification.

## Reproduce

From the repository root on haoqi, in a remote tmux session:

```bash
sbatch --wait scripts/render_edits.sbatch pilot
sbatch --wait scripts/render_edits.sbatch clip
```

The configuration is `configs/editing_waymo_181.yaml`. Source additions are
`scripts/render_edits.py`, `models/object_editing.py`, the Slurm entry point,
and focused tests. StreetGS's model loading, tracking poses, Gaussian models,
rasterization and object-exclusion mechanism are reused from the pinned
`zju3dv/street_gaussians` submodule.

## Validation and outputs

Pilot job `97111` and full-clip job `97112` both completed with exit code zero
on an NVIDIA L40. The full render took 2m 51s. Validation confirmed:

- Three unit tests pass for target-only translation, original tensor
  preservation, zero offset, absent actors and invalid ranges.
- Exactly 17,239 target Gaussians are excluded by removal. Translation preserves
  the scene's Gaussian count.
- Resetting the offset reproduces the original floating-point render within
  an absolute tolerance of 1e-6, for every processed frame.
- Original held-out renders agree with the saved benchmark PNGs to a maximum
  error of about 0.001961 per color channel, within 8-bit PNG quantization.
- The input checkpoint's SHA256 is unchanged after rendering.
- All four variants contain 61 full-resolution PNGs each. The comparison video
  decodes to 61 frames, 2400 x 564 pixels, at 10 FPS, lasting 6.1 seconds.

Detailed records are in `reports/object_editing_validation.json`. Image-change
values in that file are diagnostics confirming an edit happened, not quality
scores against an edited ground truth.

Generated deliverables, available locally and on haoqi, are under
`outputs/renders/editing/waymo_181/clip/`:

- `comparison.mp4`: synchronized original, removed and translated-by-1-m views.
- `comparison_000044.png`, `comparison_000056.png`, `comparison_000100.png`:
  selected full-view figures.
- `detail_000056.png`: the same three variants cropped at original-image
  coordinates `[320,480,920,750]` to make the SUV and displacement easier to see.
- `validation.json`: checkpoint, offsets, frame checks and video validation.

The full-resolution variant directories are retained on haoqi. Generated media
is excluded from Git; this report, configuration, code and validation record
are versioned.

## Visual observations and limitations

The sampled pilot views at frames 44, 56 and 100 show the target entering,
crossing and receding from the front-camera view. At frame 56, removal exposes
road markings and a traffic island previously hidden by the SUV. The 1 m edit
visibly shifts the SUV while retaining its appearance. The vehicle and some
background detail remain soft, as in the original reconstruction.

This is scene recomposition, not a physical relighting or hidden-surface
completion method. Newly exposed regions can be incomplete; shadows and wet-road
reflections can stay attached to their original positions. No edited ground
truth or formal collision/physical-consistency evaluation is available. Visual
review so far is sampled, not an exhaustive temporal-artifact assessment.
