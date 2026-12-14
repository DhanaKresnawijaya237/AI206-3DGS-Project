"""Read-only scene 090 checkpoint, input and event audit."""
import json
from pathlib import Path
import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

torch.set_num_threads(8)
root = Path.cwd()
out = root / 'outputs/logs/splatad-benchmark/recovery'
out.mkdir(parents=True, exist_ok=True)
full = root / 'outputs/checkpoints/splatad_waymo090/splatad/full'
checkpoint = torch.load(full / 'nerfstudio_models/step-000029999.ckpt', map_location='cpu')

def tensor_stats(value):
    value = value.detach()
    finite = torch.isfinite(value)
    good = value[finite]
    return dict(shape=list(value.shape), dtype=str(value.dtype), count=value.numel(),
                nonfinite=int((~finite).sum()), max_abs=float(good.to(torch.float64).abs().max()) if good.numel() else None)

result = dict(step=checkpoint['step'], model={}, optimizers={}, inputs={}, events={})
for name, value in checkpoint['pipeline'].items():
    if isinstance(value, torch.Tensor):
        result['model'][name] = tensor_stats(value)
for group, optimizer in checkpoint['optimizers'].items():
    result['optimizers'][group] = {
        str(index): {name: tensor_stats(value) for name, value in state.items() if isinstance(value, torch.Tensor)}
        for index, state in optimizer['state'].items()}
del checkpoint
metadata = json.loads((root / 'data/processed/splatad/090/metadata.json').read_text())
rows = []
for frame in metadata['frames']:
    for field in ['camera_pose', 'lidar_pose', 'intrinsics', 'camera_time', 'lidar_time', 'rolling_shutter']:
        assert np.isfinite(frame[field]).all(), (frame['frame'], field)
    for field in ['camera_pose', 'lidar_pose']:
        pose = np.array(frame[field])
        np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
        assert abs(np.linalg.det(pose[:3, :3]) - 1) < 1e-6
    with np.load(root / f"data/processed/splatad/090/lidar/{frame['frame']:06d}.npz") as data:
        for name in data.files:
            assert np.isfinite(data[name]).all(), (frame['frame'], name)
        p, returning = data['points'], data['returning']
        assert returning.sum() == frame['returned_points'] and len(p) == frame['beams']
        assert np.array_equal(returning, data['raw_range'].reshape(-1) > 0)
        assert p[:, 3].min() >= 0 and p[:, 3].max() <= 1 and abs(p[:, 4]).max() <= .05001
        rows.append(dict(frame=frame['frame'], returns=int(returning.sum()),
                         min_range=float(data['raw_range'][data['raw_range'] > 0].min()),
                         max_range=float(data['raw_range'].max()),
                         max_return_norm=float(np.linalg.norm(p[returning, :3], axis=-1).max())))
for actor in metadata['actors']:
    for field in ['poses', 'timestamps', 'dims']:
        assert np.isfinite(actor[field]).all(), field
    assert min(actor['dims']) > 0 and np.all(np.diff(actor['timestamps']) > 0)
result['inputs'] = dict(frames=len(rows), all_finite=True, actor_count=len(metadata['actors']), ranges=rows)
events = EventAccumulator(str(full), size_guidance={'scalars': 0}).Reload()
for tag in events.Tags()['scalars']:
    records = events.Scalars(tag)
    bad = [r.step for r in records if not np.isfinite(r.value)]
    result['events'][tag] = dict(first_nonfinite=min(bad) if bad else None,
        around_failure=[dict(step=r.step, value=float(r.value) if np.isfinite(r.value) else str(r.value))
                        for r in records if 23200 <= r.step <= 23500])
(out / '090_checkpoint_audit.json').write_text(json.dumps(result, indent=2) + '\n')
print('NONFINITE MODEL TENSORS', flush=True)
for name, stats in result['model'].items():
    if stats['nonfinite']:
        print(name, stats, flush=True)
print('OPTIMIZER NONFINITE COUNTS', {g: sum(t['nonfinite'] for s in states.values() for t in s.values())
    for g, states in result['optimizers'].items()}, flush=True)
print('INPUTS PASSED', len(rows), 'frames', len(metadata['actors']), 'actors', flush=True)
print('COMPLETE: read-only audit', flush=True)
