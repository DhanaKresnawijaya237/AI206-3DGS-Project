"""Validate actual SplatAD parser outputs before consuming a training allocation."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.splatad_data import Waymo181Config
from nerf_scene import SCENES, scene_split

assert torch.cuda.get_device_name(0) == 'NVIDIA L40'
arguments = argparse.ArgumentParser(description=__doc__)
arguments.add_argument('--scene', choices=SCENES, default='181')
scene = arguments.parse_args().scene
split = scene_split(scene)
parser = Waymo181Config(data=ROOT / f'data/processed/splatad/{scene}', sequence=scene).setup()
train = parser.get_dataparser_outputs(split='train')
test = parser.get_dataparser_outputs(split='val')
for output, key in [(train, 'train_frames'), (test, 'test_frames')]:
    expected = split[key]
    assert output.cameras.metadata['frame_ids'].flatten().tolist() == expected
    assert output.metadata['lidars'].metadata['frame_ids'].flatten().tolist() == expected
    assert len(output.image_filenames) == len(output.metadata['point_clouds']) == len(expected)
    for points in output.metadata['point_clouds']:
        distance = points[:, :3].norm(dim=-1)
        assert torch.isfinite(points).all() and (distance < 1000).any() and (distance > 1000).any()
        assert points[:, 3].min() >= 0 and points[:, 3].max() <= 1
        assert points[:, 4].abs().max() <= .05001
    assert torch.isfinite(output.cameras.camera_to_worlds).all()
    assert torch.isfinite(output.metadata['lidars'].lidar_to_worlds).all()
np.testing.assert_allclose(train.dataparser_transform, test.dataparser_transform, atol=1e-6)
result = dict(scene=scene, train_frames=split['train_frames'], test_frames=split['test_frames'],
              camera='FRONT', lidar='TOP first return', missing_beams=True, per_beam_motion_compensation=True,
              geometry_test='tests/validate_splatad_geometry.py', gpu=torch.cuda.get_device_name(0),
              actors=len(train.metadata['trajectories']), verified=True)
logs = ROOT / 'outputs/logs/splatad'
if scene != '181':
    logs /= scene
logs.mkdir(parents=True, exist_ok=True)
out = logs / 'data-validation.json'
out.write_text(json.dumps(result, indent=2) + '\n')
print(f'PASS: exact {len(split["train_frames"])}/{len(split["test_frames"])} camera and LiDAR split; finite calibrated geometry, intensity, missing rays and scan timing', flush=True)
