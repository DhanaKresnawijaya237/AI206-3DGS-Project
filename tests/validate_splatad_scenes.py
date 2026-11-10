"""Exercise real sensor builders and split selection, including nonzero frame offsets."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.splatad_data import Waymo181Config
from scripts.nerf_scene import SCENES, scene_split

with TemporaryDirectory() as folder:
    for scene in SCENES:
        split = scene_split(scene)
        first, last = split['selected_frames_inclusive']
        frames = [dict(frame=i, intrinsics=[1000., 1000., 800., 533.], camera_pose=np.eye(4).tolist(),
                       lidar_pose=np.eye(4).tolist(), camera_time=(i - first) / 10., lidar_time=(i - first) / 10.,
                       rs_direction=4, rolling_shutter=.04) for i in range(first, last + 1)]
        metadata = dict(scene=scene, split=split, frames=frames, actors=[])
        path = Path(folder) / 'metadata.json'
        path.write_text(json.dumps(metadata))
        parser = Waymo181Config(data=Path(folder), sequence=scene).setup()
        cameras, images = parser._get_cameras()
        lidars, clouds = parser._get_lidars()
        assert len(images) == len(clouds) == last - first + 1
        assert images[0].name == f'{first:06d}.png' and clouds[-1].name == f'{last:06d}.npz'
        for sensors in [cameras, lidars]:
            train, test = parser._get_train_eval_indices(sensors)
            actual = sensors.metadata['frame_ids'].flatten()
            assert actual[train].tolist() == split['train_frames']
            assert actual[test].tolist() == split['test_frames']
        print(f'PASS: {scene}, range {first}..{last}, camera and LiDAR train/test {len(train)}/{len(test)}')
    try:
        Waymo181Config(data=Path(folder), sequence='006').setup().recording
    except AssertionError:
        pass
    else:
        raise AssertionError('Mismatched scene metadata was accepted')
