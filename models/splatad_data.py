"""SplatAD's AD parser interface backed by our retained Waymo TFRecord export."""
import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Type

import numpy as np
import torch
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.cameras.lidars import Lidars, LidarType
from nerfstudio.data.dataparsers.ad_dataparser import ADDataParser, ADDataParserConfig
from scripts.nerf_scene import scene_split


@dataclass
class Waymo181Config(ADDataParserConfig):
    _target: Type = field(default_factory=lambda: Waymo181)
    data: Path = Path('data/processed/splatad/181')
    sequence: str = '181'
    cameras: tuple = ('FRONT',)
    lidars: tuple = ('TOP',)
    annotation_interval: float = .1
    min_lidar_dist: tuple = (1., 1., 1.)
    add_missing_points: bool = True


@dataclass
class Waymo181(ADDataParser):
    config: Waymo181Config

    @cached_property
    def recording(self):
        data = json.loads((self.config.data / 'metadata.json').read_text())
        split = scene_split(self.config.sequence)
        first, last = split['selected_frames_inclusive']
        assert data['scene'] == self.config.sequence and data['split'] == split
        assert [x['frame'] for x in data['frames']] == list(range(first, last + 1))
        return data

    def _get_cameras(self):
        frames = self.recording['frames']
        intrinsic = torch.tensor([x['intrinsics'] for x in frames], dtype=torch.float32)
        directions = {1: 'Vertical', 2: 'Horizontal', 3: 'Vertical_reversed', 4: 'Horizontal_reversed'}
        assert len({x['rs_direction'] for x in frames}) == 1
        cameras = Cameras(
            camera_to_worlds=torch.tensor([x['camera_pose'] for x in frames], dtype=torch.float32)[:, :3, :4],
            fx=intrinsic[:, 0], fy=intrinsic[:, 1], cx=intrinsic[:, 2], cy=intrinsic[:, 3], width=1600, height=1066,
            camera_type=CameraType.PERSPECTIVE, times=torch.tensor([x['camera_time'] for x in frames], dtype=torch.float64),
            metadata={'sensor_idxs': torch.zeros((len(frames), 1), dtype=torch.int32),
                      'frame_ids': torch.tensor([x['frame'] for x in frames])[:, None], 'rs_direction': directions[frames[0]['rs_direction']]})
        return cameras, [self.config.data / f'images/{x["frame"]:06d}.png' for x in frames]

    def _get_lidars(self):
        frames = self.recording['frames']
        lidars = Lidars(
            lidar_to_worlds=torch.tensor([x['lidar_pose'] for x in frames], dtype=torch.float32)[:, :3, :4],
            lidar_type=LidarType.WOD64, times=torch.tensor([x['lidar_time'] for x in frames], dtype=torch.float64),
            metadata={'sensor_idxs': torch.zeros((len(frames), 1), dtype=torch.int32),
                      'frame_ids': torch.tensor([x['frame'] for x in frames])[:, None]},
            horizontal_beam_divergence=2.4e-3, vertical_beam_divergence=1.5e-3, valid_lidar_distance_threshold=1000.)
        return lidars, [self.config.data / f'lidar/{x["frame"]:06d}.npz' for x in frames]

    def _read_lidars(self, lidars, filenames):
        point_clouds = []
        for filename in filenames:
            with np.load(filename) as data:
                points, returning = data['points'], data['returning']
                assert points.shape == (len(returning), 5) and np.isfinite(points).all()
                assert np.all(np.linalg.norm(points[~returning, :3], axis=1) > 1000)
                point_clouds.append(torch.from_numpy(points))
        return point_clouds

    def _get_actor_trajectories(self):
        return [{**actor, 'poses': torch.tensor(actor['poses'], dtype=torch.float32),
                 'timestamps': torch.tensor(actor['timestamps'], dtype=torch.float64),
                 'dims': torch.tensor(actor['dims'], dtype=torch.float32)} for actor in self.recording['actors']]

    def _get_train_eval_indices(self, sensors):
        frames = sensors.metadata['frame_ids'].flatten().tolist()
        split = self.recording['split']
        train = torch.tensor([i for i, frame in enumerate(frames) if frame in split['train_frames']], dtype=torch.long)
        test = torch.tensor([i for i, frame in enumerate(frames) if frame in split['test_frames']], dtype=torch.long)
        assert [frames[i] for i in train] == split['train_frames']
        assert [frames[i] for i in test] == split['test_frames']
        return train, test

    def _add_sensor_velocities(self, cameras, lidars):
        super()._add_sensor_velocities(cameras, lidars)
        cameras.metadata['rolling_shutter_time'] = torch.tensor([x['rolling_shutter'] for x in self.recording['frames']])[:, None]
