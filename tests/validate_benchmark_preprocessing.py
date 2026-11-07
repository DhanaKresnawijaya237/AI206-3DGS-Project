"""Validate generated benchmark data against raw frames and upstream scene configs."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from simple_waymo_open_dataset_reader import WaymoDataFileReader


def validate(scene):
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / 'data/benchmark_waymo_sources.json').read_text())
    entry = next(item for item in manifest['files'] if item['scene'] == scene)
    raw = WaymoDataFileReader(str(root / 'data/raw/waymo/validation' / entry['filename']))
    count = len(raw.get_record_table())
    raw.file.close()
    data = root / 'data/processed/waymo/validation' / scene
    expected = {f'{frame:06d}_{cam}' for frame in range(count) for cam in range(5)}
    for folder, suffix in [('images', '.png'), ('dynamic_mask', '.png'),
                           ('sky_mask', '.png'), ('lidar_depth', '.npy')]:
        actual = {p.stem for p in (data / folder).glob('*' + suffix)}
        assert actual == expected, (scene, folder, len(actual), len(expected))
        assert all(p.stat().st_size > 0 for p in (data / folder).glob('*' + suffix))
    for cam in range(5):
        intrinsic = np.loadtxt(data / 'intrinsics' / f'{cam}.txt')
        extrinsic = np.loadtxt(data / 'extrinsics' / f'{cam}.txt')
        assert intrinsic.size == 9 and extrinsic.shape == (4, 4)
        assert np.isfinite(intrinsic).all() and np.isfinite(extrinsic).all()
    timestamps = json.loads((data / 'timestamps.json').read_text())
    assert len(timestamps['FRAME']) == count
    poses = list((data / 'ego_pose').glob('*.txt'))
    assert len(poses) == count * 6
    tracks = data / 'track'
    for name in ['track_info_castrack.txt', 'track_camera_vis_castrack.json',
                 'track_ids_castrack.json', 'track_info.txt']:
        assert (tracks / name).stat().st_size > 0, name
    rows = (tracks / 'track_info_castrack.txt').read_text().splitlines()[1:]
    assert rows and all(0 <= int(row.split()[0]) < count for row in rows)
    assert json.loads((tracks / 'track_camera_vis_castrack.json').read_text())
    start, end = entry['selected_frames_inclusive']
    samples = sorted({0, start, (start + end) // 2, end, count - 1})
    for frame in samples:
        for cam in range(5):
            stem = f'{frame:06d}_{cam}'
            image = cv2.imread(str(data / 'images' / (stem + '.png')))
            assert image is not None
            for folder in ['dynamic_mask', 'sky_mask']:
                mask = cv2.imread(str(data / folder / (stem + '.png')), 0)
                assert mask is not None and mask.shape == image.shape[:2]
                assert np.isin(mask, [0, 255]).all(), (folder, stem)
            depth = np.load(data / 'lidar_depth' / (stem + '.npy'), allow_pickle=True).item()
            assert depth['mask'].shape == image.shape[:2]
            assert depth['mask'].dtype == np.bool_
            assert depth['mask'].sum() == len(depth['value'])
            assert np.isfinite(depth['value']).all() and (depth['value'] > 0).all()
    with np.load(data / 'pointcloud.npz', allow_pickle=True) as archive:
        points = archive['pointcloud'].item()
        projections = archive['camera_projection'].item()
        assert set(points) == set(projections) == set(range(count))
        for frame in samples:
            assert points[frame].ndim == 2 and points[frame].shape[1] == 3
            assert np.isfinite(points[frame]).all()
            assert len(points[frame]) == len(projections[frame]) > 0
    geometry = root / 'outputs/checkpoints' / f'waymo_val_{scene}'
    for name in ['cameras.bin', 'images.bin', 'points3D.bin']:
        assert (geometry / 'colmap/triangulated/sparse/model' / name).stat().st_size > 8
    assert (geometry / 'input_ply/points3D_bkgd.ply').stat().st_size > 0
    result = dict(scene=scene, frames=count, images=count * 5,
                  selected_frames_inclusive=[start, end], verified=True)
    destination = root / 'outputs/logs/benchmark-preprocessing' / f'{scene}.validation.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', required=True,
                        choices=['006', '026', '090', '105', '108', '134', '150', '181'])
    validate(parser.parse_args().scene)
