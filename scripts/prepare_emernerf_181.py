"""Adapt verified StreetGS inputs to EmerNeRF without changing their geometry."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from simple_waymo_open_dataset_reader import WaymoDataFileReader, utils
from nerf_scene import SCENES, scene_split

ROOT = Path(__file__).resolve().parents[1]


def link(source, target):
    assert source.is_file(), source
    if target.is_symlink():
        assert target.resolve() == source.resolve(), target
    else:
        assert not target.exists(), target
        target.symlink_to(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', choices=SCENES, default='181')
    scene = parser.parse_args().scene
    split = scene_split(scene)
    first, last = split['selected_frames_inclusive']
    source = ROOT / f'data/processed/waymo/validation/{scene}'
    destination = ROOT / f'data/processed/emernerf/{scene}'
    for folder in ['images', 'sky_masks', 'dynamic_masks', 'ego_pose', 'camera_ego_pose', 'intrinsics', 'extrinsics', 'lidar']:
        (destination / folder).mkdir(parents=True, exist_ok=True)
    for frame in range(first, last + 1):
        for old, new in [('images', 'images'), ('sky_mask', 'sky_masks'), ('dynamic_mask', 'dynamic_masks')]:
            suffix = 'jpg' if old == 'images' else 'png'
            link(source / old / f'{frame:06d}_0.png', destination / new / f'{frame:03d}_0.{suffix}')
        link(source / 'ego_pose' / f'{frame:06d}.txt', destination / 'ego_pose' / f'{frame:03d}.txt')
        link(source / 'ego_pose' / f'{frame:06d}_0.txt', destination / 'camera_ego_pose' / f'{frame:03d}_0.txt')
    link(source / 'intrinsics/0.txt', destination / 'intrinsics/0.txt')
    opencv_to_waymo = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
    street_extrinsic = np.loadtxt(source / 'extrinsics/0.txt')
    raw_extrinsic = street_extrinsic @ np.linalg.inv(opencv_to_waymo)
    np.savetxt(destination / 'extrinsics/0.txt', raw_extrinsic)
    np.testing.assert_allclose(raw_extrinsic @ opencv_to_waymo, street_extrinsic, atol=1e-12)
    manifest = json.loads((ROOT / 'data/benchmark_waymo_sources.json').read_text())
    entry = next(e for e in manifest['files'] if e['scene'] == scene)
    raw = WaymoDataFileReader(str(ROOT / 'data/raw/waymo/validation' / entry['filename']))
    with np.load(source / 'pointcloud.npz', allow_pickle=True) as archive:
        existing_points = archive['pointcloud'].item()
    converted = 0
    for frame_id, frame in enumerate(raw):
        if frame_id < first:
            continue
        if frame_id > last:
            break
        assert frame.context.name == entry['filename'][len('segment-'):-len('_with_camera_labels.tfrecord')]
        rows, points = [], []
        for laser_id in range(1, 6):
            laser = utils.get(frame.lasers, laser_id)
            calibration = utils.get(frame.context.laser_calibrations, laser_id)
            ri, projection, pose = utils.parse_range_image_and_camera_projection(laser)
            xyz, attributes = utils.project_to_pointcloud(frame, ri, projection, pose, calibration)
            row = np.zeros((len(xyz), 14), dtype=np.float32)
            row[:, :3] = np.array(calibration.extrinsic.transform).reshape(4, 4)[:3, 3]
            row[:, 3:6] = xyz
            # Unavailable flow/ground labels are sentinels, never training targets.
            row[:, 9:11] = -1
            row[:, 11:13] = attributes[:, 1:3]
            row[:, 13] = laser_id - 1
            rows.append(row)
            points.append(xyz)
        np.testing.assert_allclose(np.concatenate(points), existing_points[frame_id], rtol=0, atol=1e-6)
        rows = np.concatenate(rows)
        assert np.isfinite(rows).all()
        rows.tofile(destination / 'lidar' / f'{frame_id:03d}.bin')
        converted += 1
        if frame_id % 20 == 0:
            print(f'Validated and converted frame {frame_id}/{last}, {len(rows)} rays', flush=True)
    raw.file.close()
    assert converted == last - first + 1
    # Match the exact PIL resizing and decoded colors used by StreetGS.
    for frame in split['test_frames']:
        previous = ROOT / f'outputs/checkpoints/waymo_val_{scene}/test/ours_30000/{frame:06d}_0_gt.png'
        actual = np.array(Image.open(destination / 'images' / f'{frame:03d}_0.jpg').resize((1600, 1066), Image.Resampling.BILINEAR))
        np.testing.assert_array_equal(actual, np.array(Image.open(previous)))
    result = dict(scene=scene, frames=converted, cameras=[0], resolution=[1600, 1066],
                  train_frames=split['train_frames'], test_frames=split['test_frames'],
                  rgb_exact_match=True, lidar_xyz_exact_match=True,
                  camera_time_poses=True, raw_sequence=entry['filename'],
                  lidar_geometry='Same simple-Waymo-reader first-return geometry as StreetGS; static calibrated ray origins',
                  unavailable_labels='Flow and ground labels are not supplied or evaluated')
    (destination / 'source.json').write_text(json.dumps(result, indent=2) + '\n')
    print('COMPLETE: matched images, calibration, camera-time poses, masks and LiDAR positions', flush=True)


if __name__ == '__main__':
    main()
