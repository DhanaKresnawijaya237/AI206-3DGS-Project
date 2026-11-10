"""Export retained Waymo TFRecord sensor data for a separate SplatAD experiment."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from simple_waymo_open_dataset_reader import WaymoDataFileReader, utils

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.splatad_geometry import range_points
from nerf_scene import SCENES, scene_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', choices=SCENES, default='181')
    scene = parser.parse_args().scene
    split = scene_split(scene)
    first, last = split['selected_frames_inclusive']
    destination = ROOT / f'data/processed/splatad/{scene}'
    (destination / 'lidar').mkdir(parents=True, exist_ok=True)
    (destination / 'images').mkdir(exist_ok=True)
    sources = json.loads((ROOT / 'data/benchmark_waymo_sources.json').read_text())
    entry = next(x for x in sources['files'] if x['scene'] == scene)
    reader = WaymoDataFileReader(str(ROOT / 'data/raw/waymo/validation' / entry['filename']))
    frames, actors = [], {}
    camera_to_nerf = np.array([[0, 0, -1, 0], [-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.]])
    rot_minus_90 = np.eye(4)
    rot_minus_90[:3, :3] = Rotation.from_euler('z', -np.pi / 2).as_matrix()
    base_time = None
    for index, frame in enumerate(reader):
        if index < first:
            continue
        if index > last:
            break
        assert frame.context.name == entry['filename'][8:-len('_with_camera_labels.tfrecord')]
        if base_time is None:
            base_time = frame.timestamp_micros / 1e6
        pose = np.array(frame.pose.transform).reshape(4, 4)
        calibration = utils.get(frame.context.laser_calibrations, 1)
        laser = utils.get(frame.lasers, 1)
        image_range, _, pixel_pose = utils.parse_range_image_and_camera_projection(laser)
        ext = np.array(calibration.extrinsic.transform).reshape(4, 4)
        inclinations = np.array(calibration.beam_inclinations)
        assert len(inclinations) == 64, 'Expected calibrated 64-beam TOP LiDAR'
        points, returning, world = range_points(image_range, inclinations, ext, pixel_pose, pose)
        np.testing.assert_allclose(points[:, :3].astype(float) @ (pose @ ext)[:3, :3].T + (pose @ ext)[:3, 3], world, atol=3e-4)
        np.savez(destination / f'lidar/{index:06d}.npz', points=points, returning=returning,
                 raw_range=image_range[..., 0], inclinations=inclinations, extrinsic=ext)
        image = utils.get(frame.images, 1)
        cam = utils.get(frame.context.camera_calibrations, 1)
        camera_pose = np.array(image.pose.transform).reshape(4, 4)
        camera_time = (image.camera_readout_done_time + image.camera_trigger_time) / 2
        delta = camera_time - image.pose_timestamp
        angular = np.array([image.velocity.w_x, image.velocity.w_y, image.velocity.w_z])
        velocity = np.array([image.velocity.v_x, image.velocity.v_y, image.velocity.v_z])
        camera_pose[:3, :3] = Rotation.from_rotvec(angular * delta).as_matrix() @ camera_pose[:3, :3]
        camera_pose[:3, 3] += delta * velocity
        camera_pose = camera_pose @ np.array(cam.extrinsic.transform).reshape(4, 4) @ camera_to_nerf
        # Reuse the lossless camera image, resized once to the existing evaluation size.
        source = ROOT / f'data/processed/waymo/validation/{scene}/images/{index:06d}_0.png'
        rgb = Image.open(source).resize((1600, 1066), Image.Resampling.BILINEAR)
        rgb.save(destination / f'images/{index:06d}.png')
        intrinsics = np.array(cam.intrinsic[:4]) * np.array([1600 / cam.width, 1066 / cam.height, 1600 / cam.width, 1066 / cam.height])
        frames.append(dict(frame=index, camera_pose=camera_pose.tolist(), lidar_pose=(pose @ ext).tolist(),
                           camera_time=camera_time - base_time, lidar_time=frame.timestamp_micros / 1e6 + .05 - base_time,
                           intrinsics=intrinsics.tolist(), rolling_shutter=image.camera_readout_done_time - image.camera_trigger_time,
                           rs_direction=int(cam.rolling_shutter_direction), returned_points=int(returning.sum()), beams=len(points)))
        lidar_vehicle = (world[returning] - pose[:3, 3]) @ pose[:3, :3]
        for label in frame.laser_labels:
            if label.type not in [1, 3]:
                continue
            actor = actors.setdefault(label.id, dict(poses=[], timestamps=[], dims=[label.box.width, label.box.length, label.box.height],
                                                    label='TYPE_VEHICLE' if label.type == 1 else 'TYPE_SIGN', stationary=True,
                                                    symmetric=label.type == 1, deformable=False))
            local = np.eye(4)
            local[:3, :3] = Rotation.from_euler('z', label.box.heading).as_matrix()
            local[:3, 3] = [label.box.center_x, label.box.center_y, label.box.center_z]
            actor['poses'].append((pose @ local @ rot_minus_90).tolist())
            local_points = (lidar_vehicle - local[:3, 3]) @ local[:3, :3]
            inside = (np.abs(local_points) <= np.array([label.box.length, label.box.width, label.box.height]) / 2).all(axis=1)
            offset = float(points[returning, 4][inside].mean()) if inside.any() else 0.
            actor['timestamps'].append(frames[-1]['lidar_time'] + offset)
            actor['stationary'] &= bool(np.linalg.norm([label.metadata.speed_x, label.metadata.speed_y]) <= .2)
        if index % 20 == 0:
            print(f'Converted frame {index}/{last}: {returning.sum()} returns, {(~returning).sum()} missing beams', flush=True)
    reader.file.close()
    assert [row['frame'] for row in frames] == list(range(first, last + 1))
    for frame in split['test_frames']:
        np.testing.assert_array_equal(np.array(Image.open(destination / f'images/{frame:06d}.png')),
                                      np.array(Image.open(ROOT / f'outputs/checkpoints/waymo_val_{scene}/test/ours_30000/{frame:06d}_0_gt.png')))
    result = dict(scene=scene, split=split, frames=frames, actors=[v for v in actors.values() if not v['stationary'] and len(v['poses']) > 1],
                  source=entry, lidar='TOP first return; SDK half-pixel azimuth, per-beam motion compensation; missing rays included',
                  timing='Official neurad-studio Waymo azimuth-based time approximation, 10 Hz, scan center +50 ms',
                  trajectory_source='Waymo ground-truth cuboids and speeds, including held-out timestamps as known motion input')
    (destination / 'metadata.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f'COMPLETE: {len(frames)} frames, camera and TOP LiDAR geometry, intensity, ray drop and actor trajectories', flush=True)


if __name__ == '__main__':
    main()
