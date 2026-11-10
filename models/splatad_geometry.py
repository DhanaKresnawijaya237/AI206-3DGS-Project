"""Waymo range-image projection with the SDK's pixel centers and per-beam poses."""
import numpy as np
from scipy.spatial.transform import Rotation


def range_points(range_image, inclinations, extrinsic, pixel_pose, frame_pose):
    height, width = range_image.shape[:2]
    assert len(inclinations) == height and pixel_pose.shape == (height, width, 6)
    valid = range_image[..., 0] > 0
    distance = np.where(valid, range_image[..., 0], 2000.)
    correction = np.arctan2(extrinsic[1, 0], extrinsic[0, 0])
    azimuth = ((np.arange(width, 0, -1) - .5) / width * 2 - 1) * np.pi - correction
    azimuth = np.broadcast_to(azimuth, (height, width))
    elevation = np.broadcast_to(inclinations[::-1, None], (height, width))
    sensor = distance[..., None] * np.stack([np.cos(azimuth) * np.cos(elevation), np.sin(azimuth) * np.cos(elevation), np.sin(elevation)], -1)
    np.testing.assert_allclose(np.linalg.norm(sensor, axis=-1), distance, atol=1e-5)
    vehicle = sensor.reshape(-1, 3) @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    poses = pixel_pose.reshape(-1, 6).copy()
    missing_pose = np.all(poses == 0, axis=1)
    poses[missing_pose, :3] = Rotation.from_matrix(frame_pose[:3, :3]).as_euler('xyz')
    poses[missing_pose, 3:] = frame_pose[:3, 3]
    world = Rotation.from_euler('xyz', poses[:, :3]).apply(vehicle) + poses[:, 3:]
    frame_vehicle = (world - frame_pose[:3, 3]) @ frame_pose[:3, :3]
    compensated_sensor = (frame_vehicle - extrinsic[:3, 3]) @ extrinsic[:3, :3]
    # Follow the official neurad-studio Waymo parser's azimuth-based timing.
    dt = -np.arctan2(frame_vehicle[:, 1], frame_vehicle[:, 0]) / (2 * np.pi) * .1
    intensity = range_image[..., 1].reshape(-1).copy()
    returning = valid.reshape(-1)
    lo, hi = intensity[returning].min(), intensity[returning].max()
    intensity = np.where(returning, (intensity - lo) / max(float(hi - lo), 1e-8), 0)
    points = np.column_stack([compensated_sensor, intensity, dt]).astype(np.float32)
    assert np.isfinite(points).all() and returning.any() and (~returning).any()
    return points, returning, world
