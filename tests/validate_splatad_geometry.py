"""Independent projection checks for sensor calibration, beam poses and missing rays."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.splatad_geometry import range_points

image = np.array([[[10., 4., 0., 0.], [-1., 0., 0., 0.], [20., 8., 0., 0.], [30., 6., 0., 0.]]])
pose = np.eye(4)
extrinsic = np.eye(4)
pixels = np.zeros((1, 4, 6))
points, returning, world = range_points(image, np.array([0.]), extrinsic, pixels, pose)
angles = np.array([3, 1, -1, -3]) * np.pi / 4
expected = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(4)]) * np.array([10, 2000, 20, 30])[:, None]
np.testing.assert_allclose(points[:, :3], expected, atol=1e-4)
np.testing.assert_array_equal(returning, [True, False, True, True])
np.testing.assert_allclose(points[:, 3], [0, 0, 1, .5])
np.testing.assert_allclose(points[:, 4], -angles / (2 * np.pi) * .1, atol=1e-8)
# A beam's +90-degree rotation and translation must move the physical hit in world space.
pixels[..., 2] = np.pi / 2
pixels[..., 3] = 5
_, _, moved = range_points(image, np.array([0.]), extrinsic, pixels, pose)
np.testing.assert_allclose(moved, expected @ Rotation.from_euler('z', np.pi / 2).as_matrix().T + [5, 0, 0], atol=1e-8)
pose[:3, :3] = Rotation.from_euler('xyz', [.1, -.2, .3]).as_matrix()
pose[:3, 3] = [10, 20, 30]
extrinsic[:3, :3] = Rotation.from_euler('z', .2).as_matrix()
extrinsic[:3, 3] = [1, 2, 3]
pixels[:] = 0
calibrated, _, world = range_points(image, np.array([0.]), extrinsic, pixels, pose)
corrected_angles = angles - .2
sensor = np.column_stack([np.cos(corrected_angles), np.sin(corrected_angles), np.zeros(4)]) * np.array([10, 2000, 20, 30])[:, None]
np.testing.assert_allclose(calibrated[:, :3], sensor, atol=1e-4)
matrix = pose @ extrinsic
np.testing.assert_allclose(world, sensor @ matrix[:3, :3].T + matrix[:3, 3], atol=1e-8)
print('PASS: Waymo half-pixel rays, range conservation, per-beam motion, intensity, missing returns and scan timing')
