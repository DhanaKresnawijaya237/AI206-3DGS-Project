"""Compare cached scene 090 scans with installed official Waymo SDK geometry."""
import json
import struct
import zlib
from pathlib import Path
import numpy as np
import tensorflow as tf
from waymo_open_dataset import dataset_pb2
from waymo_open_dataset.utils import range_image_utils, transform_utils

tf.config.threading.set_intra_op_parallelism_threads(8)
tf.config.threading.set_inter_op_parallelism_threads(2)
root = Path.cwd()
source = next(r for r in json.loads((root / 'data/benchmark_waymo_sources.json').read_text())['files'] if r['scene'] == '090')
selected = {0, 4, 50, 102}
results = []
with (root / 'data/raw/waymo/validation' / source['filename']).open('rb') as stream:
    for index in range(max(selected) + 1):
        header = stream.read(12)
        assert len(header) == 12, index
        size = struct.unpack('<Q', header[:8])[0]
        serialized = stream.read(size)
        assert len(serialized) == size and len(stream.read(4)) == 4
        if index not in selected:
            continue
        frame = dataset_pb2.Frame.FromString(serialized)
        laser = next(x for x in frame.lasers if x.name == dataset_pb2.LaserName.TOP)
        calib = next(x for x in frame.context.laser_calibrations if x.name == dataset_pb2.LaserName.TOP)
        raw = dataset_pb2.MatrixFloat.FromString(zlib.decompress(laser.ri_return1.range_image_compressed))
        raw = np.array(raw.data, dtype=np.float64).reshape(raw.shape.dims)
        pixel = dataset_pb2.MatrixFloat.FromString(zlib.decompress(laser.ri_return1.range_image_pose_compressed))
        pixel = np.array(pixel.data, dtype=np.float64).reshape(pixel.shape.dims)
        extrinsic = np.array(calib.extrinsic.transform).reshape(4, 4)
        frame_pose = np.array(frame.pose.transform).reshape(4, 4)
        pixel_transform = transform_utils.get_transform(
            transform_utils.get_rotation_matrix(pixel[..., 0], pixel[..., 1], pixel[..., 2]), pixel[..., 3:]).numpy()
        zero_pose = np.all(pixel == 0, axis=-1)
        pixel_transform[zero_pose] = frame_pose
        returning = raw[..., 0] > 0
        distance = np.where(returning, raw[..., 0], 2000.)
        polar = range_image_utils.compute_range_image_polar(tf.constant(distance[None]),
            tf.constant(extrinsic[None]), tf.constant(np.array(calib.beam_inclinations)[None, ::-1]), dtype=tf.float64)
        vehicle = range_image_utils.compute_range_image_cartesian(polar, tf.constant(extrinsic[None]),
            pixel_pose=tf.constant(pixel_transform[None]), frame_pose=tf.constant(frame_pose[None]), dtype=tf.float64).numpy()[0]
        sensor = (vehicle - extrinsic[:3, 3]) @ extrinsic[:3, :3]
        with np.load(root / f'data/processed/splatad/090/lidar/{index:06d}.npz') as cache:
            error = np.linalg.norm(sensor.reshape(-1, 3) - cache['points'][:, :3], axis=-1)
            np.testing.assert_allclose(sensor.reshape(-1, 3), cache['points'][:, :3], atol=3e-4, rtol=0)
            np.testing.assert_array_equal(raw[..., 0], cache['raw_range'])
            np.testing.assert_array_equal(returning.reshape(-1), cache['returning'])
            dt = -np.arctan2(vehicle[..., 1], vehicle[..., 0]) / (2 * np.pi) * .1
            np.testing.assert_allclose(dt.reshape(-1), cache['points'][:, 4], atol=1e-8, rtol=0)
        row = dict(frame=index, beams=int(error.size), returned=int(returning.sum()),
                   max_return_xyz_error_m=float(error[returning.reshape(-1)].max()),
                   max_all_xyz_error_m=float(error.max()), zero_pose_beams=int(zero_pose.sum()))
        results.append(row)
        print(row, flush=True)
assert {r['frame'] for r in results} == selected
out = root / 'outputs/logs/splatad-benchmark/recovery'
out.mkdir(parents=True, exist_ok=True)
(out / '090_sdk_check.json').write_text(json.dumps(results, indent=2) + '\n')
print('COMPLETE: all sampled beams agree with official Waymo SDK', flush=True)
