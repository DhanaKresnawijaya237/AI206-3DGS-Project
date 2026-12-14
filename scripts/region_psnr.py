"""Evaluate shared projected Waymo box regions on held-out FRONT renders."""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'third_party/street_gaussians/lib/utils'))
from box_utils import bbox_to_corner3d, get_bound_2d_mask


def vehicle_masks(data, frames):
    # Match the upstream dynamic-mask projection and speed threshold, but
    # restrict the foreground to Waymo ground-truth vehicles, not tracker IDs.
    fx, fy, cx, cy = np.loadtxt(data / 'intrinsics/0.txt')[:4]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    pose = np.linalg.inv(np.loadtxt(data / 'extrinsics/0.txt'))
    visible = json.loads((data / 'track/track_camera_vis.json').read_text())
    boxes = defaultdict(list)
    for line in (data / 'track/track_info.txt').read_text().splitlines()[1:]:
        frame, track, kind, _, *values = line.split()
        h, w, length, x, y, z, yaw, speed = map(float, values)
        if (int(frame) not in frames or kind != 'vehicle' or speed < 1
                or 0 not in visible[track][frame]):
            continue
        half = np.array([length, w, h]) / 2
        c, s = math.cos(yaw), math.sin(yaw)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        boxes[int(frame)].append(bbox_to_corner3d([-half, half]) @ rotation.T + [x, y, z])
    for frame in frames:
        dynamic = cv2.imread(str(data / f'dynamic_mask/{frame:06d}_0.png'), 0)
        assert dynamic is not None and dynamic.shape == (1280, 1920)
        vehicles = np.zeros_like(dynamic)
        for corners in boxes[frame]:
            vehicles |= get_bound_2d_mask(corners, K, pose, *dynamic.shape)
        assert not np.any(vehicles & (dynamic == 0)), (data, frame, 'mask mismatch')
        yield frame, vehicles, dynamic


def evaluate(scene, fixed):
    frames = json.loads((ROOT / f'data/splits/waymo_val_{scene}.json').read_text())['test_frames']
    data = ROOT / f'data/processed/waymo/validation/{scene}'
    out = ROOT / 'outputs'
    reference = out / f'checkpoints/waymo_val_{scene}/test/ours_30000'
    phase = 'diagnostic-first-failure' if scene == '090' else 'full'
    rows = []
    for frame, vehicles, dynamic in vehicle_masks(data, frames):
        stem = f'{frame:06d}_0'
        paths = {'StreetGS': reference / f'{stem}_rgb.png',
                 'EmerNeRF': out / f'renders/emernerf_{scene}/{stem}_rgb.png',
                 'SplatAD': out / f'renders/splatad_{scene}/{phase}/{frame:06d}_rgb.png'}
        if fixed:
            paths['FixedTracks'] = out / f'checkpoints/fixed_tracks_{scene}/test/ours_30000/{stem}_rgb.png'
        gt = cv2.imread(str(reference / f'{stem}_gt.png'))
        assert gt is not None and gt.shape == (1066, 1600, 3)
        size = gt.shape[1::-1]
        masks = {'vehicle': cv2.resize(vehicles, size, interpolation=cv2.INTER_NEAREST) > 0,
                 'background': cv2.resize(dynamic, size, interpolation=cv2.INTER_NEAREST) == 0}
        row = dict(frame=frame, pixels={k: int(v.sum()) for k, v in masks.items()}, psnr={})
        for name, path in paths.items():
            rgb = cv2.imread(str(path))
            assert rgb is not None and rgb.shape == gt.shape, path
            error = np.square(cv2.absdiff(gt, rgb), dtype=np.float32).mean(axis=2)
            regions = {'full': error, **{k: error[v] for k, v in masks.items()}}
            row['psnr'][name] = {
                k: 10 * math.log10(255**2 / v.mean(dtype=np.float64)) if v.size else None
                for k, v in regions.items()}
        rows.append(row)
    scores = {}
    for name in rows[0]['psnr']:
        scores[name] = {}
        for key in ('full', 'vehicle', 'background'):
            values = [r['psnr'][name][key] for r in rows if r['psnr'][name][key] is not None]
            scores[name][key] = mean(values) if values else None
    return dict(scene=scene, means=scores, views=rows)


def summarize(results):
    total = sum(len(r['views']) for r in results)
    eligible = sum(v['pixels']['vehicle'] > 0 for r in results for v in r['views'])
    print(f'Moving vehicle views: {eligible}/{total}')
    for method in results[0]['means']:
        for region in ('full', 'vehicle', 'background'):
            values = [r['means'][method][region] for r in results]
            if None not in values:
                print(method, region, mean(values))
    if 'FixedTracks' in results[0]['means']:
        for result in results:
            scores = result['means']
            if scores['StreetGS']['vehicle'] is not None:
                gain = scores['StreetGS']['vehicle'] - scores['FixedTracks']['vehicle']
                print(result['scene'], 'vehicle gain (dB)', gain)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixed', action='store_true', help='also score fixed-track renders')
    parser.add_argument('scenes', nargs='*', default='006 026 090 105 108 134 150 181'.split())
    args = parser.parse_args()
    cv2.setNumThreads(1)
    results = []
    for scene in args.scenes:
        result = evaluate(scene, args.fixed)
        results.append(result)
        suffix = '_fixed' if args.fixed else ''
        target = ROOT / f'outputs/metrics/region_psnr_{scene}{suffix}.json'
        target.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(scene, result['means'], flush=True)
    summarize(results)
