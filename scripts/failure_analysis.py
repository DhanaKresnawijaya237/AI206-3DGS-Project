"""StreetGS RGB errors at projected Waymo LiDAR samples, by camera depth."""
import json
from pathlib import Path

import cv2
import numpy as np


def depth_errors(scene, frame):
    stem = f'{frame:06d}_0'
    data = Path(f'data/processed/waymo/validation/{scene}')
    folder = Path(f'outputs/checkpoints/waymo_val_{scene}/test/ours_30000')
    gt, rgb = [cv2.imread(str(folder / f'{stem}_{key}.png')) for key in ('gt', 'rgb')]
    depth = np.load(data / f'lidar_depth/{stem}.npy', allow_pickle=True).item()
    mask = depth['mask']
    y, x = np.nonzero(mask)
    z = depth['value']
    assert len(z) == len(x) and np.isfinite(z).all() and (z > 0).all()
    assert gt.shape == rgb.shape == (1066, 1600, 3)
    # One observation per valid source pixel. Different samples may share a render pixel.
    xx = ((x + 0.5) * gt.shape[1] / mask.shape[1]).astype(int)
    yy = ((y + 0.5) * gt.shape[0] / mask.shape[0]).astype(int)
    error = (gt[yy, xx].astype(float) - rgb[yy, xx]) ** 2
    bands = {'near': z < 20, 'middle': (z >= 20) & (z < 50), 'far': z >= 50}
    result = {}
    for label, valid in bands.items():
        result[label] = dict(samples=int(valid.sum()), squared_error=int(error[valid].sum()))
    return result



def inspect_crops(scene, frames, bounds):
    x, y, right, bottom = bounds
    rows = []
    for frame in frames:
        name = f'{frame:06d}_0'
        base = Path('outputs/checkpoints')
        original = base / f'waymo_val_{scene}/test/ours_30000'
        fixed = base / f'fixed_tracks_{scene}/test/ours_30000'
        paths = (original / f'{name}_gt.png', original / f'{name}_rgb.png', fixed / f'{name}_rgb.png')
        crops = [cv2.imread(str(p))[y:bottom, x:right] for p in paths]
        if scene == '108' and frame == 80:
            # First dark-to-road threshold crossing in a strip through the SUV.
            edges = [int(np.flatnonzero(im[100:130, :160].mean(axis=(0, 2)) > 65)[0]) for im in crops]
            print('SUV edge x (reference, StreetGS, fixed)', edges)
        if scene == '026':
            patch = [im[48:72, 68:92].astype(float) for im in crops]
            diff = np.abs(patch[0] - patch[1]).mean(axis=2)
            print('Sky patch', frame, 'MAE', diff.mean(), 'pixels above 50', int((diff > 50).sum()))
        rows.append(np.hstack(crops))
    return np.vstack(rows)


def summarize(rows):
    for band in ('near', 'middle', 'far'):
        scores = []
        for views in rows.values():
            n = sum(r[band]['samples'] for r in views.values())
            error = sum(r[band]['squared_error'] for r in views.values())
            scores.append(10 * np.log10(3 * 255**2 * n / error))
        print(band, 'PSNR', np.mean(scores), 'by scene', scores)


if __name__ == '__main__':
    cv2.setNumThreads(1)
    rows = {}
    for scene in '006 026 090 105 108 134 150 181'.split():
        split = json.loads(Path(f'data/splits/waymo_val_{scene}.json').read_text())
        rows[scene] = {f: depth_errors(scene, f) for f in split['test_frames']}
    Path('outputs/metrics/streetgs_depth_errors.json').write_text(json.dumps(rows, indent=2) + '\n')
    summarize(rows)
    examples = [
        ('108', [76, 80, 84], (0, 600, 320, 840), 1),
        ('026', [4, 8, 12], (25, 291, 185, 411), 0),
        ('181', [120, 124, 128, 132, 136, 140, 144], (996, 183, 1156, 303), 2),
    ]
    output = Path('outputs/failure_review')
    output.mkdir(exist_ok=True)
    for scene, frames, bounds, selected in examples:
        strip = inspect_crops(scene, frames, bounds)
        h = bounds[3] - bounds[1]
        assert cv2.imwrite(str(output / f'sequence_{scene}.png'), strip)
        assert cv2.imwrite(str(output / f'case_{scene}.png'), strip[selected*h:(selected+1)*h])
