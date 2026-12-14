"""Use the same StreetGS metric implementations and ground-truth PNGs for both methods."""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from nerf_scene import SCENES, scene_split

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--scene', choices=SCENES, default='181')
parser.add_argument('--full-090', action='store_true', help='Score a fresh successful SplatAD 090 full run')
args = parser.parse_args()
scene_id = args.scene

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'third_party/street_gaussians'))
# StreetGS initializes its config while importing the metric helpers.
sys.argv = [sys.argv[0], '--config', str(ROOT / f'third_party/street_gaussians/configs/experiments_waymo/waymo_val_{scene_id}.yaml'),
            'source_path', str(ROOT / f'data/processed/waymo/validation/{scene_id}'),
            'model_path', str(ROOT / f'outputs/checkpoints/waymo_val_{scene_id}'), 'gpus', '[-1]', 'mode', 'evaluate']
from lib.utils.loss_utils import psnr, ssim
from lib.utils.lpipsPyTorch import lpips


def tensor(path):
    return torch.from_numpy(np.array(Image.open(path)).copy()).float().permute(2, 0, 1).cuda()[:3] / 255


def main():
    split = scene_split(scene_id)
    reference = ROOT / f'outputs/checkpoints/waymo_val_{scene_id}/test/ours_30000'
    street = json.loads((ROOT / f'outputs/metrics/waymo_val_{scene_id}.json').read_text())
    log_folder = ROOT / 'outputs/logs/emernerf'
    if scene_id != '181':
        log_folder /= scene_id
    train_seconds = {'StreetGS': street['train_elapsed_seconds'], 'EmerNeRF': int((log_folder / 'train_seconds.txt').read_text())}
    comparison = {}
    with torch.no_grad():
        for name, folder in [('StreetGS', reference), ('EmerNeRF', ROOT / f'outputs/renders/emernerf_{scene_id}')]:
            values = []
            for frame in split['test_frames']:
                gt = tensor(reference / f'{frame:06d}_0_gt.png')
                rgb = tensor(folder / f'{frame:06d}_0_rgb.png')
                row = dict(frame=frame, PSNR=float(psnr(rgb, gt).mean()), SSIM=float(ssim(rgb, gt)), LPIPS=float(lpips(rgb, gt, net_type='alex')))
                assert all(math.isfinite(row[key]) for key in ['PSNR', 'SSIM', 'LPIPS'])
                values.append(row)
            timing = json.loads((ROOT / 'outputs/renders' / (f'streetgs_{scene_id}_matched' if name == 'StreetGS' else f'emernerf_{scene_id}') / 'timing.json').read_text())
            assert timing['gpu'] == 'NVIDIA L40' and timing['test_frames'] == split['test_frames']
            comparison[name] = dict(metrics={key:float(np.mean([r[key] for r in values])) for key in ['PSNR', 'SSIM', 'LPIPS']}, per_view=values, timing=timing, train_elapsed_seconds=train_seconds[name])
    output = ROOT / f'outputs/metrics/nerf_comparison_{scene_id}.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(scene=scene_id, split=split, methods=comparison,
        training_time_protocol='Full 30000-update command wall time, including method startup and its logging/cache/checkpoint overhead; excludes installation, data conversion, separate pilot and final common evaluation. StreetGS and EmerNeRF trained in different L40 allocations.'), indent=2)+'\n')
    print(json.dumps({name:result['metrics'] for name,result in comparison.items()},indent=2))


if __name__ == '__main__':
    main()
