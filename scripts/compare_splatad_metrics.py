"""Score saved SplatAD RGB images with the existing common RGB evaluator."""
import json
import math

import numpy as np
import torch

# Reuse the existing --scene parser, StreetGS config setup and metric helpers.
from compare_nerf_metrics import ROOT, args, scene_id, scene_split, tensor, psnr, ssim, lpips


def main():
    split = scene_split(scene_id)
    phase = 'diagnostic-first-failure' if scene_id == '090' and not args.full_090 else 'full'
    folder = ROOT / f'outputs/renders/splatad_{scene_id}/{phase}'
    reference = ROOT / f'outputs/checkpoints/waymo_val_{scene_id}/test/ours_30000'
    native = json.loads((ROOT / f'outputs/metrics/splatad_{scene_id}_{phase}.json').read_text())
    assert native['split'] == split and native['updates'] == 30000
    assert native['gpu'] == torch.cuda.get_device_name(0) == 'NVIDIA L40'
    rows = []
    with torch.no_grad():
        for frame in split['test_frames']:
            gt = tensor(reference / f'{frame:06d}_0_gt.png')
            rgb = tensor(folder / f'{frame:06d}_rgb.png')
            assert rgb.shape == gt.shape == (3, 1066, 1600)
            row = dict(frame=frame, PSNR=float(psnr(rgb, gt).mean()),
                       SSIM=float(ssim(rgb, gt)), LPIPS=float(lpips(rgb, gt, net_type='alex')))
            assert all(math.isfinite(value) for value in row.values())
            rows.append(row)
    assert [r['frame'] for r in rows] == split['test_frames']
    result = dict(scene=scene_id, split=split, method='SplatAD', phase=phase,
                  metrics={key: float(np.mean([r[key] for r in rows])) for key in ['PSNR', 'SSIM', 'LPIPS']},
                  per_view=rows, render_fps=native['camera_fps'],
                  protocol='Saved uint8 RGB PNGs; same StreetGS PSNR, SSIM and AlexNet LPIPS implementation and ground-truth PNGs as StreetGS/EmerNeRF.')
    output = ROOT / f'outputs/metrics/splatad_common_{scene_id}.json'
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(scene_id, result['metrics'], flush=True)


if __name__ == '__main__':
    main()
