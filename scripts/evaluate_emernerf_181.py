"""Validate matched inputs or render EmerNeRF held-out views with synchronized timing."""
import argparse
import json
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from omegaconf import OmegaConf
from nerf_scene import SCENES, scene_split

ROOT = Path(__file__).resolve().parents[1]
EMER = ROOT / 'third_party/EmerNeRF'
sys.path.insert(0, str(EMER))


def validate_dataset(dataset, cfg):
    scene = f'{cfg.data.scene_idx:03d}'
    split = scene_split(scene)
    first, last = split['selected_frames_inclusive']
    assert cfg.data.start_timestep == first and cfg.data.end_timestep == last
    assert [int(i) + first for i in dataset.train_indices] == split['train_frames']
    assert [int(i) + first for i in dataset.test_indices] == split['test_frames']
    assert [int(i) + first for i in dataset.train_timesteps] == split['train_frames']
    assert cfg.data.pixel_source.load_size == [1066, 1600]
    assert cfg.optim.seed == 0 and dataset.num_cams == 1
    assert torch.cuda.get_device_name(0) == 'NVIDIA L40'
    source = ROOT / f'data/processed/waymo/validation/{scene}'
    first_pose = np.loadtxt(source / f'ego_pose/{first:06d}.txt')
    for frame in [first, first + 4, (first + last) // 2, last]:
        index = frame - first
        expected_pose = np.linalg.inv(first_pose) @ np.loadtxt(source / 'ego_pose' / f'{frame:06d}_0.txt') @ np.loadtxt(source / 'extrinsics/0.txt')
        np.testing.assert_allclose(dataset.pixel_source.cam_to_worlds[index].cpu().numpy(), expected_pose, rtol=1e-6, atol=1e-5)
        intrinsic = np.loadtxt(source / 'intrinsics/0.txt')
        expected_k = np.array([[intrinsic[0], 0, intrinsic[2]], [0, intrinsic[1], intrinsic[3]], [0, 0, 1.]])
        expected_k[:2] *= 1600 / 1920
        np.testing.assert_allclose(dataset.pixel_source.intrinsics[index].cpu().numpy(), expected_k, rtol=1e-6)
    for frame in split['test_frames']:
        gt = ROOT / f'outputs/checkpoints/waymo_val_{scene}/test/ours_30000/{frame:06d}_0_gt.png'
        actual = (dataset.pixel_source.images[frame - first].cpu().numpy() * 255).round().astype(np.uint8)
        np.testing.assert_array_equal(actual, imageio.imread(gt))
    print('PASS: L40, exact split, camera-time poses, intrinsics and held-out RGB match StreetGS', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', choices=SCENES, default='181')
    parser.add_argument('--run')
    parser.add_argument('--step', type=int, default=30000)
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--one-view', action='store_true')
    args = parser.parse_args()
    args.run = args.run or f'emernerf_{args.scene}'
    split = scene_split(args.scene)
    first, last = split['selected_frames_inclusive']
    import builders
    from datasets.waymo import WaymoDataset
    from radiance_fields.render_utils import render_rays
    from utils.misc import fix_random_seeds, resume_from_checkpoint
    run = ROOT / 'outputs/checkpoints/ai206' / args.run
    cfg = OmegaConf.load(run / 'config.yaml') if not args.validate_only else OmegaConf.merge(OmegaConf.load(EMER / 'configs/default_config.yaml'), OmegaConf.load(ROOT / 'configs/emernerf_181.yaml'))
    if args.validate_only:
        cfg.data.scene_idx = int(args.scene)
        cfg.data.start_timestep, cfg.data.end_timestep = first, last
    assert cfg.data.scene_idx == int(args.scene)
    cfg.data.data_root = str(ROOT / 'data/processed/emernerf')
    fix_random_seeds(0)
    dataset = WaymoDataset(cfg.data)
    validate_dataset(dataset, cfg)
    if args.validate_only:
        return
    cfg.nerf.model.num_cams = 1
    cfg.nerf.model.unbounded = cfg.nerf.unbounded
    cfg.nerf.propnet.unbounded = cfg.nerf.unbounded
    cfg.resume_from = str(run / f'checkpoint_{args.step:05d}.pth')
    cfg.nerf.model.resume_from = cfg.resume_from
    estimator, proposals = builders.build_estimator_and_propnet_from_cfg(cfg.nerf, cfg.optim, dataset, torch.device('cuda'))
    model = builders.build_model_from_cfg(cfg.nerf.model, dataset, torch.device('cuda'))
    step = int(resume_from_checkpoint(cfg.resume_from, model, proposals, estimator))
    assert step == args.step
    model.eval()
    estimator.eval()
    for network in proposals:
        network.eval()
    output = ROOT / 'outputs/renders' / args.run
    output.mkdir(parents=True, exist_ok=True)
    timings = []
    indices = [0] if args.one_view else range(len(dataset.test_pixel_set))
    with torch.no_grad():
        for index in indices:
            frame = int(dataset.test_indices[index]) + first
            data = {key: value.cuda(non_blocking=True) if isinstance(value, torch.Tensor) else value for key, value in dataset.test_pixel_set[index].items()}
            if index == 0:
                render_rays(radiance_field=model, proposal_estimator=estimator, proposal_networks=proposals, data_dict=data, cfg=cfg, return_decomposition=False)
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = render_rays(radiance_field=model, proposal_estimator=estimator, proposal_networks=proposals, data_dict=data, cfg=cfg, return_decomposition=False)
            torch.cuda.synchronize()
            timings.append((time.perf_counter() - start) * 1000)
            rgb = result['rgb'].clamp(0, 1)
            assert rgb.shape == (1066, 1600, 3) and torch.isfinite(rgb).all()
            imageio.imwrite(output / f'{frame:06d}_0_rgb.png', (rgb.cpu().numpy() * 255).round().astype(np.uint8))
            print(f'Rendered held-out frame {frame}: {timings[-1]:.1f} ms', flush=True)
    result = dict(method='EmerNeRF RGB+LiDAR dynamic/flow/shadow, feature lifting off', scene=args.scene, step=step,
                  gpu=torch.cuda.get_device_name(0), train_frames=[int(i) + first for i in dataset.train_indices],
                  test_frames=[int(dataset.test_indices[i]) + first for i in indices], per_view_ms=timings,
                  mean_ms=float(np.mean(timings[1:] if len(timings) > 1 else timings)),
                  timing='synchronized RGB render, ray generation/transfer and image IO excluded; one warmup; first measured view excluded')
    result['fps'] = 1000 / result['mean_ms']
    (output / 'timing.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
