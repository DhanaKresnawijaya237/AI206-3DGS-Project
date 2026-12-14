"""Render and evaluate held-out RGB and TOP LiDAR using native SplatAD outputs."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.splatad_metrics import chamfer
from nerfstudio.utils.eval_utils import eval_setup
from nerf_scene import SCENES, scene_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['pilot', 'full', 'diagnostic-first-failure'])
    parser.add_argument('--scene', choices=SCENES, default='181')
    args = parser.parse_args()
    if args.phase == 'diagnostic-first-failure' and args.scene != '090':
        parser.error('The diagnostic repeat is specific to scene 090')
    config_path = ROOT / f'outputs/checkpoints/splatad_waymo{args.scene}/splatad/{args.phase}/config.yml'
    config, pipeline, checkpoint, step = eval_setup(config_path)
    assert torch.cuda.get_device_name(0) == 'NVIDIA L40'
    assert step == (99 if args.phase == 'pilot' else 29999)
    model = pipeline.model
    model.chamfer_distance = lambda a, b: chamfer(a.detach().cpu().numpy(), b.detach().cpu().numpy())['chamfer_target_normalized_m2']
    split = scene_split(args.scene)
    assert config.pipeline.datamanager.dataparser.sequence == args.scene
    output = ROOT / f'outputs/renders/splatad_{args.scene}/{args.phase}'
    output.mkdir(parents=True, exist_ok=True)
    camera_rows, lidar_rows = [], []
    with torch.no_grad():
        for index, (camera, batch) in enumerate(pipeline.datamanager.fixed_indices_eval_dataloader):
            frame = int(camera.metadata['frame_ids'].flatten()[0])
            assert frame == split['test_frames'][index]
            if index == 0:
                model.get_outputs_for_camera(camera)
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = model.get_outputs_for_camera(camera)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            metrics, _ = model.get_image_metrics_and_images(result, batch)
            row = dict(frame=frame, render_ms=elapsed, **{k: float(v) for k, v in metrics.items()})
            assert all(math.isfinite(v) for v in row.values())
            camera_rows.append(row)
            rgb = result['rgb'].clamp(0, 1)
            assert tuple(rgb.shape) == (1066, 1600, 3) and torch.isfinite(rgb).all()
            imageio.imwrite(output / f'{frame:06d}_rgb.png', (rgb.cpu().numpy() * 255).round().astype(np.uint8))
            print(f'RGB frame {frame}: {elapsed:.1f} ms', flush=True)
            if args.phase == 'pilot':
                break
        for index, (lidar, batch) in enumerate(pipeline.datamanager.fixed_indices_eval_lidar_dataloader):
            frame = int(lidar.metadata['frame_ids'].flatten()[0])
            assert frame == split['test_frames'][index]
            if index == 0:
                model.get_lidar_outputs(lidar)
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = model.get_lidar_outputs(lidar)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            pred, gt = model.filter_lidar_pred_and_gt(result, batch, output_point_cloud=True)
            prediction, target = pred['point_cloud'].cpu().numpy(), gt['point_cloud'].cpu().numpy()
            if not (len(prediction) and len(target) and np.isfinite(prediction).all() and np.isfinite(target).all()):
                np.savez_compressed(output / f'{frame:06d}_lidar_failure.npz', prediction=prediction, target=target,
                                    rendered_depth=result['depth'].cpu().numpy(), ray_drop_logits=result['ray_drop_logits'].cpu().numpy())
                print(f'LiDAR failure at frame {frame}: predicted={len(prediction)}, target={len(target)}, '
                      f'prediction_finite={np.isfinite(prediction).all()}, target_finite={np.isfinite(target).all()}', flush=True)
            cloud_metrics = chamfer(prediction, target)
            delta = pred['depth'] - gt['depth']
            assert len(delta) and torch.isfinite(delta).all()
            native, _ = model.get_image_metrics_and_images(result, batch)
            row = dict(frame=frame, render_ms=elapsed, predicted_points=len(prediction), target_points=len(target),
                       depth_mae_m=float(delta.abs().mean()), depth_rmse_m=float(delta.square().mean().sqrt()),
                       **{k: float(v) for k, v in native.items()}, **cloud_metrics)
            assert all(math.isfinite(v) for v in row.values())
            lidar_rows.append(row)
            np.savez_compressed(output / f'{frame:06d}_lidar.npz', prediction=prediction, target=target,
                                rendered_depth=result['depth'].cpu().numpy(), ground_truth_ranges=gt['depth'].cpu().numpy())
            print(f'LiDAR frame {frame}: {len(prediction)} predicted points, CD2 {cloud_metrics["chamfer_l2_m2"]:.4f} m2, depth MAE {row["depth_mae_m"]:.4f} m', flush=True)
            if args.phase == 'pilot':
                break
    expected = split['test_frames'][:1] if args.phase == 'pilot' else split['test_frames']
    assert [r['frame'] for r in camera_rows] == [r['frame'] for r in lidar_rows] == expected
    result = dict(scene=args.scene, phase=args.phase, checkpoint=str(checkpoint), updates=step + 1,
                  gpu=torch.cuda.get_device_name(0), split=split, camera=camera_rows, lidar=lidar_rows,
                  camera_mean={k: float(np.mean([r[k] for r in camera_rows])) for k in camera_rows[0] if k != 'frame'},
                  lidar_mean={k: float(np.mean([r[k] for r in lidar_rows])) for k in lidar_rows[0] if k != 'frame'},
                  chamfer_definition='CD2 = mean squared nearest-neighbor distance in each direction, summed, m2; also report upstream target-normalized variant',
                  depth_definition='MAE/RMSE in meters on observed returning rays, including predicted drops',
                  timing='Synchronized sensor forward pass only; one warmup, first measured view excluded from FPS; excludes metrics and IO')
    for name, rows in [('camera', camera_rows), ('lidar', lidar_rows)]:
        result[f'{name}_fps'] = 1000 / np.mean([r['render_ms'] for r in (rows[1:] if len(rows) > 1 else rows)])
    if args.phase == 'full':
        logs = ROOT / 'outputs/logs/splatad'
        if args.scene != '181':
            logs /= args.scene
        result['train_elapsed_seconds'] = int((logs / 'train_seconds.txt').read_text())
    destination = ROOT / f'outputs/metrics/splatad_{args.scene}_{args.phase}.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + '\n')
    print(f'COMPLETE: {len(expected)} held-out camera and LiDAR frames evaluated', flush=True)


if __name__ == '__main__':
    main()
