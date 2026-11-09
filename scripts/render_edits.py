"""Render original, removed and translated StreetGS actors without retraining."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'third_party/street_gaussians'))


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_detail(output, frame, bounds):
    left, top, right, bottom = bounds
    assert 0 <= left < right <= 1600 and 0 <= top < bottom <= 1066
    panels = []
    for name, label in [('original', 'Original'), ('removed', 'Vehicle removed'), ('moved_1m', 'Vehicle moved 1 m')]:
        image = imageio.imread(output / name / f'{frame:06d}.png')
        crop = image[top:bottom, left:right]
        panel = np.full((bottom - top + 32, right - left, 3), 245, np.uint8)
        panel[32:] = crop
        cv2.putText(panel, label, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (25, 25, 25), 1, cv2.LINE_AA)
        panels.append(panel)
    imageio.imwrite(output / f'detail_{frame:06d}.png', np.concatenate(panels, axis=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edit-config', default='configs/editing_waymo_181.yaml')
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    edit = yaml.safe_load((ROOT / args.edit_config).read_text())
    scene_id, target = edit['scene'], edit['object']
    model_path = ROOT / 'outputs/checkpoints' / f'waymo_val_{scene_id}'
    output = ROOT / 'outputs/renders/editing' / f'waymo_{scene_id}' / ('pilot' if args.pilot else 'clip')
    output.mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], '--config', str(ROOT / f'third_party/street_gaussians/configs/experiments_waymo/waymo_val_{scene_id}.yaml'),
                'source_path', str(ROOT / 'data/processed/waymo/validation' / scene_id),
                'model_path', str(model_path), 'gpus', '[-1]', 'mode', 'evaluate',
                'loaded_iter', str(edit['checkpoint_iteration'])]
    from lib.config import cfg
    from lib.datasets.dataset import Dataset
    from lib.models.scene import Scene
    from lib.models.street_gaussian_model import StreetGaussianModel
    from lib.models.street_gaussian_renderer import StreetGaussianRenderer
    from lib.utils.general_utils import safe_state
    from models.object_editing import translate_actor_centers

    class EditableModel(StreetGaussianModel):
        def parse_camera(self, camera):
            super().parse_camera(camera)
            if target in self.graph_gaussian_range:
                self.obj_trans = translate_actor_centers(self.obj_trans, self.graph_gaussian_range, target, self.edit_offset)

    checkpoint = model_path / 'trained_model' / f"iteration_{edit['checkpoint_iteration']}.pth"
    before_hash = sha256(checkpoint)
    safe_state(False)
    with torch.no_grad():
        dataset = Dataset()
        model = EditableModel(dataset.scene_info.metadata)
        scene = Scene(gaussians=model, dataset=dataset)
        assert target in model.obj_list, f'{target} is not a trained actor'
        cameras = scene.getTrainCameras() + scene.getTestCameras()
        cameras = sorted([c for c in cameras if c.meta['cam'] == 0], key=lambda c: c.meta['frame'])
        reference = next(c for c in cameras if c.meta['frame'] == edit['reference_frame'])
        direction = reference.ego_pose[:3, :3] @ torch.tensor(edit['reference_ego_direction'], device='cuda', dtype=torch.float32)
        direction /= direction.norm()
        requested = edit['pilot_frames'] if args.pilot else list(range(edit['frames'][0], edit['frames'][1] + 1))
        cameras = [c for c in cameras if c.meta['frame'] in requested]
        assert [c.meta['frame'] for c in cameras] == requested
        offsets = edit['translations_m']
        assert len(offsets) == 2 and all(np.isfinite(offsets))
        renderer = StreetGaussianRenderer()
        stats = []
        video_path = output / 'comparison.mp4'
        writer = None if args.pilot else imageio.get_writer(str(video_path), fps=10, codec='libx264', macro_block_size=1, ffmpeg_params=['-crf', '18'])
        try:
            for camera in cameras:
                frame = camera.meta['frame']
                model.edit_offset = torch.zeros(3, device='cuda')
                baseline = renderer.render(camera, model)['rgb'].clone()
                assert target in model.graph_obj_list, f'{target} absent at frame {frame}'
                count = model.num_gaussians
                actor_count = getattr(model, target).get_xyz.shape[0]
                removed = renderer.render(camera, model, exclude_list=[target])['rgb'].clone()
                assert target not in model.graph_obj_list and model.num_gaussians == count - actor_count
                variants = {'original': baseline, 'removed': removed}
                for distance in offsets:
                    model.edit_offset = direction * distance
                    variants[f'moved_{distance:g}m'] = renderer.render(camera, model)['rgb'].clone()
                    assert model.num_gaussians == count
                model.edit_offset.zero_()
                restored = renderer.render(camera, model)['rgb']
                torch.testing.assert_close(restored, baseline, rtol=0, atol=1e-6)
                saved = model_path / 'test/ours_30000' / f'{camera.image_name}_rgb.png'
                previous_error = None
                if saved.exists():
                    previous = torch.from_numpy(imageio.imread(saved).copy()).to('cuda').permute(2, 0, 1) / 255.
                    previous_error = float((previous - baseline).abs().max())
                    assert previous_error <= 1 / 255 + 1e-5, previous_error
                images = {}
                for name, rgb in variants.items():
                    assert torch.isfinite(rgb).all()
                    folder = output / name
                    folder.mkdir(exist_ok=True)
                    image = (rgb.clamp(0, 1).cpu().permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                    imageio.imwrite(folder / f'{frame:06d}.png', image)
                    images[name] = image
                panels = []
                for name, label in [('original', 'Original'), ('removed', 'Vehicle removed'), ('moved_1m', 'Vehicle moved 1 m')]:
                    image = cv2.resize(images[name], (800, 532), interpolation=cv2.INTER_AREA)
                    panel = np.full((564, 800, 3), 245, np.uint8)
                    panel[32:] = image
                    cv2.putText(panel, f'{label} | frame {frame}', (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (25, 25, 25), 1, cv2.LINE_AA)
                    panels.append(panel)
                comparison = np.concatenate(panels, axis=1)
                if args.pilot or frame in [44, 56, 100]:
                    imageio.imwrite(output / f'comparison_{frame:06d}.png', comparison)
                if writer is not None:
                    writer.append_data(comparison)
                changes = {name: float((rgb - baseline).abs().mean()) for name, rgb in variants.items() if name != 'original'}
                assert all(value > 1e-6 for value in changes.values()), changes
                stats.append(dict(frame=frame, target_gaussians=actor_count, mean_absolute_change=changes, baseline_saved_max_error=previous_error))
                print(json.dumps(stats[-1]), flush=True)
        finally:
            if writer is not None:
                writer.close()
    assert sha256(checkpoint) == before_hash, 'Checkpoint changed during rendering'
    write_detail(output, edit['reference_frame'], edit['detail_crop'])
    result = dict(scene=scene_id, object=target, frames=requested, checkpoint_sha256=before_hash,
                  checkpoint_unchanged=True, reference_frame=edit['reference_frame'],
                  translation_world_unit_direction=direction.cpu().tolist(), translations_m=offsets,
                  inpainting=False, statistics=stats)
    (output / 'validation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f'COMPLETE: {len(stats)} frames, original/removal/two translations; checkpoint unchanged', flush=True)


if __name__ == '__main__':
    main()
