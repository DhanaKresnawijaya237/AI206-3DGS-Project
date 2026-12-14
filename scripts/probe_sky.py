"""Localize the scene 026 sky artifact by suppressing overlapping splats and testing the sky layer in memory."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

root = Path.cwd()
model_path = root / 'outputs/checkpoints/waymo_val_026'
sys.path.insert(0, str(root / 'third_party/street_gaussians'))
sys.argv = [sys.argv[0], '--config', 'third_party/street_gaussians/configs/experiments_waymo/waymo_val_026.yaml',
            'source_path', str(root / 'data/processed/waymo/validation/026'),
            'model_path', str(model_path), 'gpus', '[-1]', 'mode', 'evaluate', 'loaded_iter', '30000']
from lib.config import cfg
from lib.datasets.dataset import Dataset
from lib.models.scene import Scene
from lib.models.street_gaussian_model import StreetGaussianModel
from lib.models.street_gaussian_renderer import StreetGaussianRenderer
from lib.utils.general_utils import safe_state


class Probe(StreetGaussianModel):
    disabled = None

    @property
    def get_opacity(self):
        alpha = super().get_opacity.clone()
        if self.disabled is not None:
            alpha[self.disabled] = 0
        return alpha


@torch.no_grad()
def run():
    safe_state(False)
    data = Dataset()
    model = Probe(data.scene_info.metadata)
    scene = Scene(gaussians=model, dataset=data)
    camera = next(c for c in scene.getTestCameras() if c.meta['frame'] == 4 and c.meta['cam'] == 0)
    renderer = StreetGaussianRenderer()
    folder = model_path / 'test/ours_30000'
    gt, saved = [np.array(Image.open(folder / f'000004_0_{k}.png'))[:, :, :3] for k in ('gt', 'rgb')]

    def render():
        rgb = renderer.render(camera, model)['rgb']
        return (rgb.permute(1, 2, 0) * 255).round().byte().cpu().numpy()

    def error(rgb):
        diff = np.abs(rgb[339:363, 93:117].astype(float) - gt[339:363, 93:117]).mean(2)
        return float(diff.mean()), int((diff > 50).sum())

    base = render()
    assert np.abs(base.astype(float) - saved).max() <= 1
    xyz = model.get_xyz
    points = torch.cat([xyz, torch.ones_like(xyz[:, :1])], 1)

    z = (points @ camera.world_view_transform)[:, 2]
    # Include splats whose centers lie outside the patch but whose footprint overlaps.
    clip = points @ camera.full_proj_transform
    u, v = (clip[:, :2] / clip[:, 3:4] + 1).T
    radii = renderer.render(camera, model)['radii']
    distance = torch.hypot(u * 800 - 0.5 - 105, v * 533 - 0.5 - 351)
    bg_start, bg_end = model.graph_gaussian_range['background']
    ids = torch.arange(len(z), device=z.device)
    candidates = ((ids >= bg_start) & (ids < bg_end) & (radii > 0) &
                  (distance <= radii + 17)).nonzero().flatten()
    print('Baseline MAE and count, candidate count', error(base), len(candidates))
    if len(candidates) == 0:
        raise ValueError('No projected centers')
    print('Depth range (m)', z[candidates].min().item(), z[candidates].max().item())
    # Compare opacity and depth of the high-error pixels to the rest of the patch.
    result = renderer.render(camera, model)
    high = np.abs(base[339:363, 93:117].astype(float) - gt[339:363, 93:117]).mean(2) > 50
    for key in ['acc', 'depth']:
        field = result[key].squeeze().cpu().numpy()[339:363, 93:117]
        print(key, 'high error vs rest', np.median(field[high]), np.median(field[~high]))
    for lo, hi in [(0, 20), (20, 50), (50, 100), (100, 200), (200, 1000)]:
        model.disabled = candidates[(z[candidates] >= lo) & (z[candidates] < hi)]
        print('Suppressed depth band', lo, hi, len(model.disabled), error(render()))
    # Hold Gaussian colors and opacity fixed, smoothing only the sky term.
    model.disabled = None
    raw = renderer.render_kernel(camera, model)
    sky = model.sky_cubemap(camera, raw['acc'])
    def composite(layer):
        image = raw['rgb'] + layer * (1 - raw['acc'])
        return (image.clamp(0, 1).permute(1, 2, 0) * 255).round().byte().cpu().numpy()
    assert np.array_equal(composite(sky), base)
    flat = sky.clone()
    ring = sky[:, 327:375, 81:129].clone()
    ring[:, 12:36, 12:36] = float('nan')
    flat[:, 339:363, 93:117] = torch.nanmedian(ring.reshape(3, -1), dim=1).values[:, None, None]
    smooth = composite(flat)
    print('Local median sky MAE and count', error(smooth))
    # Rank by patch error after hiding one center at a time, never retraining.
    losses = []
    for index in candidates:
        model.disabled = index
        losses.append(error(render())[0])
    best = candidates[int(np.argmin(losses))]
    model.disabled = best
    suppressed = render()
    print('Index, camera depth, world center, scales', best.item(), z[best].item(),
          xyz[best].tolist(), model.get_scaling[best].tolist())
    print('Suppressed MAE and count', error(suppressed))
    model.disabled = None
    assert np.array_equal(render(), base)
    out = root / 'outputs/failure_review'
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.hstack([im[291:411, 25:185] for im in (gt, base, suppressed, smooth)])).save(out / 'probe.png')


if __name__ == '__main__':
    run()
