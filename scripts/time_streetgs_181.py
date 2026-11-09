"""Re-time the existing StreetGS checkpoint in the same allocation as EmerNeRF."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'third_party/street_gaussians'))
sys.argv = [sys.argv[0], '--config', str(ROOT/'third_party/street_gaussians/configs/experiments_waymo/waymo_val_181.yaml'),
            'source_path', str(ROOT/'data/processed/waymo/validation/181'),
            'model_path', str(ROOT/'outputs/checkpoints/waymo_val_181'), 'gpus', '[-1]', 'mode', 'evaluate', 'loaded_iter', '30000']
from lib.datasets.dataset import Dataset
from lib.models.scene import Scene
from lib.models.street_gaussian_model import StreetGaussianModel
from lib.models.street_gaussian_renderer import StreetGaussianRenderer
from lib.utils.general_utils import safe_state

safe_state(False)
with torch.no_grad():
    dataset = Dataset()
    model = StreetGaussianModel(dataset.scene_info.metadata)
    scene = Scene(gaussians=model, dataset=dataset)
    renderer = StreetGaussianRenderer()
    cameras = sorted(scene.getTestCameras(), key=lambda c:c.meta['frame'])
    timings = []
    for index,camera in enumerate(cameras):
        if index == 0:
            renderer.render(camera,model)
        torch.cuda.synchronize()
        start = time.perf_counter()
        renderer.render(camera,model)
        torch.cuda.synchronize()
        timings.append((time.perf_counter()-start)*1000)
    result = dict(method='StreetGS',scene='181',step=30000,gpu=torch.cuda.get_device_name(0),
                  test_frames=[int(c.meta['frame']) for c in cameras],per_view_ms=timings,mean_ms=float(np.mean(timings[1:])),
                  timing='synchronized RGB render, camera preparation and image IO excluded; one warmup; first measured view excluded')
    result['fps'] = 1000/result['mean_ms']
    output = ROOT/'outputs/renders/streetgs_181_matched'
    output.mkdir(parents=True,exist_ok=True)
    (output/'timing.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
