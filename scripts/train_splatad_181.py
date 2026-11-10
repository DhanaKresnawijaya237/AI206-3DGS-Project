"""Run the official SplatAD model with the matched Waymo 181 sensor adapter."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.splatad_data import Waymo181Config
from nerf_scene import SCENES
from nerfstudio.configs.method_configs import method_configs
from nerfstudio.scripts.train import main

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('phase', choices=['pilot', 'full'])
parser.add_argument('--scene', choices=SCENES, default='181')
args = parser.parse_args()
config = deepcopy(method_configs['splatad'])
config.output_dir = ROOT / 'outputs/checkpoints'
config.experiment_name = f'splatad_waymo{args.scene}'
config.timestamp = args.phase
config.machine.seed = 0
config.vis = 'tensorboard'
config.viewer.quit_on_train_completion = True
config.max_num_iterations = 100 if args.phase == 'pilot' else 30000
config.pipeline.model.max_steps = config.max_num_iterations
config.steps_per_save = 5000
config.steps_per_eval_batch = config.steps_per_eval_image = config.steps_per_eval_all_images = 0
config.pipeline.calc_fid_steps = ()
config.logging.steps_per_log = 50
config.pipeline.datamanager.dataparser = Waymo181Config(data=ROOT / f'data/processed/splatad/{args.scene}', sequence=args.scene)
config.pipeline.datamanager.max_thread_workers = 8
config.pipeline.datamanager.camera_res_scale_factor = 1.
main(config)
