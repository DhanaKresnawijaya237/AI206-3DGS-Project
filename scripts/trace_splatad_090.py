"""Repeat the unchanged scene 090 experiment with first-failure diagnostics."""
import json
import runpy
import sys
from pathlib import Path
import torch
from nerfstudio.engine.trainer import Trainer
from nerfstudio.engine.optimizers import Optimizers
from nerfstudio.models.splatad import SplatADModel
from gsplat.strategy.mcmc import MCMCStrategy
import nerfstudio.scripts.train as train_module

root = Path.cwd()
state = {'step': -1}
destination = root / 'outputs/logs/splatad-benchmark/recovery/090_first_failure.json'
destination.parent.mkdir(parents=True, exist_ok=True)
assert not destination.exists(), 'Preserve previous diagnostic evidence'

def fail(stage, details):
    if not destination.exists():
        destination.write_text(json.dumps(dict(step=state['step'], stage=stage, details=details), indent=2) + '\n')
        print('FIRST FAILURE', destination.read_text(), flush=True)
        if 'trainer' in state:
            state['trainer'].save_checkpoint(state['step'])
    raise RuntimeError(f"Nonfinite at step {state['step']}: {stage}")

def check(stage, tensors):
    bad = []
    for name, tensor in tensors:
        if tensor is not None and not torch.isfinite(tensor).all():
            bad.append(dict(name=name, shape=list(tensor.shape), nonfinite=int((~torch.isfinite(tensor)).sum())))
    if bad:
        fail(stage, bad)

native_iteration = Trainer.train_iteration
def iteration(self, step):
    state.update(step=step, trainer=self)
    # Collect the forward stack when approaching the original failure window.
    with torch.autograd.detect_anomaly(check_nan=True) if step >= 22000 else torch.autograd.set_detect_anomaly(False):
        try:
            return native_iteration(self, step)
        except RuntimeError as error:
            if not destination.exists():
                fail('train_iteration exception; see forward/backward stack in trace log', str(error))
            raise
Trainer.train_iteration = iteration

native_loss = SplatADModel.get_loss_dict
def loss(self, *args, **kwargs):
    result = native_loss(self, *args, **kwargs)
    check('forward loss', result.items())
    return result
SplatADModel.get_loss_dict = loss

native_step = Optimizers.optimizer_scaler_step_some
def optimizer_step(self, scaler, groups):
    check('gradients before optimizer', ((f'{g}/{i}', p.grad) for g in groups for i, p in enumerate(self.parameters[g])))
    result = native_step(self, scaler, groups)
    check('parameters after optimizer', ((f'{g}/{i}', p) for g in groups for i, p in enumerate(self.parameters[g])))
    return result
Optimizers.optimizer_scaler_step_some = optimizer_step

def strategy_wrapper(original, name):
    def wrapped(self, params, *args, **kwargs):
        result = original(self, params, *args, **kwargs)
        check(name, params.items())
        return result
    return wrapped
for name in ['_relocate_gs', '_add_new_gs', 'step_post_backward']:
    setattr(MCMCStrategy, name, strategy_wrapper(getattr(MCMCStrategy, name), 'MCMC ' + name))

# Validate the diagnostic guard without touching a model or writing a failure.
check('self-check', [('finite', torch.tensor([0., 1.]))])
assert not torch.isfinite(torch.tensor(float('nan')))
native_main = train_module.main
def main(config):
    config.timestamp = 'diagnostic-first-failure'
    assert not config.get_base_dir().exists(), 'Never overwrite a prior run'
    config.save_only_latest_checkpoint = False
    return native_main(config)
train_module.main = main
sys.argv = ['scripts/train_splatad_181.py', 'full', '--scene', '090']
sys.path.insert(0, str(root / 'scripts'))
runpy.run_path(str(root / 'scripts/train_splatad_181.py'), run_name='__main__')
