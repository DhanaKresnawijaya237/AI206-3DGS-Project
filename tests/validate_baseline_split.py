"""Check the actual upstream split and patched initialization loop before training."""
import ast
import json
from pathlib import Path

from lib.config import cfg
from lib.utils.data_utils import get_val_frames

manifest = json.loads(Path(f'data/splits/{cfg.exp_name}.json').read_text())
start, end = cfg.data.selected_frames
train, test = get_val_frames(end - start + 1, cfg.data.split_test, None)
assert [i + start for i in train] == manifest['train_frames']
assert [i + start for i in test] == manifest['test_frames']
assert train and test and not set(train) & set(test)
assert set(train) | set(test) == set(range(end - start + 1))
assert cfg.data.cameras == manifest['cameras'] and cfg.gpus == [-1]

# Exercise the real guard without loading the large point-cloud archive.
module = ast.parse(Path('third_party/street_gaussians/lib/utils/waymo_utils.py').read_text())
function = next(n for n in module.body if isinstance(n, ast.FunctionDef)
                and n.name == 'generate_dataparser_outputs')
loop = next(n for n in ast.walk(function) if isinstance(n, ast.For)
            and isinstance(n.target, ast.Tuple)
            and all(isinstance(e, ast.Name) for e in n.target.elts)
            and [e.id for e in n.target.elts] == ['i', 'frame'])
assert isinstance(loop.body[0], ast.If), 'Held-out initialization patch is missing'
loop.body = loop.body[:1] + ast.parse('seen.append(frame)').body
namespace = dict(tqdm=lambda value: value, start_frame=start, end_frame=end,
                 train_frames=set(train), seen=[])
exec(compile(ast.fix_missing_locations(ast.Module(body=[loop], type_ignores=[])),
             'initialization-loop', 'exec'), namespace)
assert namespace['seen'] == manifest['train_frames']
print(f'PASS: {len(train)} training frames, {len(test)} held-out frames; initialization excludes held-out RGB.')
