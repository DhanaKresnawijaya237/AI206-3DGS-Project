"""Exercise the actual patched error-buffer update without importing CUDA extensions."""
import ast
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Dict

import numpy as np
import torch
from torch import Tensor

source=Path('third_party/EmerNeRF/datasets/base/pixel_source.py')
tree=ast.parse(source.read_text())
cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ScenePixelSource')
function=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='update_pixel_error_maps')
scope=dict(torch=torch,np=np,Dict=Dict,Tensor=Tensor,logger=logging.getLogger())
exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),'exec'),scope)
sample=SimpleNamespace(pixel_error_maps=torch.zeros(4,2,2),device=torch.device('cpu'))
payload={'gt_rgbs':[np.ones((2,2,3)),np.ones((2,2,3))*2],'rgbs':[np.zeros((2,2,3)),np.zeros((2,2,3))]}
scope['update_pixel_error_maps'](sample,payload,image_indices=[0,2])
assert sample.pixel_error_buffered
assert sample.pixel_error_maps[1].sum()==0 and sample.pixel_error_maps[3].sum()==0
assert sample.pixel_error_maps[2].sum()==4
assert torch.isfinite(sample.pixel_error_maps).all()
scope['update_pixel_error_maps'](sample,{'gt_rgbs':payload['rgbs'],'rgbs':payload['rgbs']},image_indices=[0,2])
assert torch.isfinite(sample.pixel_error_maps).all() and sample.pixel_error_maps.sum()==0
print('PASS: training-only image-error normalization and held-out exclusion')
