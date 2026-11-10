"""Compare exact nearest-neighbor metrics with a small full pairwise reference."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.splatad_metrics import chamfer

rng = np.random.default_rng(0)
a, b = rng.normal(size=(19, 3)), rng.normal(size=(31, 3))
distances = ((a[:, None] - b[None, :]) ** 2).sum(-1)
metrics = chamfer(a, b)
np.testing.assert_allclose(metrics['chamfer_l2_m2'], distances.min(1).mean() + distances.min(0).mean())
np.testing.assert_allclose(metrics['chamfer_target_normalized_m2'], (distances.min(1).sum() + distances.min(0).sum()) / len(b))
assert chamfer(a, a)['chamfer_l2_m2'] == 0
for invalid in [np.empty((0, 3)), np.full((1, 3), np.nan)]:
    try:
        chamfer(invalid, b)
    except AssertionError as error:
        assert 'Invalid cloud' in str(error)
    else:
        raise AssertionError('Invalid reconstruction was assigned a Chamfer score')
print('PASS: standard squared Chamfer and official target-normalized Chamfer match brute-force distances')
