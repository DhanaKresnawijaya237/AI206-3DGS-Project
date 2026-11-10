"""Exact CPU nearest-neighbor metrics without a quadratic pairwise-distance matrix."""
import numpy as np
from scipy.spatial import cKDTree


def chamfer(prediction, target):
    prediction, target = np.asarray(prediction), np.asarray(target)
    assert prediction.ndim == target.ndim == 2 and prediction.shape[1] == target.shape[1] == 3
    assert len(prediction) and len(target) and np.isfinite(prediction).all() and np.isfinite(target).all(), (
        f'Invalid cloud: prediction={len(prediction)}, target={len(target)}, '
        f'prediction_finite={np.isfinite(prediction).all()}, target_finite={np.isfinite(target).all()}')
    forward = cKDTree(target).query(prediction, workers=8)[0] ** 2
    backward = cKDTree(prediction).query(target, workers=8)[0] ** 2
    return dict(chamfer_l2_m2=float(forward.mean() + backward.mean()),
                chamfer_target_normalized_m2=float((forward.sum() + backward.sum()) / len(target)))
