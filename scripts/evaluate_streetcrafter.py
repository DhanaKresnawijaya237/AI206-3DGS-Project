"""Paired lane-shift evaluation on StreetCrafter's encoded FRONT videos."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from pytorch_fid.inception import InceptionV3


def frames(path):
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise OSError(path)
        while True:
            ok, frame = video.read()
            if not ok:
                break
            yield frame
    finally:
        video.release()


@torch.inference_mode()
def features(model, path, device):
    batch, outputs = [], []
    for frame in frames(path):
        batch.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if len(batch) == 8:
            outputs.append(embed(model, batch, device))
            batch.clear()
    if batch:
        outputs.append(embed(model, batch, device))
    return np.concatenate(outputs).astype(np.float64)


def embed(model, batch, device):
    images = torch.from_numpy(np.stack(batch)).to(device).permute(0, 3, 1, 2)
    return model(images.float() / 255)[0].flatten(1).cpu().numpy()


def fid(x, y):
    """Exact sample FID via the nuclear norm of the centered cross-Gram matrix."""
    delta = x.mean(0) - y.mean(0)
    a = (x - x.mean(0)) / np.sqrt(len(x) - 1)
    b = (y - y.mean(0)) / np.sqrt(len(y) - 1)
    cross = np.linalg.svd(a @ b.T, compute_uv=False).sum()
    return float(delta @ delta + (a*a).sum() + (b*b).sum() - 2*cross)


def warp_error(prev, cur, grid, estimator):
    gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (prev, cur)]
    forward = estimator.calc(*gray, None)
    backward = estimator.calc(*gray[::-1], None)
    xy = grid + forward
    cycle = forward + cv2.remap(backward, xy, None, cv2.INTER_LINEAR)
    valid = (xy >= 0).all(2) & (xy <= grid[-1, -1]).all(2)
    valid &= np.linalg.norm(cycle, axis=2) <= 1.0
    warped = cv2.remap(cur, xy, None, cv2.INTER_LINEAR)
    return cv2.absdiff(prev, warped).mean(2) / 255, valid


def temporal(paths, count):
    size = (640, 428)
    grid = np.stack(np.meshgrid(*[np.arange(n, dtype=np.float32) for n in size]), axis=-1)
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    rows = []
    for i, pair in enumerate(zip(*(frames(p) for p in paths.values()))):
        current = [cv2.resize(im, size, interpolation=cv2.INTER_AREA) for im in pair]
        if i:
            results = [warp_error(a, b, grid, estimator) for a, b in zip(previous, current)]
            mask = results[0][1] & results[1][1]
            if not mask.any():
                raise ValueError(f"No shared valid pixels at frame {i}")
            row = {"frame": i, "coverage": float(mask.mean())}
            for name, (error, _) in zip(paths, results):
                row[name] = float(error[mask].mean())
            rows.append(row)
        previous = current
    if len(rows) != count - 1:
        raise ValueError("Incomplete video")
    return rows


def main():
    cv2.setNumThreads(2)
    root = Path(__file__).resolve().parents[1] / "outputs"
    runs = {"control": root / "checkpoints/streetcrafter_control_090",
            "streetcrafter": root / "checkpoints/streetcrafter_090"}
    refs = [p / "trajectory/ours_30000/color_gt.mp4" for p in runs.values()]
    if refs[0].read_bytes() != refs[1].read_bytes():
        raise ValueError("Real camera references differ")
    report = {"scene": "090", "reference": "FRONT 0-102, color_gt.mp4",
              "fid": "pytorch-fid 0.3.0 pool3, 2048 features",
              "temporal": "DIS medium, 640x428, shared <=1px cycle error, RGB MAE [0,1]",
              "shifts": {}}
    target = root / "metrics/streetcrafter_090.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = InceptionV3([3]).to(device).eval()
    reference = features(model, refs[0], device)
    if reference.shape != (103, 2048) or abs(fid(reference, reference)) > 1e-6:
        raise ValueError("Unexpected reference features or nonzero self-FID")
    for shift in ("2.0", "3.0"):
        paths = {k: p / "novel_view/test" / shift / "color.mp4" for k, p in runs.items()}
        pairs = temporal(paths, len(reference))
        result = {"pairs": pairs, "mean_coverage": np.mean([r["coverage"] for r in pairs])}
        for name, path in paths.items():
            x = features(model, path, device)
            if x.shape != reference.shape:
                raise ValueError(path)
            result[name] = {"fid": fid(reference, x),
                            "warp_mae": np.mean([r[name] for r in pairs])}
            print(shift, name, result[name], flush=True)
        report["shifts"][shift] = result
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
