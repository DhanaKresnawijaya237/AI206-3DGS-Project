"""Rigid-actor adaptation of Wei et al., EMD (ICCV 2025), Sec. 4.2.2.

The existing StreetGS pose and Fourier appearance remain the base prediction.
We interpolate actor-local temporal codes and predict residuals at one or two
resolutions. Each vehicle moves as a rigid body, even in the appearance variant.
"""

import torch
from torch import nn


CODE_DIM = 8


class MotionScale(nn.Module):
    def __init__(self, actors, stride, amplitude, appearance):
        super().__init__()
        self.codes = nn.ParameterDict()
        for key, meta in actors.items():
            duration = meta["end_frame"] - meta["start_frame"]
            count = max(2, 1 + (duration + stride - 1) // stride)
            self.codes[str(key)] = nn.Parameter(torch.randn(int(count), CODE_DIM) * 0.05)
        self.pose = nn.Linear(2 * CODE_DIM, 4, bias=False)
        self.color = nn.Linear(2 * CODE_DIM, 3, bias=False) if appearance else None
        nn.init.zeros_(self.pose.weight)
        if appearance:
            nn.init.zeros_(self.color.weight)
        # Bounds in metres and radians. Start exactly at the baseline.
        self.register_buffer("bounds", torch.tensor([1., 1., 1., 0.25]) * amplitude)

    def forward(self, actor, frame):
        table = self.codes[str(actor.track_id)]
        t = (frame - actor.start_frame) / max(1, actor.end_frame - actor.start_frame)
        x = min(max(float(t), 0.), 1.) * (len(table) - 1)
        i = min(int(x), len(table) - 2)
        time = torch.lerp(table[i], table[i + 1], x - i)
        z = actor.motion_code
        # Pool before the linear pose head to avoid per-point pose tensors.
        pooled = z.sum(0) / max(1, len(z))
        pose = self.pose(torch.cat((pooled, time))).tanh() * self.bounds
        color = None
        if self.color is not None:
            features = torch.cat((z, time.expand_as(z)), dim=-1)
            color = 0.1 * self.color(features).tanh()
        return pose, color


class MotionRefinement(nn.Module):
    def __init__(self, actors, variant):
        super().__init__()
        if variant not in ("coarse", "dual", "full"):
            raise ValueError(variant)
        appearance = variant == "full"
        self.scales = nn.ModuleList([MotionScale(actors, 12, 0.5, appearance)])
        if variant != "coarse":
            self.scales.append(MotionScale(actors, 3, 0.1, appearance))

    def forward(self, actor, frame):
        outputs = [scale(actor, frame) for scale in self.scales]
        poses = torch.stack([pose for pose, _ in outputs])
        penalty = poses.square().mean()
        actor.color_delta = None
        if outputs[0][1] is not None and len(actor.motion_code):
            colors = torch.stack([color for _, color in outputs])
            actor.color_delta = colors.sum(0).unsqueeze(1)
            penalty = penalty + colors.square().mean()
        # Both rotations are about the vehicle's yaw axis.
        return poses.sum(0), penalty


def local_smoothness(actor, step):
    """Sample anchors deterministically and recompute neighbors after densification."""
    xyz = actor.get_xyz.detach()
    z = actor.motion_code
    if len(z) < 2:
        return z.sum() * 0
    idx = (torch.arange(min(32, len(z)), device=z.device) + step * 37) % len(z)
    distances = torch.cdist(xyz[idx], xyz)
    distances.scatter_(1, idx[:, None], float("inf"))
    dist, neighbor = distances.topk(min(20, len(z) - 1), largest=False)
    difference = (z[idx, None] - z[neighbor]).norm(dim=-1)
    # StreetGS actor coordinates are in metres. Use a 5 cm length scale.
    return (torch.exp(-20 * dist) * difference).mean()
