"""Run with the project environment on an allocated GPU compute node."""

import torch
import nvdiffrast.torch as dr
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from simple_knn._C import distCUDA2


def main():
    assert torch.cuda.is_available(), "A CUDA GPU is required"
    print(f"GPU: {torch.cuda.get_device_name()}; torch {torch.__version__}", flush=True)
    identity = torch.eye(4, device="cuda")
    torch.testing.assert_close(identity @ identity, identity)

    points = torch.tensor(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        dtype=torch.float32, device="cuda",
    )
    expected = torch.tensor([1, 5 / 3, 5 / 3, 5 / 3], device="cuda")
    torch.testing.assert_close(distCUDA2(points), expected)
    print("PASS: CUDA matrix multiplication and nearest-neighbor distances", flush=True)

    settings = GaussianRasterizationSettings(
        image_height=32, image_width=32, tanfovx=1.0, tanfovy=1.0,
        bg=torch.zeros(3, device="cuda"), scale_modifier=1.0,
        viewmatrix=identity, projmatrix=identity, sh_degree=0,
        campos=torch.zeros(3, device="cuda"), prefiltered=False, debug=True,
    )
    means = torch.tensor([[0.0, 0.0, 1.0]], device="cuda", requires_grad=True)
    opacity = torch.tensor([[0.7]], device="cuda", requires_grad=True)
    image, radii, depth, alpha, _ = GaussianRasterizer(settings)(
        means3D=means, means2D=torch.zeros_like(means, requires_grad=True),
        opacities=opacity,
        colors_precomp=torch.tensor([[0.2, 0.5, 0.8]], device="cuda"),
        scales=torch.full((1, 3), 0.1, device="cuda"),
        rotations=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda"),
    )
    assert image.shape == (3, 32, 32) and (radii > 0).all()
    assert all(torch.isfinite(value).all() for value in (image, depth, alpha))
    assert image.sum() > 0
    image.sum().backward()
    assert means.grad is not None and torch.isfinite(means.grad).all()
    assert opacity.grad is not None and torch.isfinite(opacity.grad).all()
    assert opacity.grad.abs().sum() > 0
    print("PASS: Gaussian rasterization forward and backward", flush=True)

    texture = torch.rand(1, 4, 4, 3, device="cuda", requires_grad=True)
    uv = torch.tensor([[[[0.5, 0.5]]]], device="cuda")
    sampled = dr.texture(texture, uv, filter_mode="linear")
    assert sampled.shape == (1, 1, 1, 3) and torch.isfinite(sampled).all()
    sampled.sum().backward()
    assert texture.grad is not None and torch.isfinite(texture.grad).all()
    assert texture.grad.abs().sum() > 0
    torch.cuda.synchronize()
    print("PASS: nvdiffrast texture sampling forward and backward", flush=True)


if __name__ == "__main__":
    main()
