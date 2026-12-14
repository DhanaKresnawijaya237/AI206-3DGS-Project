"""Render the report panels from the original evaluation and editing outputs."""
import argparse
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--dest', type=Path, default=root / 'reports/latex/figures')
parser.add_argument('--assets', type=Path, help='Optional exported <scene>_<frame>_<method>.png files')
args = parser.parse_args()
figures = args.dest
figures.mkdir(parents=True, exist_ok=True)


def source(scene, frame, key):
    if args.assets:
        return args.assets / f'{scene}_{frame:03d}_{key}.png'
    reference = root / f'outputs/checkpoints/waymo_val_{scene}/test/ours_30000'
    return {
        'gt': reference / f'{frame:06d}_0_gt.png',
        'streetgs': reference / f'{frame:06d}_0_rgb.png',
        'emernerf': root / f'outputs/renders/emernerf_{scene}/{frame:06d}_0_rgb.png',
        'splatad': root / f'outputs/renders/splatad_{scene}/full/{frame:06d}_rgb.png',
    }[key]


plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
    'axes.spines.right': False, 'pdf.fonttype': 42, 'savefig.facecolor': 'white'})
names = ['Ground truth', 'StreetGS', 'EmerNeRF', 'SplatAD']
keys = ['gt', 'streetgs', 'emernerf', 'splatad']
fig, axes = plt.subplots(2, 2, figsize=(7, 4.9), layout='constrained')
for ax, name, key in zip(axes.flat, names, keys):
    ax.imshow(Image.open(source('181', 56, key)))
    ax.set_title(name, fontsize=10, loc='left', pad=3); ax.axis('off')
fig.savefig(figures / 'rgb_181.png', dpi=240); plt.close(fig)

fig, axes = plt.subplots(1, 4, figsize=(7, 1.45), layout='constrained')
for ax, name, key in zip(axes, names, keys):
    image = Image.open(source('134', 150, key))
    assert image.size == (1600, 1066)
    ax.imshow(image.crop((410, 435, 1040, 810)))
    ax.set_title(name, fontsize=9, loc='left', pad=3); ax.axis('off')
fig.savefig(figures / 'vehicle_134.png', dpi=280); plt.close(fig)

shutil.copyfile(root / 'outputs/renders/editing/waymo_181/clip/detail_000056.png',
                figures / 'editing_181.png')

data = np.load(root / 'outputs/renders/splatad_181/full/000160_lidar.npz')
fig, axes = plt.subplots(1, 2, figsize=(7, 3.45), layout='constrained', sharex=True, sharey=True)
for ax, key, title in zip(axes, ['target', 'prediction'], ['Ground truth', 'SplatAD prediction']):
    cloud = data[key]
    assert cloud.ndim == 2 and cloud.shape[1] == 3 and np.isfinite(cloud).all()
    shown = cloud[::10]
    scatter = ax.scatter(shown[:, 0], shown[:, 1], c=shown[:, 2], s=.6, cmap='viridis',
                         vmin=-3, vmax=5, rasterized=True)
    ax.set(xlim=(-80, 80), ylim=(-80, 80), aspect='equal', xlabel='Sensor x (m)', title=title)
    ax.grid(alpha=.15)
axes[0].set_ylabel('Sensor y (m)')
fig.colorbar(scatter, ax=axes, shrink=.8, label='Height (m)', pad=.02)
fig.savefig(figures / 'lidar_181.pdf'); plt.close(fig)
