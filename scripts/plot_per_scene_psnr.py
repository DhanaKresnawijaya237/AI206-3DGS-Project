"""Rebuild reports/latex/figures/per_scene_psnr.pdf. Requires matplotlib."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from report_tables import METHODS, ROOT, load

COLORS = {'StreetGS': '#2563a6', 'EmerNeRF': '#ca7024', 'SplatAD': '#25865a'}
HATCHES = {'StreetGS': '', 'EmerNeRF': '////', 'SplatAD': ''}  # orange and green are close for color-blind readers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/latex/figures/per_scene_psnr.pdf')
    output = parser.parse_args().output
    scenes = load('reports/three_method_comparison.json')['scenes']
    figure, axis = plt.subplots(figsize=(7, 2.8), layout='constrained')
    for i, method in enumerate(METHODS):
        axis.bar([x + (i - 1) * 0.25 for x in range(len(scenes))], [s['methods'][method]['PSNR'] for s in scenes],
                 width=0.23, color=COLORS[method], hatch=HATCHES[method], edgecolor='white', linewidth=0, label=method)
    axis.set_xticks(range(len(scenes)), [s['scene'] for s in scenes])
    axis.set(xlabel='Waymo scene', ylabel='PSNR (dB)', ylim=(0, 45))
    axis.grid(axis='y', color='#e6e6e6', linewidth=0.6)
    axis.set_axisbelow(True)
    axis.spines[['top', 'right']].set_visible(False)
    axis.legend(ncol=3, frameon=False, loc='upper center')
    figure.savefig(output)
    print('wrote', output)


if __name__ == '__main__':
    main()
