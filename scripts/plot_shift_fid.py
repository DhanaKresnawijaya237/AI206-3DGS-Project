"""Plot matched FID differences from the archived Waymo evaluation."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    reports = Path(__file__).resolve().parents[1] / "reports"
    data = json.loads((reports / "novel_views.json").read_text())
    ids = data["scene_ids"]
    x = np.arange(len(ids))
    fig, ax = plt.subplots(figsize=(7.2, 2.75), layout="constrained")
    ax.axhline(0, linewidth=0.9, color="#404958")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce3e9", linewidth=0.6)
    for shift, offset, color in [("2", -0.19, "#346396"), ("3", 0.19, "#138174")]:
        rows = [data["per_scene"][s]["shifts"][shift] for s in ids]
        gain = [r["control"]["fid"] - r["enhanced"]["fid"] for r in rows]
        bars = ax.bar(x + offset, gain, 0.36, color=color, label=f"{shift} m")
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    ax.set_xticks(x, ids)
    ax.set_ylim(-11, 40)
    ax.set_ylabel("FID reduction (points)")
    ax.legend(ncol=2, loc="upper center", frameon=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(reports / "latex/figures/shift_fid.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
