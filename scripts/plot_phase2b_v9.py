"""Compare Isaac Lab v8 and v9 gait quality in the MuJoCo warehouse."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"isaac_v8": "#CC79A7", "isaac_v9_mid": "#0072B2", "mjx_dr": "#E69F00"}
LABELS = {"isaac_v8": "Isaac Lab v8", "isaac_v9_mid": "Isaac Lab v9 (mid)", "mjx_dr": "MJX with domain randomization"}
ORDER = ["mjx_dr", "isaac_v8", "isaac_v9_mid"]
CASES = ["tote_0kg", "tote_2.5kg", "tote_2.5kg_push"]
CASE_LABELS = ["0 kg tote", "2.5 kg tote", "2.5 kg tote + push"]


def grouped_bars(ax, data, key, ylabel, title):
    x = np.arange(len(CASES))
    width = 0.24
    for i, name in enumerate(ORDER):
        vals = [data[name][case][key] for case in CASES]
        bars = ax.bar(x + (i - 1) * width, vals, width, color=COLORS[name], label=LABELS[name])
        for bar in bars:
            height = bar.get_height()
            text = f"{height:.2f}" if abs(height) < 10 else f"{height:.0f}"
            ax.text(bar.get_x() + bar.get_width() / 2, height, text, ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(CASE_LABELS)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, max(ax.get_ylim()[1] * 1.2, 0.1))
    ax.grid(axis="y", alpha=0.3)


def main():
    data = json.loads((ROOT / "outputs" / "phase2b_v9_comparison.json").read_text())
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.0))
    grouped_bars(axes[0, 0], data, "distance_x_m", "Forward distance in 6 s [m]", "Forward progress")
    grouped_bars(axes[0, 1], data, "max_abs_yaw_deg", "Maximum heading deviation [deg]", "Heading deviation")
    grouped_bars(axes[0, 2], data, "action_delta_rms", "RMS action change between steps", "Action smoothness")
    grouped_bars(axes[1, 0], data, "symmetry_rad", "Half-period mirror error [rad]", "Left-right symmetry")
    grouped_bars(axes[1, 1], data, "stance_foot_tilt_deg", "Mean stance foot tilt [deg]", "Foot tilt during stance")
    grouped_bars(axes[1, 2], data, "mean_knee_deg", "Mean knee angle [deg]", "Knee bend")
    axes[0, 0].legend(loc="upper right", fontsize=7)
    fig.suptitle("Unitree G1 tote carry: Isaac Lab v9 gait rewards compared with v8")
    fig.tight_layout()
    out = ROOT / "outputs" / "phase2b_isaac_v9_comparison.png"
    fig.savefig(out, dpi=130)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
