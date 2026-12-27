"""Compare Isaac Lab v6 and v8 with the MJX policies on progress, heading and smoothness."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COLORS = {
    "mjx_dr": "#0072B2",
    "mjx_no_dr": "#D55E00",
    "isaac_v6": "#009E73",
    "isaac_v8_mid": "#CC79A7",
}
LABELS = {
    "mjx_dr": "MJX with domain randomization",
    "mjx_no_dr": "MJX without domain randomization",
    "isaac_v6": "Isaac Lab v6",
    "isaac_v8_mid": "Isaac Lab v8 (mid)",
}
ORDER = ["mjx_dr", "mjx_no_dr", "isaac_v6", "isaac_v8_mid"]
CASES = ["tote_0kg", "tote_2.5kg", "tote_2.5kg_push"]
CASE_LABELS = ["0 kg tote", "2.5 kg tote", "2.5 kg tote + push"]


def grouped_bars(ax, data, key, ylabel, title):
    x = np.arange(len(CASES))
    width = 0.18
    for i, name in enumerate(ORDER):
        vals = [data[name][case][key] for case in CASES]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, color=COLORS[name], label=LABELS[name])
        for bar, case in zip(bars, CASES):
            fell = data[name][case]["fell_at_s"]
            text = "fell" if fell is not None else (f"{bar.get_height():.2f}" if bar.get_height() < 10 else f"{bar.get_height():.0f}")
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), text, ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(CASE_LABELS)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
    ax.grid(axis="y", alpha=0.3)


def main():
    data = json.loads((ROOT / "outputs" / "phase2b_v8_comparison.json").read_text())
    training = json.loads((ROOT / "outputs" / "isaac_v8_training.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))

    steps = np.array([h["steps"] for h in training["history"]]) / 1e6
    returns = np.array([h["episode_return"] for h in training["history"]], dtype=float)
    axes[0, 0].plot(steps, returns, color=COLORS["isaac_v8_mid"], linewidth=1.6, label="Episode return")
    axes[0, 0].axvline(350 * 4096 * 24 / 1e6, color="#444444", linestyle="--", linewidth=1.0, label="Mid checkpoint")
    axes[0, 0].set_xlabel("Environment steps [millions]")
    axes[0, 0].set_ylabel("Episode return")
    axes[0, 0].set_title("Isaac Lab v8 training")
    ax2 = axes[0, 0].twinx()
    vel = np.array([h["velocity_error"] for h in training["history"]], dtype=float)
    ax2.plot(steps, vel, color="#E69F00", linewidth=1.2, label="Velocity error")
    ax2.set_ylabel("Logged velocity error [m/s]")
    h1, l1 = axes[0, 0].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[0, 0].legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    axes[0, 0].grid(alpha=0.3)

    grouped_bars(axes[0, 1], data, "distance_x_m", "Forward distance in 6 s [m]", "Forward progress in the MuJoCo warehouse")
    grouped_bars(axes[1, 0], data, "max_abs_yaw_deg", "Maximum heading deviation [deg]", "Heading deviation in MuJoCo")
    grouped_bars(axes[1, 1], data, "action_delta_rms", "RMS action change between steps", "Action smoothness in MuJoCo")
    axes[0, 1].legend(loc="upper right", fontsize=7)

    fig.suptitle("Unitree G1 tote carry: Isaac Lab smoothness update and zero-shot MuJoCo comparison")
    fig.tight_layout()
    out = ROOT / "outputs" / "phase2b_isaac_v8_comparison.png"
    fig.savefig(out, dpi=130)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
