"""Plot the Isaac Lab training curve and the zero-shot MuJoCo sim-to-sim comparison."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"mjx_dr": "#0072B2", "mjx_no_dr": "#D55E00", "isaac_sim2sim": "#009E73"}
LABELS = {
    "mjx_dr": "MJX with domain randomization",
    "mjx_no_dr": "MJX without domain randomization",
    "isaac_sim2sim": "Isaac Lab (zero-shot)",
}
CASES = ["tote_0kg", "tote_2.5kg", "tote_2.5kg_push"]
CASE_LABELS = ["0 kg tote", "2.5 kg tote", "2.5 kg tote + push"]


def smooth(values, window=10):
    values = np.asarray(values, dtype=float)
    out = np.copy(values)
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1):i + 1]
        chunk = chunk[np.isfinite(chunk)]
        out[i] = chunk.mean() if len(chunk) else np.nan
    return out


def main():
    training = json.loads((ROOT / "outputs" / "phase2b_isaac_training.json").read_text())
    verification = json.loads((ROOT / "outputs" / "phase2b_sim2sim_verification.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    steps = np.array([h["steps"] for h in training["history"]]) / 1e6
    color = COLORS["isaac_sim2sim"]

    for ax, key, ylabel in (
        (axes[0, 0], "episode_return", "Episode return"),
        (axes[0, 1], "episode_length", "Episode length [control steps]"),
    ):
        vals = np.array([h[key] for h in training["history"]], dtype=float)
        ax.plot(steps, vals, color=color, alpha=0.25, linewidth=0.8)
        ax.plot(steps, smooth(vals), color=color, linewidth=2.0, label="Isaac Lab PPO")
        ax.set_xlabel("Environment steps [millions]")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(loc="upper left")
    axes[0, 1].axhline(1000, color="#666666", linestyle="--", linewidth=1.0, label="Episode timeout")
    axes[0, 1].legend(loc="lower right")

    x = np.arange(len(CASES))
    width = 0.26
    names = ("mjx_dr", "mjx_no_dr", "isaac_sim2sim")
    for ax, key, ylabel, title in (
        (axes[1, 0], "distance_x_m", "Forward distance in 6 s [m]", "Forward progress in the MuJoCo warehouse"),
        (axes[1, 1], "max_abs_yaw_deg", "Maximum heading deviation [deg]", "Straight-line heading deviation in MuJoCo"),
    ):
        for i, name in enumerate(names):
            vals = [verification[name][c][key] for c in CASES]
            bars = ax.bar(x + (i - 1) * width, vals, width, color=COLORS[name], label=LABELS[name])
            for b, c in zip(bars, CASES):
                fell = verification[name][c]["fell_at_s"]
                note = "fell" if fell is not None else f"{b.get_height():.2f}" if key == "distance_x_m" else f"{b.get_height():.0f}"
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, note, ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(CASE_LABELS)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
        ax.grid(axis="y", alpha=0.3)
    axes[1, 0].legend(loc="upper left", fontsize=8)

    fig.suptitle("Unitree G1 tote-carry locomotion: Isaac Lab training and zero-shot sim-to-sim in MuJoCo")
    fig.tight_layout()
    out = ROOT / "outputs" / "phase2b_isaac_sim2sim.png"
    fig.savefig(out, dpi=130)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
