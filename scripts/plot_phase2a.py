"""Plot Phase 2A MJX training curves and warehouse verification results."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"mjx_dr": "#0072B2", "mjx_no_dr": "#D55E00"}
LABELS = {"mjx_dr": "mjx_dr (load, friction, pushes)", "mjx_no_dr": "mjx_no_dr (nominal)"}


def smooth(values, window=10):
    values = np.asarray(values, dtype=float)
    out = np.copy(values)
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1):i + 1]
        chunk = chunk[np.isfinite(chunk)]
        out[i] = chunk.mean() if len(chunk) else np.nan
    return out


def main():
    training = json.loads((ROOT / "outputs" / "phase2a_mjx_training.json").read_text())
    verification = json.loads((ROOT / "outputs" / "phase2a_mjx_verification.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    panels = [
        (axes[0, 0], "episode_return", "Episode return"),
        (axes[0, 1], "episode_length", "Episode length [control steps]"),
        (axes[1, 0], "velocity_error", "Mean velocity tracking error [m/s]"),
    ]
    for ax, key, ylabel in panels:
        for name, run in training.items():
            steps = np.array([h["steps"] for h in run["history"]]) / 1e6
            vals = np.array([h[key] for h in run["history"]], dtype=float)
            ax.plot(steps, vals, color=COLORS[name], alpha=0.25, linewidth=0.8)
            ax.plot(steps, smooth(vals), color=COLORS[name], linewidth=2.0, label=LABELS[name])
        ax.set_xlabel("Environment steps [millions]")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(loc="upper left")

    ax = axes[1, 1]
    cases = ["tote_0kg", "tote_2.5kg", "tote_2.5kg_push"]
    case_labels = ["0 kg tote", "2.5 kg tote", "2.5 kg tote + push"]
    width = 0.36
    x = np.arange(len(cases))
    for i, name in enumerate(("mjx_dr", "mjx_no_dr")):
        dist = [verification[name][c]["distance_x_m"] for c in cases]
        bars = ax.bar(x + (i - 0.5) * width, dist, width, color=COLORS[name], label=LABELS[name])
        for b, c in zip(bars, cases):
            yaw = verification[name][c]["final_yaw_deg"]
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"yaw {yaw:.0f} deg",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(case_labels)
    ax.set_ylabel("Forward distance in 6 s [m]")
    ax.set_title("Warehouse closed-loop verification (MuJoCo CPU, ONNX)")
    ax.set_ylim(0, max(2.0, ax.get_ylim()[1] * 1.15))
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left")

    fig.suptitle("Unitree G1 lower-body PPO locomotion in MJX: domain randomization ablation")
    fig.tight_layout()
    out = ROOT / "outputs" / "phase2a_mjx_training.png"
    fig.savefig(out, dpi=130)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
