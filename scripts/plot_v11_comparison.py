"""Compare isaac_v8, isaac_v10_mid and the isaac_v11 checkpoints from eval_v11_all.json.

One tall figure: the 1.0 m/s command is the main comparison (top, large panels)
and the 0.6 m/s command is the secondary comparison (bottom, smaller panels).
Both sections share the y range of each metric.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "outputs" / "v11_work"

# policy name, Okabe-Ito color, hatch (second cue besides color)
SERIES = (
    ("isaac_v8", "#0072B2", ""),
    ("isaac_v10_mid", "#E69F00", "///"),
    ("isaac_v11_mid", "#009E73", "..."),
    ("isaac_v11_best", "#D55E00", "xxx"),
    ("isaac_v11_latest", "#CC79A7", "\\\\\\"),
)
CASES = ("tote_0kg", "tote_2.5kg", "tote_2.5kg_push")
CASE_LABELS = ("0 kg tote", "2.5 kg tote", "2.5 kg tote + push")
SECTIONS = (
    ("1mps", "Main comparison: 1.0 m/s command"),
    ("0.6mps", "Secondary comparison: 0.6 m/s command"),
)
# key, sign, value format, panel title, y label
PANELS = (
    ("distance_x_m", 1, "{:.2f}", "Forward distance (higher is farther)", "Distance [m]"),
    ("max_abs_yaw_deg", 1, "{:.0f}", "Max heading deviation (lower is straighter)", "Heading deviation [deg]"),
    ("action_delta_rms", 1, "{:.3f}", "Action-change RMS (lower is smoother)", "RMS change between steps"),
    ("symmetry_rad", 1, "{:.3f}", "Symmetry: half-period mirror error (lower is better)", "Mirror error [rad]"),
    ("mean_pitch_deg", -1, "{:.1f}", "Mean backward lean (negated pitch, 0 is upright)",
     "Lean [deg], positive = backward"),
    ("stance_foot_tilt_deg", 1, "{:.1f}", "Stance foot tilt (lower is flatter)", "Mean tilt [deg]"),
    ("reference_tracking_rmse_aligned_deg", 1, "{:.1f}", "Reference tracking RMSE, phase aligned (lower is closer)",
     "RMSE to full walk cycle [deg]"),
    ("mean_knee_deg", 1, "{:.1f}", "Mean knee angle (larger is more bent)", "Knee flexion [deg]"),
)


def y_limits(data, key, sign):
    """Shared range for one metric over both speeds, with room for the bar labels."""
    values = [
        sign * data[name][speed][case][key]
        for name, _, _ in SERIES for speed, _ in SECTIONS for case in CASES
        if data[name][speed][case][key] is not None
    ]
    low, high = min(0.0, min(values)), max(0.0, max(values))
    span = high - low
    return (low - 1.0 * span if low < 0 else 0.0), (high + 0.85 * span if high > 0 else 0.05 * span)


def draw_panel(ax, data, speed, panel):
    key, sign, fmt, title, ylabel = panel
    x = np.arange(len(CASES))
    width = 0.84 / len(SERIES)
    for i, (name, color, hatch) in enumerate(SERIES):
        offset = (i - (len(SERIES) - 1) / 2) * width
        for j, case in enumerate(CASES):
            metrics = data[name][speed][case]
            fell = metrics["fell_at_s"] is not None
            value = metrics[key]
            if value is None:
                ax.text(x[j] + offset, 0, "n/a", ha="center", va="bottom", fontsize=8, rotation=90)
                continue
            value *= sign
            ax.bar(x[j] + offset, value, width * 0.9, color=color, hatch=hatch,
                   edgecolor="black" if fell else "white", linewidth=1.8 if fell else 0.6,
                   linestyle="--" if fell else "-")
            label = fmt.format(value) + (f"  FELL {metrics['fell_at_s']:.2f} s" if fell else "")
            ax.annotate(label, (x[j] + offset, value), xytext=(0, 3 if value >= 0 else -3),
                        textcoords="offset points", ha="center", va="bottom" if value >= 0 else "top",
                        rotation=90, fontsize=8, color="#222222", fontweight="bold" if fell else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels(CASE_LABELS)
    ax.set_ylim(*y_limits(data, key, sign))
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_ylabel(ylabel, fontsize=9)
    ax.axhline(0.0, color="#444444", linewidth=0.8)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    data = json.loads((WORK / "eval_v11_all.json").read_text())

    fig = plt.figure(figsize=(17, 29), layout="constrained")
    header, main_fig, second_fig = fig.subfigures(3, 1, height_ratios=(1.6, 15.5, 12))
    header.text(0.5, 0.82, "Isaac Lab v11 walking-reference policy in CPU MuJoCo",
                ha="center", va="center", fontsize=20, fontweight="bold")
    handles = [Patch(facecolor=color, hatch=hatch, edgecolor="white", label=name) for name, color, hatch in SERIES]
    handles.append(Patch(facecolor="white", edgecolor="black", linestyle="--", linewidth=1.8, label="fell (see label)"))
    header.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 0.48), ncol=len(handles),
                  frameon=False, fontsize=11)
    header.text(0.5, 0.14, "6 s rollouts. For runs that fell, every metric covers only the time before the fall, "
                "so it is not comparable with a full run.", ha="center", va="center", fontsize=11)

    for section, (speed, heading) in zip((main_fig, second_fig), SECTIONS):
        section.suptitle(heading, fontsize=16, fontweight="bold")
        for ax, panel in zip(section.subplots(4, 2).flat, PANELS):
            draw_panel(ax, data, speed, panel)

    out = WORK / "phase2b_v11_comparison.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
