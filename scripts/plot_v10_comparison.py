"""Compare the Isaac Lab v8 and v10 walking-reference policies from eval_v10.json."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "outputs" / "v10_work"

# policy name, legend label, Okabe-Ito color, hatch (second cue besides color)
SERIES = (
    ("isaac_v8", "isaac_v8", "#0072B2", ""),
    ("isaac_v10_mid", "isaac_v10_mid", "#D55E00", "///"),
    ("isaac_v10_best", "isaac_v10_best", "#009E73", "..."),
    ("isaac_v10_latest", "isaac_v10_latest", "#CC79A7", "xxx"),
)
CASES = ("tote_0kg", "tote_2.5kg", "tote_2.5kg_push")
CASE_LABELS = ("0 kg tote", "2.5 kg tote", "2.5 kg tote + push")

# key, sign, value format, panel title, y label
PANELS = (
    ("distance_x_m", 1, "{:.2f}", "Forward distance (higher is farther)", "Distance in 6 s [m]"),
    ("max_abs_yaw_deg", 1, "{:.0f}", "Max heading deviation (lower is straighter)", "Heading deviation [deg]"),
    ("action_delta_rms", 1, "{:.3f}", "Action-change RMS (lower is smoother)", "RMS change between steps"),
    ("symmetry_rad", 1, "{:.3f}", "Symmetry: half-period mirror error (lower is better)", "Mirror error [rad]"),
    ("mean_pitch_deg", -1, "{:.1f}", "Mean backward lean (negated pitch, 0 is upright)",
     "Backward lean [deg], positive = leaning back"),
    ("stance_foot_tilt_deg", 1, "{:.1f}", "Stance foot tilt (lower is flatter)", "Mean tilt [deg]"),
    ("reference_tracking_rmse_aligned_deg", 1, "{:.1f}", "Reference tracking RMSE, phase aligned",
     "RMSE to v10 walk cycle [deg]"),
    ("mean_knee_deg", 1, "{:.1f}", "Mean knee angle (larger is more bent)", "Knee flexion [deg]"),
)


def draw_panel(ax, data, series, key, sign, fmt, title, ylabel):
    x = np.arange(len(CASES))
    width = 0.8 / len(series)
    for i, (name, _, color, hatch) in enumerate(series):
        offset = (i - (len(series) - 1) / 2) * width
        for j, case in enumerate(CASES):
            metrics = data[name][case]
            value = metrics[key]
            if value is None:
                ax.text(x[j] + offset, 0, "n/a", ha="center", va="bottom", fontsize=7)
                continue
            value *= sign
            fell = metrics["fell_at_s"] is not None
            ax.bar(x[j] + offset, value, width * 0.92, color=color, hatch=hatch,
                   edgecolor="black" if fell else "white", linewidth=1.8 if fell else 0.6)
            label = fmt.format(value) + (f"\nFELL {metrics['fell_at_s']:.2f} s" if fell else "")
            ax.annotate(label, (x[j] + offset, value), xytext=(0, 2 if value >= 0 else -2),
                        textcoords="offset points", ha="center", va="bottom" if value >= 0 else "top",
                        fontsize=7.5, color="#222222")
    ax.set_xticks(x)
    ax.set_xticklabels(CASE_LABELS)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10.5)
    low, high = ax.get_ylim()
    ax.set_ylim(low * 1.18 if low < 0 else 0, high * 1.15)
    ax.axhline(0, color="#555555", linewidth=0.8)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    data = json.loads((WORK / "eval_v10.json").read_text())
    missing = [name for name in ("isaac_v8", "isaac_v10_mid") if name not in data]
    if missing:
        raise KeyError(f"eval_v10.json lacks {missing}")
    series = [s for s in SERIES if s[0] in data]

    fig, axes = plt.subplots(4, 2, figsize=(15, 17))
    for ax, panel in zip(axes.flat, PANELS):
        draw_panel(ax, data, series, *panel)

    falls = [
        f"{name} {case} at {data[name][case]['fell_at_s']:.2f} s"
        for name, *_ in series
        for case in CASES
        if data[name][case]["fell_at_s"] is not None
    ]
    fall_note = "Falls (black outline): " + "; ".join(falls) if falls else "No falls in any plotted run (6 s each)."

    fig.suptitle("Isaac Lab v8 vs v10 walking-reference policies in CPU MuJoCo", fontsize=15, y=0.992)
    fig.legend(handles=[Patch(facecolor=c, hatch=h, edgecolor="white", label=label) for _, label, c, h in series],
               loc="upper center", bbox_to_anchor=(0.5, 0.973), ncol=len(series), frameon=False, fontsize=11)
    fig.text(0.5, 0.008,
             fall_note + "\nTracking RMSE compares every policy, v8 included, with the v10 speed-adapted walk cycle "
             "at the best constant phase shift.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.032, 1, 0.952), h_pad=2.5, w_pad=2.0)
    out = WORK / "phase2b_v10_comparison.png"
    fig.savefig(out, dpi=130)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
