"""Plot the telemetry CSV written by the simulation node."""

import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common


def main():
    out = common.ROOT / "outputs" / "phase4"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", default=str(out / "telemetry.csv"))
    parser.add_argument("--output", default=str(out / "telemetry.png"))
    args = parser.parse_args()
    with open(args.log, newline="") as handle:
        rows = list(csv.DictReader(handle))
    data = {k: [float(r[k]) for r in rows] for k in rows[0] if k != "state"}
    t = data["t"]
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    axes[0].plot(t, data["cmd_vx"], color="#000000", linestyle="--", label="Commanded")
    axes[0].plot(t, data["vx"], color="#0072B2", linewidth=1, label="Measured")
    axes[0].set_ylabel("Forward speed (m/s)")
    axes[1].plot(t, data["x"], color="#0072B2", label="Robot x")
    axes[1].plot(t, data["agv_x"], color="#E69F00", linestyle="--", label="AGV x")
    axes[1].set_ylabel("Aisle position (m)")
    axes[2].plot(t, data["y"], color="#CC79A7", label="Robot y")
    axes[2].set(ylabel="Lateral position (m)", xlabel="Time (s)")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    waiting = [r["state"] == "WAIT" for r in rows]
    for axis in axes:
        axis.fill_between(t, 0, 1, where=waiting, color="#999999", alpha=0.2,
                          transform=axis.get_xaxis_transform())
    fig.suptitle("G1 tote carry telemetry (shaded: waiting for the AGV)")
    fig.tight_layout()
    fig.savefig(args.output, dpi=140)


if __name__ == "__main__":
    main()
