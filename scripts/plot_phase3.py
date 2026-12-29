"""Plot the phase 3 ablation and convert the warehouse demo video to a GIF."""

import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "phase3"
# Okabe-Ito colors, with a different marker and line style per controller.
STYLES = {
    "mjx_dr": ("MJX, randomized", "#0072B2", "o", "-"),
    "mjx_no_dr": ("MJX, not randomized", "#56B4E9", "s", "--"),
    "isaac_v8": ("Isaac Lab v8", "#E69F00", "^", "-"),
    "isaac_v11": ("Isaac Lab v11", "#CC79A7", "D", "--"),
    "sonic": ("NVIDIA SONIC (pretrained)", "#000000", "v", "-"),
}


def plot():
    report = json.loads((OUT / "ablation.json").read_text())
    rows, seconds = report["results"], report["seconds"]
    fig, (dist, push) = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, (label, color, marker, line) in STYLES.items():
        own = [r for r in rows if r["controller"] == name]
        loads = sorted((r["tote_mass_kg"], r["distance_x_m"]) for r in own if not r["push_n"])
        style = dict(color=color, marker=marker, linestyle=line, label=label)
        dist.plot(*zip(*loads), **style)
        forces = sorted({abs(r["push_n"]) for r in own if r["push_n"]})
        rates = []
        for force in forces:
            hits = [r for r in own if abs(r["push_n"]) == force]
            rates.append(100.0 * sum(r["fell_at_s"] is None for r in hits) / len(hits))
        push.plot(forces, rates, **style)
    dist.axhline(report["command"][0] * seconds, color="#999999", linestyle=":", label="Commanded distance")
    dist.set(xlabel="Tote mass (kg)", ylabel=f"Forward distance in {seconds:g} s (m)", title="Walking with load")
    push.set(xlabel="Lateral push (N, 0.1 s)", ylabel="Trials without a fall (%)",
             title="Push survival with 2.5 kg", ylim=(0, 105))
    for axis in (dist, push):
        axis.grid(alpha=0.3)
    dist.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "ablation.png", dpi=150)


def make_gif(video=OUT / "g1_sonic_agv_fast.mp4", fps=10, width=640):
    filters = f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vf", filters,
                    str(OUT / "warehouse_demo.gif")], check=True)


if __name__ == "__main__":
    plot()
    make_gif()
