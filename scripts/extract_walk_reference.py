"""Extract one periodic leg cycle from the local G1 walking reference.

The source motion and the extracted cycle stay in outputs/reference_walk/ and
are not part of the repository.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from g1_tote_carry import policy_interface as pi  # noqa: E402
from g1_tote_carry import robot_spec as spec  # noqa: E402

SOURCE = ROOT / "outputs" / "reference_walk" / "g1_walk.npz"
OUTPUT = ROOT / "outputs" / "reference_walk" / "g1_walk_cycle.npz"
START_FRAME = 64
END_FRAME = 116  # same pose as START_FRAME, used only as the periodic endpoint
REFERENCE_SPEED_MPS = 1.0
SOURCE_NOTE = "Extracted from the NVIDIA Isaac Lab g1_walk.npz; not redistributed."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(SOURCE))
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args()
    if not Path(args.source).exists():
        raise FileNotFoundError(f"walking reference not found: {args.source}")

    motion = np.load(args.source)
    fps = float(motion["fps"][0])
    if not np.isclose(1.0 / fps, pi.CONTROL_DT):
        raise ValueError(f"reference is sampled at {fps} Hz, expected {1.0 / pi.CONTROL_DT} Hz")
    names = tuple(str(n) for n in motion["joint_names"][:12])
    if names != spec.LEG_JOINTS:
        raise ValueError(f"unexpected leg joint order: {names}")

    joint_pos = motion["joint_pos"][:, :12].astype(np.float32)
    cycle = joint_pos[START_FRAME:END_FRAME]
    stand = joint_pos[0]
    period = (END_FRAME - START_FRAME) * pi.CONTROL_DT
    closure = np.degrees(np.abs(joint_pos[END_FRAME] - joint_pos[START_FRAME]).max())

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        leg_pos=cycle,
        stand_pos=stand,
        period_s=period,
        reference_speed_mps=REFERENCE_SPEED_MPS,
        source_note=SOURCE_NOTE,
    )

    print(f"cycle: {len(cycle)} samples, period {period:.2f} s")
    print(f"closure error (max over leg joints): {closure:.3f} deg")
    for side, j in (("left", 3), ("right", 9)):
        knee = np.degrees(cycle[:, j])
        print(f"{side} knee range: {knee.min():.1f} to {knee.max():.1f} deg")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
