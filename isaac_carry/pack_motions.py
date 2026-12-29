"""Write the recorded walks in the file layout SONIC's motion library reads."""
import os
from pathlib import Path
import joblib, numpy as np

for path in (Path(os.environ["SONIC_CARRY"]) / "motions").glob("*.npz"):
    name, motion = path.stem, {k: v for k, v in np.load(path).items()}
    motion["fps"] = 30
    frames = len(motion["dof"])
    n50 = int((frames - 1) * 50 / 30) + 1
    out = path.parent / name
    (out / "robot").mkdir(parents=True, exist_ok=True)
    (out / "smpl").mkdir(exist_ok=True)
    joblib.dump({name: motion}, out / "robot" / f"{name}.pkl")
    zeros = lambda *s: np.zeros(s, np.float32)
    joblib.dump({"pose_aa": zeros(n50, 72), "transl": zeros(n50, 3), "smpl_joints": zeros(n50, 24, 3), "fps": 50.0,
                 "original_pose_aa": zeros(frames, 72), "original_fps": 30.0}, out / "smpl" / f"{name}.pkl")
    print("packed", name, frames)
