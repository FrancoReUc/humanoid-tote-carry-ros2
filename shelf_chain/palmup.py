"""Palm-up hook grasp: hand orientation, reachable region."""
import fingers as F, mj, numpy as np, mujoco, sys
from scipy.spatial.transform import Rotation as R
def orientation(m, wrists, pitch):
    """Wrist rotations with the fingers forward (pitched up) and the palm facing up."""
    d = mujoco.MjData(m); mujoco.mj_forward(m, d); out = []
    for s, w in zip(("left", "right"), wrists):
        Rw = d.xmat[w].reshape(3, 3); h = d.xaxis[m.joint(f"{s}_hand_middle_0").id] * (1 if s == "left" else 1)
        a, b = d.xanchor[m.joint(f"{s}_hand_middle_0").id], d.xanchor[m.joint(f"{s}_hand_middle_1").id]
        f = b - a; f -= h * (f @ h); f /= np.linalg.norm(f)                       # finger direction
        thumb = d.geom_xpos[m.geom(f"{s}_finger_thumb_2").id] - a; n = thumb - h * (thumb @ h) - f * (thumb @ f); n /= np.linalg.norm(n)   # palm normal
        H = np.stack([f, np.cross(n, f), n], 1)                                    # hand frame in the world now
        f2 = np.array([np.cos(pitch), 0, np.sin(pitch)]); n2 = np.array([-np.sin(pitch), 0, np.cos(pitch)])
        out.append(R.from_matrix(np.stack([f2, np.cross(n2, f2), n2], 1) @ H.T @ Rw))
    return out
