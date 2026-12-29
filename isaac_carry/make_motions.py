"""Walking references with turns and stops: SONIC in MuJoCo follows velocity commands, the walk is recorded."""
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import mujoco, numpy as np
from scipy.spatial.transform import Rotation as R
import eval_sonic_baseline as es, verify_mjx_policies as vmp
from g1_tote_carry import policy_interface as pi, sonic_task as st

OUT = Path(os.environ["SONIC_CARRY"]) / "motions"
# (seconds, forward m/s, yaw rate rad/s)
SCRIPTS = {
    "turns": ((3, 0.45, 0.0), (4, 0.36, 0.35), (3, 0.45, 0.0), (5, 0.36, -0.35), (3, 0.45, 0.0), (4, 0.36, 0.4), (3, 0.45, 0.0)),
    "stops": ((4, 0.45, 0.0), (3, 0.0, 0.0), (4, 0.45, 0.0), (2, 0.0, 0.0), (4, 0.6, 0.0), (3, 0.0, 0.0), (5, 0.45, 0.0)),
    "both": ((3, 0.45, 0.0), (3, 0.36, 0.35), (3, 0.0, 0.0), (3, 0.45, 0.0), (4, 0.36, -0.35), (3, 0.0, 0.0), (3, 0.45, 0.3), (3, 0.45, 0.0)),
}


class _NoContacts:
    def update(self, *args):
        pass


def record(name, script):
    sim = vmp.CarrySimulation(0.0)
    es.apply_gains(sim)
    sim.reset()
    sim.time, sim.set_agv, sim.load_tote = 0.0, lambda t: None, lambda: None
    d, m = sim.data, sim.model
    task = st.SonicTask(es.sc.SonicController(es.DEFAULT_MODELS))
    task.reset(d.qpos[:36])
    states, times, smooth = [], [], np.zeros(3)
    for seconds, vx, wz in script:
        for _ in range(int(round(seconds / pi.CONTROL_DT))):
            smooth = smooth + pi.CONTROL_DT / 0.4 * (np.array([vx, 0.0, wz]) - smooth)   # no jumps in the command
            if vx == 0.0 and wz == 0.0 and np.abs(smooth).max() < 0.12:
                smooth = np.zeros(3)                  # an exact zero is what makes SONIC stand
            targets = task.targets(d.qpos[:36], d.qvel[6:35], d.sensordata[sim.gyro:sim.gyro + 3], d.qpos[3:7],
                                   smooth)
            es.step_sonic(sim, targets, _NoContacts())
            assert not sim.fallen(), (name, "fell", round(float(sim.time), 1), round(float(d.qpos[2]), 2))
            states.append(d.qpos[:36].copy())
            times.append(sim.time)
    states, times = np.array(states), np.array(times)
    t30 = np.arange(times[0], times[-1], 1.0 / 30.0)
    q = np.stack([np.interp(t30, times, states[:, i]) for i in range(36)], axis=1)
    quat = q[:, 3:7] / np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)        # w x y z
    xyzw = quat[:, [1, 2, 3, 0]]
    dof = q[:, 7:36]
    axes = np.array([m.jnt_axis[j] for j in range(1, 30)])                     # joint 0 is the free joint
    pose = np.zeros((len(t30), 30, 3))
    pose[:, 0] = R.from_quat(xyzw).as_rotvec()
    pose[:, 1:] = dof[:, :, None] * axes[None]
    motion = {"root_trans_offset": q[:, :3].astype(np.float32), "root_rot": xyzw, "dof": dof.astype(np.float32),
              "pose_aa": pose.astype(np.float32), "fps": 30, "smpl_joints": np.zeros((len(t30), 24, 3), np.float32)}
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / f"{name}.npz", **motion)
    yaw = np.unwrap(R.from_quat(xyzw).as_euler("zyx")[:, 0])
    print(f"{name}: {len(t30) / 30:.1f} s, path {np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1).sum():.1f} m, "
          f"heading range {np.degrees(yaw.max() - yaw.min()):.0f} deg")


for name in sys.argv[1:] or SCRIPTS:
    record(name, SCRIPTS[name])
