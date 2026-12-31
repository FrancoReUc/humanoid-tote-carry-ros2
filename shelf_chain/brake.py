"""Collect stops: state of the robot when the stop is ordered, and where it comes to rest."""
import sys, numpy as np, fshelf as S
def feat(p, wz):
    m, d = p.sim.model, p.sim.data; root = d.qpos[:3]; y = p.yaw; f = [S.spin(d.xpos[m.body(f"{s}_ankle_roll_link").id] - root, -y) for s in ("left", "right")]
    v = S.spin(d.qvel[:3], -y); g = [S.spin(d.cvel[m.body(f"{s}_ankle_roll_link").id][3:], -y) for s in ("left", "right")]
    return [v[0], v[1], d.qvel[5], f[0][0], f[1][0], f[0][2] + root[2], f[1][2] + root[2], g[0][0], g[1][0], g[0][2], g[1][2], f[0][1], f[1][1], wz, *p.smooth, d.qvel[2], root[2], *S.mj.sc.gravity_direction(d.qpos[3:7])[:2], *d.qvel[3:5], *d.qpos[p.qi[7:19]], *(.1 * d.qvel[p.vi[:12]])]
if __name__ == "__main__":
    seed = int(sys.argv[1]); rng = np.random.default_rng(seed); X, Y = [], []
    import time; t0 = time.time()
    sim = S.mj.scene(2.5, (0, 0), 60.0, .7); p = S.Picker(sim, None, (60., 0), 0, .7); d = sim.data; p.pose_arms([.25, 0, .8])
    def go(c, n):
        for _ in range(n): p.hands(np.array([.25, 0, .8]), np.r_[d.qpos[:2], 0], .12); p.tick(np.array(c, float), picking=False)
    go((0, 0, 0), 60)
    while time.time() - t0 < 95:
        wz = float(rng.uniform(-.5, .5)); n = int(rng.integers(12, 90)); fade = rng.uniform(.93, 1.0)       # short walk from rest, as in the last walk to the shelf
        for _ in range(n): wz = float(np.clip(wz * fade + rng.normal(0, .02), -.5, .5)); go((.27, 0, wz), 1)
        x = feat(p, wz); a, y = d.qpos[:2].copy(), p.yaw; go((0, 0, 0), 100)
        e = S.spin(np.r_[d.qpos[:2] - a, 0], -y); X.append(x); Y.append([e[0], e[1], (p.yaw - y + np.pi) % (2 * np.pi) - np.pi])
    np.savez(f"runs/brake{seed}.npz", X=X, Y=Y)
