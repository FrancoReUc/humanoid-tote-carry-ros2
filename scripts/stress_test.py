"""Both navigators, unchanged, with a second AGV and a loose box in the aisle.

The same 30 layouts are run without extras, with the box, with the second AGV and
with both. True pose, 60 s limit, so that waiting for two vehicles fits. Vehicles leave
the aisle: one parked behind the robot is a separate, known weakness of the
learned navigator (see README).
"""

import argparse
import json
import sys
from dataclasses import dataclass, replace
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import eval_agv_avoidance as ev  # noqa: E402
import eval_sensed as sensed_eval  # noqa: E402
from g1_tote_carry import rl_nav  # noqa: E402

SCENE = ROOT / "assets" / "warehouse_stress_scene.xml"
AWAY = 50.0
GROUPS = ("plain", "box", "second_agv", "both")
NAVIGATORS = ("classic", "learned")


@dataclass(frozen=True)
class StressLayout(ev.Layout):
    box_x: float = AWAY
    box_y: float = AWAY
    agv2_x0: float = 60.0       # far beyond the aisle: absent
    agv2_speed: float = 0.0
    agv2_delay_s: float = 0.0


def write_scene():
    """The AGV scene plus a second AGV and a box, named so that contacts with them count."""
    text = ev.AGV_SCENE.read_text()
    start = text.index('<body name="agv" ')
    body = text[start:text.index("</body>", start) + len("</body>")]
    second = body.replace('name="agv"', 'name="agv_2"').replace('name="agv_', 'name="agv_2_')
    second = second.replace('name="agv_2_2"', 'name="agv_2"')
    box = ('<body name="crate_loose" pos="50 50 0">\n'
           '      <geom name="crate_loose_box" type="box" size="0.17 0.17 0.45" pos="0 0 0.45" material="crate_panel"/>\n'
           '    </body>')
    SCENE.write_text(text.replace(body, f"{body}\n    {second}\n    {box}"))


class StressSimulation(ev.AgvCarrySimulation):
    def __init__(self, layout, tote_mass=ev.TOTE_MASS):
        original, ev.AGV_SCENE = ev.AGV_SCENE, SCENE
        try:
            super().__init__(layout, tote_mass)
        finally:
            ev.AGV_SCENE = original
        m = self.model
        m.body_pos[m.body("crate_loose").id][:2] = (layout.box_x, layout.box_y)
        m.body_pos[m.body("agv_2").id][1] = layout.agv_y
        joint = m.joint("agv_2_slide").id
        self.agv2_adr, self.agv2_dof = int(m.jnt_qposadr[joint]), int(m.jnt_dofadr[joint])

    def set_agv(self, t):
        super().set_agv(t)
        layout = self.layout
        second = replace(ev.DEFAULT, agv_x0=layout.agv2_x0, agv_speed=layout.agv2_speed,
                         agv_delay_s=layout.agv2_delay_s, agv_end_x=layout.agv_end_x)
        self.data.qpos[self.agv2_adr], self.data.qvel[self.agv2_dof] = second.agv_state(t)


def layouts(group, count=30, seed=900):
    rng = np.random.default_rng(seed)
    result = []
    for i in range(count):
        side = float(rng.choice((-0.5, 0.5)))
        delay = float(rng.uniform(0.0, 3.0))
        base = dict(name=f"{group}_{i:02d}", pallet_x=float(rng.uniform(2.2, 3.2)), pallet_y=-side, agv_y=side,
                    agv_speed=float(rng.uniform(0.5, 0.8)), agv_delay_s=delay, agv_end_x=-40.0)
        box = dict(box_x=float(rng.uniform(4.1, 4.4)), box_y=side * 1.55)
        agv2 = dict(agv2_x0=float(rng.uniform(7.5, 8.5)), agv2_speed=float(rng.uniform(0.5, 0.8)),
                    agv2_delay_s=delay + float(rng.uniform(5.0, 9.0)))
        if group in ("box", "both"):
            base.update(box)
        if group in ("second_agv", "both"):
            base.update(agv2)
        result.append(StressLayout(**base))
    return result


def run(job):
    navigator, group, layout = job
    es = sensed_eval.es
    es.ev.AgvCarrySimulation = StressSimulation
    factory = (partial(sensed_eval.sensed, camera=True) if navigator == "classic"
               else lambda model, config: rl_nav.RLNavigator(model, ROOT / "models" / "rl_navigator.npz"))
    row = es.run_rollout(layout, es.sc.SonicController(es.DEFAULT_MODELS), seconds=60.0,
                         config=sensed_eval.st.nav_config(), navigator_factory=factory)
    row.pop("path")
    row.pop("gait")
    return navigator, group, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", default=str(ROOT / "outputs" / "phase7" / "stress_test.json"))
    args = parser.parse_args()
    write_scene()
    jobs = [(n, g, layout) for n in NAVIGATORS for g in GROUPS for layout in layouts(g)]
    with Pool(args.workers, initializer=sensed_eval.single_thread, maxtasksperchild=3) as pool:
        rows = pool.map(run, jobs, chunksize=1)
    report = {}
    for n in NAVIGATORS:
        for g in GROUPS:
            chunk = [r for a, b, r in rows if (a, b) == (n, g)]
            report[f"{n}/{g}"] = chunk
            print(f"STRESS {n:8s} {g:11s} success {sum(r['success'] for r in chunk):2d}/{len(chunk)} "
                  f"falls={sum(r['fell_at_s'] is not None for r in chunk)} "
                  f"contact_runs={sum(r['collision_count'] > 0 for r in chunk)}")
    Path(args.output).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
