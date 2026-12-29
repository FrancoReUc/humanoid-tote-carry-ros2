"""AGV scene, simulated range sensing, navigation commands and collision measurement."""

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_agv_avoidance as ev  # noqa: E402
from g1_tote_carry import policy_interface as pi  # noqa: E402
from g1_tote_carry.navigation import AvoidanceNavigator, NavConfig, SimulatedRangeSensor  # noqa: E402

AWAY = ev.Layout("away", agv_x0=-3.5, agv_speed=0.0)


def make(layout=AWAY):
    sim = ev.AgvCarrySimulation(layout)
    sim.reset()
    return sim, ev.CollisionMonitor(sim.model, sim.data)


def place(sim, monitor, x, y):
    """Put the whole robot and tote at (x, y) and record the contacts there."""
    sim.data.qpos[0:2] = (x, y)
    mujoco.mj_forward(sim.model, sim.data)
    sim.place_tote()
    mujoco.mj_forward(sim.model, sim.data)
    monitor.update(0.0)
    monitor.measure_clearance()
    return monitor.summary()


def geom_bounds(sim, prefixes):
    m, d = sim.model, sim.data
    ids = [g for g in range(m.ngeom) if m.geom(g).name.startswith(prefixes)]
    rot = np.abs(d.geom_xmat[ids].reshape(-1, 3, 3))
    half = np.einsum("nij,nj->ni", rot, m.geom_aabb[ids, 3:])
    center = d.geom_xpos[ids]
    return ids, (center - half).min(axis=0), (center + half).max(axis=0)


def test_all_added_geoms_collide():
    sim, _ = make()
    ids, _, _ = geom_bounds(sim, ("pallet_", "crate_", "agv_"))
    assert len(ids) > 30
    assert all(sim.model.geom_contype[g] and sim.model.geom_conaffinity[g] for g in ids)


def test_pallet_gap_width():
    sim, _ = make()
    _, low, high = geom_bounds(sim, ("pallet_", "crate_"))
    _, _, rack_high = geom_bounds(sim, ("rack_right_upright_3_in",))
    assert low[1] - rack_high[1] == pytest.approx(1.105, abs=1e-3)
    assert high[1] == pytest.approx(0.90, abs=1e-3)


def test_original_scene_has_no_obstacles():
    model = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "warehouse_tote_scene.xml"))
    names = [model.geom(g).name for g in range(model.ngeom)]
    assert not any(n.startswith(("pallet_", "crate_", "agv_")) for n in names)


def test_start_is_collision_free():
    sim, monitor = make(ev.DEFAULT)
    assert place(sim, monitor, 0.0, 0.0)["collision_count"] == 0


def test_robot_in_pallet_is_counted():
    sim, monitor = make()
    result = place(sim, monitor, 2.3, 0.5)
    assert result["collisions_by_actor"].get("robot", 0) >= 1
    assert result["min_clearance_overall_m"] < 0.0


@pytest.mark.parametrize("layout,x,obstacle", [(AWAY, 1.75, "crate"), (ev.Layout("a", agv_x0=1.1), 0.2, "agv")])
def test_tote_only_contact_is_counted(layout, x, obstacle):
    """The tote front reaches 0.57 m ahead of the pelvis; lower it to AGV height for the AGV case."""
    sim, monitor = make(layout)
    sim.data.qpos[0:2] = (x, 0.5 if obstacle == "crate" else layout.agv_y)
    mujoco.mj_forward(sim.model, sim.data)
    sim.place_tote()
    if obstacle == "agv":
        sim.data.qpos[sim.tote_adr + 2] = 0.27
    mujoco.mj_forward(sim.model, sim.data)
    monitor.update(0.0)
    assert (("tote", obstacle) in monitor.last_seen)


def test_rack_contact_is_counted():
    sim, monitor = make()
    assert place(sim, monitor, 0.0, -1.0)["collisions_by_obstacle"].get("rack", 0) >= 1


def test_events_are_not_counted_per_sample():
    sim, monitor = make()
    place(sim, monitor, 2.3, 0.5)
    count = len(monitor.events)
    monitor.update(0.002)
    assert len(monitor.events) == count


def test_range_sensor_sees_pallet_and_low_agv():
    sim, _ = make(ev.Layout("a", agv_x0=2.0))
    scan = SimulatedRangeSensor(sim.model).scan(sim.data)
    assert scan.moving.any()
    assert scan.points[scan.moving][:, 0].min() == pytest.approx(2.0 - 0.472, abs=0.05)
    static = scan.points[~scan.moving]
    assert np.any((np.abs(static[:, 0] - 2.3) < 0.1) & (static[:, 1] > 0.1) & (static[:, 1] < 0.9))


def test_navigator_only_returns_a_command():
    sim, _ = make(ev.DEFAULT)
    qpos, qvel = sim.data.qpos.copy(), sim.data.qvel.copy()
    cmd = AvoidanceNavigator(sim.model).command(0.0, sim.data)
    assert cmd.shape == (3,)
    np.testing.assert_array_equal(sim.data.qpos, qpos)
    np.testing.assert_array_equal(sim.data.qvel, qvel)


def test_navigator_stops_in_front_of_obstacle():
    sim, _ = make()
    sim.data.qpos[0:2] = (1.6, 0.5)
    mujoco.mj_forward(sim.model, sim.data)
    navigator = AvoidanceNavigator(sim.model)
    np.testing.assert_array_equal(navigator.command(0.0, sim.data), np.zeros(3))
    assert navigator.state == "STOP"


def test_navigator_backs_up_after_being_stopped_a_while():
    sim, _ = make()
    sim.data.qpos[0:2] = (1.6, 0.5)
    mujoco.mj_forward(sim.model, sim.data)
    navigator = AvoidanceNavigator(sim.model)
    for t in np.arange(0.0, 2.0, 0.02):
        cmd = navigator.command(float(t), sim.data)
        if navigator.state == "BACK_UP":
            break
    assert navigator.state == "BACK_UP"
    assert t >= NavConfig().reverse_after_s
    assert cmd[0] < 0.0


def test_navigator_stops_at_goal():
    sim, _ = make()
    sim.data.qpos[0] = NavConfig().goal_x + 0.1
    mujoco.mj_forward(sim.model, sim.data)
    navigator = AvoidanceNavigator(sim.model)
    np.testing.assert_array_equal(navigator.command(0.0, sim.data), np.zeros(3))
    assert navigator.state == "GOAL"


@pytest.mark.parametrize("name", [layout.name for layout in ev.LAYOUTS])
def test_ideal_tracker_reaches_goal_without_contact(name):
    layout = next(l for l in ev.LAYOUTS if l.name == name)
    result = ev.run_rollout(layout, "ideal_tracker")
    assert result["success"], result["collision_events"]
    assert result["final_x_m"] >= NavConfig().goal_x
    assert result["min_clearance_overall_m"] > 0.0


def test_navigator_resumes_after_giving_way_in_front_of_pallet():
    """In pallet_near, giving way leaves no gentle way past; the robot must still resume."""
    layout = next(l for l in ev.LAYOUTS if l.name == "pallet_near")
    result = ev.run_rollout(layout, "ideal_tracker")
    states = result["state_time_s"]
    assert states["WAIT"] > 0.0 and states["RECOVER"] > 0.0
    assert states.get("STOP", 0.0) < 1.0
    assert result["goal_reached"] and result["collision_count"] == 0
    # Forward walking and turning only.
    assert all(row["cmd"][0] >= 0.0 and row["cmd"][1] == 0.0 for row in result["path"])


def test_baseline_command_is_straight():
    assert ev.BASELINE_COMMAND == (1.0, 0.0, 0.0)
    assert pi.CONTROL_DT == 0.02
