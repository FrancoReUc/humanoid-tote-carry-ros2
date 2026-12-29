"""Eyes and head for a robot simulated in Isaac Lab: a MuJoCo mirror of it in the zigzag warehouse.

Each control step it receives the robot and tote state, places them in the mirror, runs the
LiDAR and camera navigator and SONIC, and answers with SONIC's action.
usage: zigzag_brain.py LAYOUT OUT.npz    (messages are pickles on stdin and stdout)
"""
import os, pickle, sys
out = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)                                  # anything printed goes to the log, not the pipe
from pathlib import Path
import numpy as np, mujoco
import zigzag_mirror as cm
import zigzag_layouts
import route_demo as rd
from g1_tote_carry import sonic_controller as sc, sonic_task as st
from g1_tote_carry.navigation import yaw_from_quat

name, target = sys.argv[1], sys.argv[2]
rd.BOXES, rd.PALLET, rd.AGVS = zigzag_layouts.layout(name)
rd.SCENE = cm.ROOT / "assets" / f"_drive_{name}_{os.getpid()}.xml"
rd.sensed_eval.single_thread()
rd.write_scene(True)
original, rd.ev.AGV_SCENE = rd.ev.AGV_SCENE, rd.SCENE
sim = cm.build(lambda: rd.RouteSimulation(rd.ev.Layout("route")), 2.5, (0.0, 0.0))
rd.ev.AGV_SCENE = original
sim.reset()
d = sim.data
task = st.SonicTask(rd.sensed_eval.es.sc.SonicController(rd.sensed_eval.es.DEFAULT_MODELS), hide_arms=False)
monitor, follower = rd.ev.CollisionMonitor(sim.model, d), rd.Follower()
legs = [rd.Leg(i) for i in range(len(rd.ROUTE) - 1)]
current, navigator, step, frames, started = 0, None, 0, [], False

while True:
    msg = pickle.load(sys.stdin.buffer)
    if msg is None:
        break
    d.qpos[:7] = msg["root"]
    d.qpos[7:36] = sc.isaaclab_to_mujoco_order(msg["q"])
    d.qpos[sim.tote_adr:sim.tote_adr + 7] = msg["tote"]
    d.qvel[:] = 0.0
    d.qvel[:6] = msg["vel"]
    d.qvel[6:35] = sc.isaaclab_to_mujoco_order(msg["dq"])
    sim.time = step * 0.02
    sim.set_agv(sim.time)
    mujoco.mj_forward(sim.model, d)
    if not started:
        task.reset(d.qpos[:36])
        started = True
    monitor.update(sim.time)

    follow = follower.command(d)
    leg = legs[current]
    x, y = leg.local(d.qpos[:2])
    if x > leg.length - rd.CORNER and current < len(legs) - 1:
        current, navigator = current + 1, None
        leg = legs[current]
        x, y = leg.local(d.qpos[:2])
    if x > -rd.CORNER:
        sim.entered.setdefault(current, sim.time)
    turning = np.abs(np.angle(np.exp(1j * (yaw_from_quat(d.qpos[3:7]) - leg.heading))))
    if navigator is None and x > rd.CORNER - 0.3 and turning < 0.45:
        navigator = rd.leg_navigator(sim.model, leg)
    if navigator is None:
        cmd = follow
    else:
        cmd = navigator.command(sim.time, d)
        if navigator.state == "GOAL":
            navigator, cmd = None, follow
    if msg["hold"]:
        cmd = np.zeros(3, np.float32)
    task.targets(d.qpos[:36], d.qvel[6:35], d.sensordata[sim.gyro:sim.gyro + 3], d.qpos[3:7], cmd)
    if step % 5 == 0:
        frames.append(d.qpos.copy())
    step += 1
    info = dict(done=bool(follower.s > follower.total - 0.3), progress=float(follower.s),
                contacts=monitor.summary()["collision_count"])
    pickle.dump((task.controller.last_action.astype(np.float32), info), out)
    out.flush()

np.savez(target, frames=np.array(frames))
rd.SCENE.unlink()
