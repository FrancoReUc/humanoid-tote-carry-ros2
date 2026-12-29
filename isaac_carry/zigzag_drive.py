"""Zigzag route with the physics and the correction in Isaac Lab; zigzag_brain.py navigates.

Adds a MODE=drive block to carry_rl.py. CASES=[[kg, layout, corrected], ...],
one per environment; OUT is the folder for results and recorded frames.
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent

DRIVE = r"""    if MODE == "drive":
        import pickle, pwd, subprocess
        cases = json.loads(os.environ["CASES"])
        assert len(cases) == n
        saved = torch.load(path, map_location=dev, weights_only=False)
        actor.load_state_dict(saved["actor"])
        norm_a.mean, norm_a.var = saved["mean"], saved["var"]
        corrected = torch.tensor([float(c[2]) for c in cases], device=dev)[:, None]
        cpu = everyone.cpu()
        m = torch.tensor([float(c[0]) for c in cases])
        masses, inertias, coms = view.get_masses(), view.get_inertias(), view.get_coms()
        masses[cpu, 0] = m
        inertias[cpu] = nominal_inertia[cpu] * m[:, None]
        coms[cpu, 0], coms[cpu, 1] = 0.0, 0.0
        view.set_masses(masses, cpu)
        view.set_inertias(inertias, cpu)
        view.set_coms(coms, cpu)

        origins = base.scene.env_origins
        root = torch.zeros(n, 7, device=dev)
        root[:, :3], root[:, 3] = origins, 1.0
        root[:, 2] += 0.76
        robot.write_root_pose_to_sim(root)
        robot.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev))
        q = robot.data.default_joint_pos.clone()
        q[:, arm_ids] = carry + OPEN * opening
        robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        residual[:], age[:] = 0.0, 0.0
        base.sim.forward()
        base.scene.update(dt=0.0)

        home = pwd.getpwuid(os.getuid()).pw_dir
        python = os.environ.get("BRAIN_PYTHON", home + "/miniforge3/envs/humanoid_rl_ros2/bin/python")
        clean = {"PATH": "/usr/bin:/bin", "HOME": home, "OMP_NUM_THREADS": "1", "MUJOCO_GL": "egl",
                 "SONIC_CARRY": os.environ["SONIC_CARRY"]}
        out_dir = os.environ["OUT"]
        brains = [subprocess.Popen([python, "-W", "ignore", __BRAIN__, c[1], "%s/case%d.npz" % (out_dir, i)],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=open("%s/brain%d.log" % (out_dir, i), "w"), env=clean)
                  for i, c in enumerate(cases)]
        result = [None] * n
        action = torch.zeros(n, joints, device=dev)
        contacts, progress = [0] * n, [0.0] * n
        for step in range(int(240.0 / base.step_dt)):
            pos = robot.data.root_pos_w - origins
            state = torch.cat([pos, robot.data.root_quat_w, robot.data.root_lin_vel_w, robot.data.root_ang_vel_b,
                               robot.data.joint_pos, robot.data.joint_vel,
                               box.data.root_pos_w - origins, box.data.root_quat_w], dim=1).cpu().numpy()
            hold = (age < HOLD).cpu().numpy()
            live = [i for i in range(n) if result[i] is None]
            for i in live:
                s = state[i]
                pickle.dump(dict(root=s[0:7], vel=s[7:13], q=s[13:42], dq=s[42:71], tote=s[71:78], hold=bool(hold[i])),
                            brains[i].stdin)
                brains[i].stdin.flush()
            done = [False] * n
            for i in live:
                a, info = pickle.load(brains[i].stdout)
                action[i] = torch.from_numpy(a).to(dev)
                done[i], progress[i], contacts[i] = info["done"], info["progress"], info["contacts"]
            with torch.no_grad():
                residual[:] = actor(norm_a(observe(action)[0]) * seen).clamp(-1.0, 1.0) * corrected
            command.time_steps[:] = 0          # the unused reference clip must never end and restart the robot
            fallen, dropped = physics_step(action)
            for i in live:
                if done[i] or bool(fallen[i]) or bool(dropped[i]):
                    end = "robot fell" if bool(fallen[i]) else "tote lost" if bool(dropped[i]) else "goal"
                    result[i] = dict(case=cases[i], end=end, seconds=round(step * base.step_dt, 1),
                                     metres=round(progress[i], 1), contacts=contacts[i])
                    pickle.dump(None, brains[i].stdin)
                    brains[i].stdin.flush()
                    print("DRIVE", json.dumps(result[i]), flush=True)
            if all(result):
                break
            if step % 500 == 0:
                print("AT", round(step * base.step_dt), [round(p, 1) for p in progress], flush=True)
        for i in range(n):
            if result[i] is None:
                result[i] = dict(case=cases[i], end="timeout", seconds=240, metres=round(progress[i], 1), contacts=contacts[i])
                pickle.dump(None, brains[i].stdin)
                brains[i].stdin.flush()
                print("DRIVE", json.dumps(result[i]), flush=True)
        for b in brains:
            b.wait(timeout=60)
        Path(out_dir, "result.json").write_text(json.dumps(result, indent=1))
        os._exit(0)

"""

source = (HERE / "carry_rl.py").read_text()
marker = '    if MODE == "eval":\n'
assert source.count(marker) == 1 and source.count("carry_rl_run.py") >= 1
DRIVE = DRIVE.replace("__BRAIN__", repr(str(HERE / "zigzag_brain.py")))
source = source.replace(marker, DRIVE + marker).replace("carry_rl_run.py", "carry_drive_run.py")
exec(compile(source, "carry_rl.py", "exec"), {"__file__": str(HERE / "carry_rl.py"), "__name__": "__main__"})
