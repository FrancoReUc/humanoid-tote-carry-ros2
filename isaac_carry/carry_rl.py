"""Residual on top of frozen SONIC for carrying a tote: PPO training and evaluation.

Writes carry_rl_run.py into SONIC's package, from scene_setup.py plus the loop
below. MODE=train or eval; RESIDUAL is the file the residual is saved to or
loaded from ("none" evaluates SONIC alone); BLIND=1 hides the tote from the actor.
"""
import os
from pathlib import Path

namespace = {}
exec((Path(__file__).parent / "scene_setup.py").read_text(), namespace)
head = namespace["head"]

LOOP = r'''
    import json, math
    from torch import nn
    MODE = os.environ.get("MODE", "train")
    path = os.environ.get("RESIDUAL", os.environ["SONIC_CARRY"] + "/residual.pt")
    torch.manual_seed(0)
    base = env.env
    robot, box = base.scene["robot"], base.scene["carry_box"]
    n, dev = base.num_envs, base.device
    command = base.command_manager.get_term("motion")
    model.eval()

    arm = {"shoulder_pitch": -0.2828, "shoulder_roll": 0.5413, "shoulder_yaw": -0.0943, "elbow": 0.3621,
           "wrist_roll": -0.5314, "wrist_pitch": -0.2268, "wrist_yaw": -0.2374}
    mirrored = ("shoulder_roll", "shoulder_yaw", "wrist_roll", "wrist_yaw")
    names, carry, opening = [], [], []
    for side, sign in (("left", 1.0), ("right", -1.0)):
        for joint, value in arm.items():
            names.append(f"{side}_{joint}_joint")
            carry.append(value * (sign if joint in mirrored else 1.0) + (-0.35 if joint == "elbow" else 0.0))
            opening.append(sign if joint == "shoulder_roll" else 0.0)
    arm_ids, found = robot.find_joints(names, preserve_order=True)
    assert found == names
    carry, opening = torch.tensor(carry, device=dev), torch.tensor(opening, device=dev)
    OPEN, SQUEEZE, HOLD = 0.30, 0.10, 1.4
    wrists = robot.find_bodies(["left_wrist_yaw_link", "right_wrist_yaw_link"], preserve_order=True)[0]
    term = base.action_manager.get_term(base.action_manager.active_terms[0])
    term_cols = torch.tensor([term._joint_names.index(j) for j in names], device=dev)
    joints = len(term._joint_names)
    other_cols = torch.tensor([i for i in range(joints) if term._joint_names[i] not in names], device=dev)
    scale = torch.zeros(joints, device=dev)     # rad of correction per unit of residual action
    scale[other_cols], scale[term_cols] = 0.12, 0.30

    OFFSETS = {"centred": (0.0, 0.0), "back": (-0.08, 0.0), "forward": (0.08, 0.0), "side": (0.0, 0.10)}
    MASSES = (2.5, 4.0, 6.0, 8.0, 10.0)
    conditions = [(m, o) for m in MASSES for o in OFFSETS]
    view = box.root_physx_view
    nominal_inertia = view.get_inertias().clone() / view.get_masses().clone()
    mass, com = torch.zeros(n, device=dev), torch.zeros(n, 2, device=dev)

    def set_loads(ids):
        if MODE == "train":
            m = 1.0 + (float(os.environ.get("MAX_MASS", 8.0)) - 1.0) * torch.rand(len(ids), device=dev)
            c = torch.stack([0.16 * torch.rand(len(ids), device=dev) - 0.08,
                             0.20 * torch.rand(len(ids), device=dev) - 0.10], dim=1)
        else:
            picks = [conditions[int(i) % len(conditions)] for i in ids]
            m = torch.tensor([p[0] for p in picks], device=dev)
            c = torch.tensor([OFFSETS[p[1]] for p in picks], device=dev)
        mass[ids], com[ids] = m, c
        cpu = ids.cpu()
        masses, inertias, coms = view.get_masses(), view.get_inertias(), view.get_coms()
        masses[cpu, 0] = m.cpu()
        inertias[cpu] = nominal_inertia[cpu] * m.cpu()[:, None]
        coms[cpu, 0], coms[cpu, 1] = c.cpu()[:, 0], c.cpu()[:, 1]
        view.set_masses(masses, cpu)
        view.set_inertias(inertias, cpu)
        view.set_coms(coms, cpu)

    age = torch.zeros(n, device=dev)            # seconds since this environment was reset
    residual = torch.zeros(n, joints, device=dev)
    process = term.process_actions

    def process_with_carry(actions):
        process(actions)
        processed = term._processed_actions
        ramp = ((age - 0.2) / 0.8).clamp(0.0, 1.0)
        target = carry + (OPEN + ramp * (-SQUEEZE - OPEN))[:, None] * opening
        processed[:, term_cols] = target
        processed += residual * scale

    term.process_actions = process_with_carry

    def yaw_of(q):
        return torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))

    def to_heading(v):
        yaw = yaw_of(robot.data.root_quat_w)
        c, s = torch.cos(yaw), torch.sin(yaw)
        return torch.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], v[:, 2]], dim=1)

    def up_of(q):                               # world z of the body's up axis
        return 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)

    def side_of(q):
        return torch.stack([2 * (q[:, 1] * q[:, 3] + q[:, 0] * q[:, 2]),
                            2 * (q[:, 2] * q[:, 3] - q[:, 0] * q[:, 1]), up_of(q)], dim=1)

    def hold_box(ids):
        yaw = yaw_of(robot.data.root_quat_w)[ids]
        pos = robot.data.body_pos_w[ids][:, wrists].mean(dim=1).clone()
        pos[:, 0] += 0.05 * torch.cos(yaw)
        pos[:, 1] += 0.05 * torch.sin(yaw)
        pos[:, 2] += 0.12
        quat = torch.zeros(len(ids), 4, device=dev)
        quat[:, 0], quat[:, 3] = torch.cos(yaw / 2), torch.sin(yaw / 2)
        box.write_root_pose_to_sim(torch.cat([pos, quat], dim=1), env_ids=ids)
        box.write_root_velocity_to_sim(torch.zeros(len(ids), 6, device=dev), env_ids=ids)

    def place_arms(ids):
        q = robot.data.joint_pos[ids].clone()
        q[:, arm_ids] = carry + OPEN * opening
        robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)

    nominal = torch.zeros(n, 3, device=dev)     # box relative to the robot when released

    def box_rel():
        return to_heading(box.data.root_pos_w - robot.data.root_pos_w)

    def observe(sonic_action):
        actor = torch.cat([
            robot.data.joint_pos - robot.data.default_joint_pos, 0.1 * robot.data.joint_vel,
            robot.data.projected_gravity_b, 0.25 * robot.data.root_ang_vel_b, sonic_action, residual,
            box_rel(), side_of(box.data.root_quat_w), to_heading(box.data.root_lin_vel_w - robot.data.root_lin_vel_w),
            (age < HOLD).float()[:, None]], dim=1)
        height = robot.data.root_pos_w[:, 2:3] - base.scene.env_origins[:, 2:3]
        critic = torch.cat([actor, mass[:, None] / 5.0, com * 10.0, to_heading(robot.data.root_lin_vel_w), height], dim=1)
        return actor, critic

    obs = env.reset(flatten_dict_obs=True)
    stiffness = 200.0
    robot.write_joint_stiffness_to_sim(stiffness, joint_ids=arm_ids)
    robot.write_joint_damping_to_sim(stiffness / 15.0, joint_ids=arm_ids)
    everyone = torch.arange(n, device=dev)
    set_loads(everyone)
    place_arms(everyone)
    sonic_done = torch.zeros(n, device=dev)

    def sonic():
        with torch.no_grad():
            return model.policy.act_inference(obs, cur_dones=sonic_done, skip_episode_attnmask=True).clone()

    def physics_step(sonic_action):
        """Returns (fallen, dropped) flags after one control step."""
        nonlocal obs
        held = torch.nonzero(age < HOLD).flatten()
        if len(held):
            hold_box(held)
        obs, _, _, _ = env.step({"actions": sonic_action})
        releasing = (age < HOLD) & (age + base.step_dt >= HOLD)
        age.add_(base.step_dt)
        nominal[releasing] = box_rel()[releasing]
        height = robot.data.root_pos_w[:, 2] - base.scene.env_origins[:, 2]
        fallen = (height < 0.45) | (robot.data.projected_gravity_b[:, 2] > -0.5)
        gap = box.data.root_pos_w - robot.data.root_pos_w
        dropped = (age >= HOLD) & ((gap[:, 2] < -0.15) | (gap[:, :2].norm(dim=1) > 0.75))
        return fallen, dropped

    example = observe(torch.zeros(n, joints, device=dev))
    def mlp(inputs, outputs):
        layers, width = [], inputs
        for size in (256, 256, 128):
            layers += [nn.Linear(width, size), nn.ELU()]
            width = size
        return nn.Sequential(*layers, nn.Linear(width, outputs))
    actor, critic = mlp(example[0].shape[1], joints).to(dev), mlp(example[1].shape[1], 1).to(dev)
    log_std = nn.Parameter(torch.full((joints,), -1.6, device=dev))
    with torch.no_grad():
        actor[-1].weight *= 0.01                 # starts as plain SONIC with a fixed carry pose
        actor[-1].bias.zero_()

    class Normalizer:
        def __init__(self, size):
            self.mean, self.var, self.count = torch.zeros(size, device=dev), torch.ones(size, device=dev), 1e-4
        def update(self, x):
            delta, k = x.mean(0) - self.mean, len(x)
            total = self.count + k
            self.mean += delta * k / total
            self.var = (self.var * self.count + x.var(0) * k + delta ** 2 * self.count * k / total) / total
            self.count = total
        def __call__(self, x):
            return ((x - self.mean) / torch.sqrt(self.var + 1e-5)).clamp(-5.0, 5.0)

    norm_a, norm_c = Normalizer(example[0].shape[1]), Normalizer(example[1].shape[1])
    seen = torch.ones(example[0].shape[1], device=dev)
    if os.environ.get("BLIND"):                 # the actor gets nothing about the box; the critic still does
        seen[-10:-1] = 0.0

    if MODE == "train" and os.environ.get("INIT"):
        saved = torch.load(os.environ["INIT"], map_location=dev, weights_only=False)
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
        norm_a.mean, norm_a.var, norm_a.count = saved["mean"], saved["var"], 1e6

    if MODE == "eval":
        if path != "none":
            saved = torch.load(path, map_location=dev, weights_only=False)
            actor.load_state_dict(saved["actor"])
            norm_a.mean, norm_a.var = saved["mean"], saved["var"]
        fell, lost = torch.zeros(n, dtype=torch.bool, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)
        steps_total = int(20.0 / base.step_dt)
        traj = []
        turn, turn_ref = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        stop_speed, stop_time = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        previous_yaw, previous_ref = yaw_of(robot.data.root_quat_w), yaw_of(command.anchor_quat_w)
        lost_at = torch.full((n,), float("nan"), device=dev)
        start = command.motion_start_time_steps.clone().float()
        motion = command.motion_ids.clone()
        origin = robot.data.root_pos_w[:, :2].clone()
        walked, ref_speed = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        z0 = robot.data.body_pos_w[:, wrists, 2].mean(1) - robot.data.root_pos_w[:, 2]
        for step in range(steps_total):
            walked += robot.data.root_lin_vel_w[:, :2].norm(dim=1) * base.step_dt
            ref_speed += command.anchor_lin_vel_w[:, :2].norm(dim=1)
            action = sonic()
            if path != "none":
                with torch.no_grad():
                    residual[:] = actor(norm_a(observe(action)[0]) * seen).clamp(-1.0, 1.0)
            fallen, dropped = physics_step(action)
            now, ref = yaw_of(robot.data.root_quat_w), yaw_of(command.anchor_quat_w)
            wrap = lambda a: torch.atan2(torch.sin(a), torch.cos(a))
            turn += wrap(now - previous_yaw).abs()
            turn_ref += wrap(ref - previous_ref).abs()
            previous_yaw, previous_ref = now, ref
            still = command.anchor_lin_vel_w[:, :2].norm(dim=1) < 0.08
            stop_speed += robot.data.root_lin_vel_w[:, :2].norm(dim=1) * still * ~fell
            stop_time += still & ~fell
            if os.environ.get("TRAJ") and step % 5 == 0:
                pick = torch.arange(len(conditions), device=dev)
                origins = base.scene.env_origins[pick]
                traj.append(torch.cat([robot.data.root_pos_w[pick] - origins, robot.data.root_quat_w[pick],
                                       robot.data.joint_pos[pick], box.data.root_pos_w[pick] - origins,
                                       box.data.root_quat_w[pick]], dim=1).cpu())
            lost_at[dropped & ~fell & ~lost] = step * base.step_dt
            lost |= dropped & ~fell
            fell |= fallen
        if os.environ.get("TRAJ"):
            torch.save({"frames": torch.stack(traj), "joints": list(robot.joint_names), "conditions": conditions,
                        "dt": 5 * base.step_dt}, os.environ["TRAJ"])
        rows = []
        if os.environ.get("DUMP"):
            torch.save({"lost_at": lost_at.cpu(), "start": start.cpu(), "motion": motion.cpu(), "walked": walked.cpu(),
                        "speed_ref": (ref_speed / steps_total).cpu(), "z": z0.cpu(), "cond": (everyone % len(conditions)).cpu()},
                       os.environ["DUMP"])
        for k, (m, o) in enumerate(conditions):
            pick = everyone % len(conditions) == k
            rows.append(dict(condition=f"{m:g} kg {o}", envs=int(pick.sum()), fell=int(fell[pick].sum()),
                             dropped=int(lost[pick].sum()), ok=int((~fell & ~lost)[pick].sum())))
            print("CARRY %-16s envs %3d  fell %3d  dropped %3d  ok %3d" % tuple(rows[-1].values()), flush=True)
        print("TOTAL ok %d of %d" % (sum(r["ok"] for r in rows), n), flush=True)
        good = ~fell & ~lost
        print("MOTION heading change robot %.0f reference %.0f deg; speed while the reference stands %.3f m/s over %.1f s" % (
            math.degrees(float(turn[good].mean())), math.degrees(float(turn_ref[good].mean())),
            float(stop_speed.sum() / stop_time.sum().clamp(min=1)), float((stop_time[good] * base.step_dt).mean())), flush=True)
        Path(os.environ.get("RESULT", os.environ["SONIC_CARRY"] + "/eval.json")).write_text(json.dumps(rows, indent=1))
        os._exit(0)

    STEPS, EPOCHS, BATCHES, EPISODE = 24, 4, 8, 10.0
    iterations = int(os.environ.get("ITERATIONS", 300))
    parameters = list(actor.parameters()) + list(critic.parameters()) + [log_std]
    optimizer = torch.optim.Adam(parameters, lr=3e-4)
    action = sonic()
    for iteration in range(iterations):
        store = {k: [] for k in ("a", "c", "act", "logp", "value", "reward", "done", "mask")}
        falls = drops = ended = survived = 0.0
        for _ in range(STEPS):
            oa, oc = observe(action)
            with torch.no_grad():
                mean = actor(norm_a(oa) * seen)
                std = log_std.exp().expand_as(mean)
                sample = mean + std * torch.randn_like(mean)
                logp = torch.distributions.Normal(mean, std).log_prob(sample).sum(1)
                value = critic(norm_c(oc)).squeeze(1)
            previous = residual.clone()
            residual[:] = sample.clamp(-1.0, 1.0)
            learning = age >= HOLD              # nothing to learn while the box is held for the robot
            fallen, dropped = physics_step(action)
            action = sonic()
            gap = box_rel() - nominal
            velocity = command.robot_anchor_lin_vel_w[:, :2] - command.anchor_lin_vel_w[:, :2]
            upright = side_of(box.data.root_quat_w)[:, 2].clamp(0.0, 1.0)
            reward = (0.5
                      + 1.0 * torch.exp(-(gap ** 2).sum(1) / 0.01)
                      + 0.5 * upright ** 4
                      + 1.0 * torch.exp(-(velocity ** 2).sum(1) / 0.25)
                      - 0.05 * (residual ** 2).mean(1) * 10
                      - 0.02 * ((residual - previous) ** 2).mean(1) * 10) * base.step_dt
            failed = fallen | dropped
            timeout = age >= EPISODE
            done = failed | timeout
            if timeout.any():                   # the episode goes on in value terms
                with torch.no_grad():
                    tail = critic(norm_c(observe(action)[1])).squeeze(1)
                reward = reward + 0.99 * tail * (timeout & ~failed)
            for key, item in zip(store, (oa, oc, sample, logp, value, reward, done.float(), learning.float())):
                store[key].append(item)
            falls += float(fallen.sum()); drops += float((dropped & ~fallen).sum())
            ended += float(done.sum()); survived += float((timeout & ~failed).sum())
            ids = torch.nonzero(done).flatten()
            if len(ids):
                with torch.inference_mode():
                    base._reset_idx(ids)
                set_loads(ids)
                place_arms(ids)
                age[ids], residual[ids] = 0.0, 0.0
                base.scene.write_data_to_sim()
                base.sim.forward()
                base.scene.update(0.0)
                raw = base.observation_manager.compute(update_history=True)
                obs = env.process_raw_obs(raw, True)
                action = sonic()
        with torch.no_grad():
            last = critic(norm_c(observe(action)[1])).squeeze(1)
        t = {k: torch.stack(v) for k, v in store.items()}
        advantage, gae = torch.zeros_like(t["reward"]), 0.0
        for i in reversed(range(STEPS)):
            alive = 1.0 - t["done"][i]
            following = last if i == STEPS - 1 else t["value"][i + 1]
            delta = t["reward"][i] + 0.99 * following * alive - t["value"][i]
            gae = delta + 0.99 * 0.95 * alive * gae
            advantage[i] = gae
        returns = advantage + t["value"]
        keep = t["mask"].flatten() > 0.5
        flat = {k: v.flatten(0, 1)[keep] for k, v in t.items()}
        if int(keep.sum()) < BATCHES * 64:       # every box is still being held for the robot
            continue
        adv, ret = advantage.flatten()[keep], returns.flatten()[keep]
        norm_a.update(flat["a"]); norm_c.update(flat["c"])
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        for _ in range(EPOCHS):
            for batch in torch.randperm(len(adv), device=dev).chunk(BATCHES):
                dist = torch.distributions.Normal(actor(norm_a(flat["a"][batch]) * seen), log_std.exp())
                ratio = (dist.log_prob(flat["act"][batch]).sum(1) - flat["logp"][batch]).exp()
                loss = (-torch.min(ratio * adv[batch], ratio.clamp(0.8, 1.2) * adv[batch]).mean()
                        + 0.5 * ((critic(norm_c(flat["c"][batch])).squeeze(1) - ret[batch]) ** 2).mean()
                        - 0.002 * dist.entropy().sum(1).mean())
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
        with torch.no_grad():
            log_std.clamp_(-2.5, -1.0)
        if iteration % 10 == 0 or iteration == iterations - 1:
            print("TRAIN it %4d reward/step %.3f falls %d drops %d full episodes %d of %d" % (
                iteration, float(flat["reward"].mean()) / base.step_dt, falls, drops, survived, ended), flush=True)
            torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "mean": norm_a.mean,
                        "var": norm_a.var, "iteration": iteration}, path)
    os._exit(0)


if __name__ == "__main__":
    main()
'''
(Path(namespace["REPO"]) / "carry_rl_run.py").write_text(head + LOOP)
