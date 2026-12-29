"""Train the learned navigator with PPO on a planar simulator running on the GPU.

The robot moves according to the model fitted to SONIC (scripts/rl_fit_motion.py),
including its noise, and can fall with the fitted risk. Obstacles are the pallet,
the AGV and the rack faces; the LiDAR is cast against the same boxes. The critic
also sees the true state; the actor sees only what rl_nav.RLNavigator observes.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import rl_fit_motion as fit  # noqa: E402
from g1_tote_carry import rl_nav as nav  # noqa: E402

FRONT, BACK, HALF = 0.57, 0.2, 0.315          # robot plus tote
PALLET = (0.6, 0.4)                           # half extents
AGV = (0.47, 0.27)
BEAMS = 360
EPISODE = 400                                 # decisions (40 s)
CRITIC_EXTRA = 12
TRUE_STATE = CRITIC_EXTRA + 4                 # what the teacher sees
MIN_STD = 0.15
# Tuned on the simulator by cross-entropy search (see expert()).
EXPERT = (0.299, 0.402, 0.445, 0.975, 1.869, 1.086, 2.815, 0.194, 0.642, 0.427)
# The fit residual is mostly gait sway, which averages out on the robot; added as white
# noise every step it piled up into a robot far harder to steer than SONIC.
RESIDUAL_SHARE = 0.2
DRIFT = 0.04
# Curriculum: the goal moves further, then the AGV appears more often.
LEVELS = 12


def mlp(sizes):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


class Sim:
    def __init__(self, n, motion_path, device, noise=True):
        self.n, self.device, self.noise = n, device, noise
        ckpt = torch.load(motion_path, map_location=device, weights_only=False)
        self.motion, self.risk = fit.mlp(3).to(device), fit.mlp(1).to(device)
        self.motion.load_state_dict(ckpt["motion"])
        self.risk.load_state_dict(ckpt["risk"])
        self.motion.requires_grad_(False)
        self.risk.requires_grad_(False)
        self.residual = RESIDUAL_SHARE * ckpt["residual_std"].to(device)
        angles = -math.pi + 2.0 * math.pi * torch.arange(BEAMS, device=device) / BEAMS
        self.angles = angles
        self.scale = torch.tensor(nav.SCALE, device=device)
        z = lambda *shape: torch.zeros(*shape, device=device)
        H = fit.HISTORY
        self.pose, self.commands, self.moves = z(n, 3), z(n, H, 2), z(n, H, 3)
        self.seen_moves, self.seen_commands = z(n, nav.PAST, 3), z(n, nav.PAST, 2)
        self.scans = z(n, max(nav.STACK) + 1, nav.BINS)
        self.layout = z(n, 6)        # pallet x, y, agv x0, y, speed, delay
        self.bias = z(n, 3)          # pose estimate error of the episode
        self.drift = z(n, 3)         # motion scale error of the episode
        self.estimate = z(n, 3)
        self.t = torch.zeros(n, dtype=torch.long, device=device)
        self.action = z(n, 2)
        self.goal = torch.full((n,), nav.GOAL_X + 0.1, device=device)
        self.level = torch.zeros(n, dtype=torch.long, device=device)

    def rand(self, n, low, high):
        return low + (high - low) * torch.rand(n, device=self.device)

    def reset(self, mask, layouts=None):
        i = mask.nonzero(as_tuple=True)[0]
        n = len(i)
        if n == 0:
            return
        if layouts is None:
            # Some environments always train on the full task, which is also what gets reported.
            level = torch.where(i < self.n // 10, LEVELS - 1, self.level[i])
            self.goal[i] = torch.clamp(1.2 + 0.5 * level, max=nav.GOAL_X + 0.1)
            agv_share = torch.clamp((level - 6) / (LEVELS - 6), 0.0, 0.92)
            wide = torch.clamp(8 - level, min=0) * 0.05      # easier: pallet further to the side
            side = torch.where(torch.rand(n, device=self.device) < 0.5, 0.5, -0.5)
            x0 = self.rand(n, 5.5, 7.5)
            x0 = torch.where(torch.rand(n, device=self.device) < agv_share, x0, -3.5)     # else no AGV
            layout = torch.stack([
                self.rand(n, 2.0, 3.8), -side * (1 + 2 * wide) + self.rand(n, -0.05, 0.05), x0, side,
                self.rand(n, 0.3, 0.9), self.rand(n, 0.0, 4.5)], dim=1)
        else:
            layout = layouts[i]
            self.goal[i] = nav.GOAL_X + 0.1
        self.layout[i] = layout
        self.pose[i] = 0.0
        self.commands[i] = 0.0
        self.moves[i] = 0.0
        self.seen_moves[i] = 0.0
        self.seen_commands[i] = 0.0
        self.action[i] = 0.0
        self.t[i] = 0
        k = 1.0 if self.noise else 0.0
        self.bias[i] = k * torch.randn(n, 3, device=self.device) * torch.tensor([0.05, 0.04, 0.03], device=self.device)
        self.drift[i] = 1.0 + k * DRIFT * torch.randn(n, 3, device=self.device)
        self.estimate[i] = self.pose[i] + self.bias[i]
        first = self.lidar(i)
        self.scans[i] = first[:, None].expand(-1, self.scans.shape[1], -1)

    def advance(self, goal, done):
        """Up a level on reaching the goal, down (one time in three) on failing."""
        failed = done & ~goal & (torch.rand(self.n, device=self.device) < 0.33)
        self.level = torch.clamp(self.level + goal.long() - failed.long(), 0, LEVELS - 1)

    def agv_x(self, i=slice(None)):
        L = self.layout[i]
        run = torch.clamp(self.t[i] * nav.PERIOD - L[:, 5], min=0.0)
        return torch.clamp(L[:, 2] - L[:, 4] * run, min=-3.5)

    def lidar(self, i):
        """Binned ranges from the true position; the rack cut uses the estimated pose."""
        p, L = self.pose[i], self.layout[i]
        theta = p[:, 2:3] + self.angles
        dx, dy = torch.cos(theta), torch.sin(theta)
        ranges = torch.full_like(dx, nav.MAX_RANGE)
        for cx, cy, (hx, hy) in ((L[:, 0], L[:, 1], PALLET), (self.agv_x(i), L[:, 3], AGV)):
            ox, oy = (p[:, 0] - cx)[:, None], (p[:, 1] - cy)[:, None]
            t1, t2 = (-hx - ox) / dx, (hx - ox) / dx
            t3, t4 = (-hy - oy) / dy, (hy - oy) / dy
            near = torch.maximum(torch.minimum(t1, t2), torch.minimum(t3, t4))
            far = torch.minimum(torch.maximum(t1, t2), torch.maximum(t3, t4))
            ranges = torch.where((far > near) & (near > 0.1), torch.minimum(ranges, near), ranges)
        # Rack faces as the true pose sees them, then the same cut as at run time.
        for y, yaw, noisy in ((p[:, 1], p[:, 2], True), (self.estimate[i, 1], self.estimate[i, 2], False)):
            s = torch.sin(yaw[:, None] + self.angles)
            wall = torch.where(s > 0, (nav.WALL - y[:, None]) / s, (-nav.WALL - y[:, None]) / s)
            ranges = torch.where(wall > 0, torch.minimum(ranges, wall), ranges)
            if noisy and self.noise:
                ranges = ranges + 0.01 * torch.randn_like(ranges)
        return ranges.reshape(len(p), nav.BINS, -1).amin(dim=2) / nav.MAX_RANGE

    def observe(self):
        e = self.estimate
        state = torch.stack([e[:, 1], torch.sin(e[:, 2]), torch.cos(e[:, 2]), (self.goal - 0.1 - e[:, 0]) / nav.GOAL_X], 1)
        scans = [self.scans[:, -1 - back] for back in nav.STACK]
        actor = torch.cat(scans + [state, self.seen_commands.flatten(1), self.seen_moves.flatten(1)], dim=1)
        L, ax = self.layout, self.agv_x()
        wait = torch.clamp(L[:, 5] - self.t * nav.PERIOD, min=0.0)
        extra = torch.stack([
            self.pose[:, 0] / 5.0, self.pose[:, 1], self.pose[:, 2], (ax - self.pose[:, 0]) / 5.0, L[:, 3],
            L[:, 4], wait / 4.0, (L[:, 0] - self.pose[:, 0]) / 5.0, L[:, 1], self.t / EPISODE,
            self.commands[:, -1, 0], self.commands[:, -1, 1]], dim=1)
        return actor, torch.cat([actor, extra], dim=1)

    def overlap(self, margin):
        """Which robots touch the pallet, the AGV or a rack face (separating axes)."""
        x, y, yaw = self.pose[:, 0], self.pose[:, 1], self.pose[:, 2]
        c, s = torch.cos(yaw), torch.sin(yaw)
        front, back, half = FRONT + margin, BACK + margin, HALF + margin
        rx, ry = x + c * (front - back) / 2, y + s * (front - back) / 2
        ha, hb = (front + back) / 2, half
        wall = ry.abs() + s.abs() * ha + c.abs() * hb > nav.WALL
        hit = wall
        for cx, cy, (hx, hy) in ((self.layout[:, 0], self.layout[:, 1], PALLET), (self.agv_x(), self.layout[:, 3], AGV)):
            dx, dy = cx - rx, cy - ry
            apart = ((dx.abs() > hx + c.abs() * ha + s.abs() * hb) | (dy.abs() > hy + s.abs() * ha + c.abs() * hb)
                     | ((c * dx + s * dy).abs() > ha + c.abs() * hx + s.abs() * hy)
                     | ((c * dy - s * dx).abs() > hb + s.abs() * hx + c.abs() * hy))
            hit = hit | ~apart
        return hit

    def step(self, action):
        action = action.clamp(-1.0, 1.0)
        vx = 0.6 * action[:, 0]
        moving = vx.abs() >= 0.15
        magnitude = torch.clamp(vx.abs(), min=0.3)
        magnitude = torch.where(vx < 0, torch.clamp(magnitude, max=0.45), torch.clamp(magnitude, max=0.6))
        command = torch.stack([torch.where(moving, torch.sign(vx) * magnitude, 0.0),
                               torch.where(moving, 0.8 * action[:, 1], 0.0)], dim=1)
        self.commands = torch.cat([self.commands[:, 1:], command[:, None]], dim=1)
        features = torch.cat([self.commands.flatten(1), self.moves.flatten(1)], dim=1)
        move = self.motion(features)
        risk = torch.sigmoid(self.risk(features)[:, 0])
        if self.noise:
            move = move + self.residual * torch.randn_like(move)
        move = move * self.drift
        self.moves = torch.cat([self.moves[:, 1:], move[:, None]], dim=1)

        before, before_estimate = self.pose.clone(), self.estimate.clone()
        d = move * self.scale
        c, s = torch.cos(before[:, 2]), torch.sin(before[:, 2])
        self.pose = torch.stack([before[:, 0] + c * d[:, 0] - s * d[:, 1],
                                 before[:, 1] + s * d[:, 0] + c * d[:, 1], before[:, 2] + d[:, 2]], dim=1)
        self.t += 1
        jitter = 0.008 * torch.randn_like(self.pose) if self.noise else 0.0
        self.estimate = self.pose + self.bias + jitter

        ex = self.estimate - before_estimate
        c, s = torch.cos(before_estimate[:, 2]), torch.sin(before_estimate[:, 2])
        seen = torch.stack([c * ex[:, 0] + s * ex[:, 1], c * ex[:, 1] - s * ex[:, 0], ex[:, 2]], 1) / self.scale
        self.seen_moves = torch.cat([self.seen_moves[:, 1:], seen[:, None]], dim=1)
        self.seen_commands = torch.cat([self.seen_commands[:, 1:], command[:, None]], dim=1)
        self.scans = torch.cat([self.scans[:, 1:], self.lidar(slice(None))[:, None]], dim=1)

        hit = self.overlap(0.0)
        fell = (torch.rand(self.n, device=self.device) < risk * nav.PERIOD) & ~hit
        goal = (self.pose[:, 0] >= self.goal) & ~hit & ~fell
        timeout = (self.t >= EPISODE) & ~(hit | fell | goal)
        reward = 2.0 * (self.pose[:, 0] - before[:, 0]).clamp(-0.2, 0.2)
        reward = reward - 0.01 - 0.01 * (action - self.action).pow(2).sum(1) - 0.5 * risk * nav.PERIOD
        reward = reward - 0.02 * self.overlap(0.08).float()
        reward = reward + 10.0 * goal.float() - 8.0 * (hit | fell).float()
        # Training signal only: standing in the lane of an approaching AGV.
        ax, gap = self.agv_x(), self.agv_x() - self.pose[:, 0]
        lane = (self.pose[:, 1] - self.layout[:, 3]).abs() < AGV[1] + HALF + 0.05
        coming = (self.layout[:, 2] > 0) & (ax > -3.4) & (gap > -0.8) & (gap < 4.0)
        reward = reward - 0.08 * (lane & coming).float()
        self.action = action
        return reward, hit, fell, goal, timeout


def expert(sim, params):
    """Hand-written pilot on the true state, the demonstrator for imitation.

    params: (10,) or one row per environment. It steps out of the AGV lane, waits
    short of the pallet until the AGV has gone by, then walks round the pallet.
    """
    p = params.expand(sim.n, -1)
    aside, hold_x, around, passed, kp, max_head, turn, speed, lane, gone_margin = p.unbind(1)
    x, y, yaw = sim.pose.unbind(1)
    px, py, x0, agv_y = sim.layout[:, 0], sim.layout[:, 1], sim.layout[:, 2], sim.layout[:, 3]
    ax = sim.agv_x()
    gone = (x0 < 0) | (ax < x - gone_margin)
    target = torch.where(gone, -torch.sign(py) * around, -agv_y.sign() * aside)
    target = torch.where(x > px + passed, 0.0, target)
    heading = torch.maximum(torch.minimum((target - y) * kp, max_head), -max_head)
    hold = ~gone & (x > torch.minimum(hold_x, px - 1.4)) & ((y - agv_y).abs() > lane)
    forward = torch.where(hold, 0.0, speed.clamp(0.3, 0.6) / 0.6)
    return torch.stack([forward, torch.clamp((heading - yaw) * turn, -1.0, 1.0)], dim=1)


def teacher_view(critic_obs):
    """Pose and last commands as estimated, plus the true state of the world."""
    start = nav.BINS * len(nav.STACK)
    return torch.cat([critic_obs[:, start:start + 4], critic_obs[:, nav.OBS_SIZE:]], dim=1)


class Policy(nn.Module):
    def __init__(self, inputs=nav.OBS_SIZE):
        super().__init__()
        self.actor = mlp((inputs, 256, 256, 128, 2))
        self.critic = mlp((nav.OBS_SIZE + CRITIC_EXTRA, 256, 256, 128, 1))
        with torch.no_grad():
            self.actor[-1].weight *= 0.01
            self.actor[-1].bias.copy_(torch.tensor([0.5, 0.0]))     # start by walking forward
        self.log_std = nn.Parameter(torch.full((2,), math.log(0.5)))

    def dist(self, obs):
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp().clamp(MIN_STD, 1.0))


def export(policy, path):
    weights = {"layers": np.array(sum(isinstance(m, nn.Linear) for m in policy.actor))}
    linear = [m for m in policy.actor if isinstance(m, nn.Linear)]
    for i, m in enumerate(linear):
        weights[f"w{i}"] = m.weight.detach().cpu().numpy()
        weights[f"b{i}"] = m.bias.detach().cpu().numpy()
    np.savez(path, **weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--motion", default=str(ROOT / "outputs" / "rl" / "motion_model.pt"))
    parser.add_argument("--output", default=str(ROOT / "outputs" / "rl" / "policy"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--teacher", action="store_true", help="the actor sees the true state")
    parser.add_argument("--imitate", action="store_true", help="learn the hand-written expert from the LiDAR (DAgger)")
    parser.add_argument("--init", default=None, help="policy.pt whose actor PPO continues from")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda"
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    sim = Sim(args.envs, args.motion, device)
    policy = Policy(TRUE_STATE if args.teacher else nav.OBS_SIZE).to(device)
    view = (lambda o, c: teacher_view(c)) if args.teacher else (lambda o, c: o)
    if args.imitate:
        return distil(args, sim, policy, out, device)
    base_lr, warmup = 5e-4, 0
    if args.init:
        state = torch.load(args.init, map_location=device)
        policy.load_state_dict({k: v for k, v in state.items() if k.startswith("actor")}, strict=False)
        with torch.no_grad():
            policy.log_std.fill_(math.log(0.2))
        base_lr, warmup = 1e-4, 60      # the critic learns first, or it would undo the actor
    opt = torch.optim.Adam(policy.parameters(), lr=base_lr)
    N, T = args.envs, 32
    if args.init:
        sim.level[:] = LEVELS - 1
    sim.reset(torch.ones(N, dtype=torch.bool, device=device))
    # Spread the episode clocks so that the environments do not all end together.
    obs, critic_obs = sim.observe()
    buf = lambda *s: torch.zeros(T, N, *s, device=device)
    O, C, A = buf(nav.OBS_SIZE), buf(nav.OBS_SIZE + CRITIC_EXTRA), buf(2)
    LP, V, R, D = buf(), buf(), buf(), buf()
    counts, start = torch.zeros(4, device=device), time.time()
    for it in range(args.iterations):
        for g in opt.param_groups:
            g["lr"] = base_lr * (1.0 - 0.9 * it / args.iterations)
        with torch.no_grad():
            for t in range(T):
                seen = view(obs, critic_obs)
                dist = policy.dist(seen)
                action = dist.sample()
                if args.teacher:
                    O[t, :, :TRUE_STATE] = seen
                else:
                    O[t] = seen
                C[t], A[t] = critic_obs, action
                LP[t] = dist.log_prob(action).sum(1)
                V[t] = policy.critic(critic_obs)[:, 0]
                reward, hit, fell, goal, timeout = sim.step(action)
                done = hit | fell | goal | timeout
                if timeout.any():   # not a real end: keep the value of the state
                    reward = reward + 0.995 * timeout.float() * policy.critic(sim.observe()[1])[:, 0]
                R[t], D[t] = reward, done.float()
                full = torch.arange(N, device=device) < N // 10
                counts += torch.stack([(goal & full).sum(), (hit & full).sum(), (fell & full).sum(),
                                       (timeout & full).sum()]).float()
                sim.advance(goal, done)
                sim.reset(done)
                obs, critic_obs = sim.observe()
            value = policy.critic(critic_obs)[:, 0]
            advantage, running = torch.zeros_like(R), torch.zeros(N, device=device)
            for t in reversed(range(T)):
                following = value if t == T - 1 else V[t + 1]
                delta = R[t] + 0.995 * following * (1 - D[t]) - V[t]
                running = delta + 0.995 * 0.95 * (1 - D[t]) * running
                advantage[t] = running
            returns = advantage + V
        o, c, a, lp, adv, ret = (x.flatten(0, 1) for x in (O, C, A, LP, advantage, returns))
        if args.teacher:
            o = o[:, :TRUE_STATE]
        for _ in range(4):
            for i in torch.randperm(len(o), device=device).chunk(8):
                dist = policy.dist(o[i])
                ratio = torch.exp(dist.log_prob(a[i]).sum(1) - lp[i])
                n = (adv[i] - adv[i].mean()) / (adv[i].std() + 1e-6)
                pi_loss = -torch.minimum(ratio * n, ratio.clamp(0.8, 1.2) * n).mean()
                v_loss = (policy.critic(c[i])[:, 0] - ret[i]).pow(2).mean()
                bound = (dist.mean.abs() - 1.0).clamp(min=0).pow(2).sum(1).mean()
                if it < warmup:
                    pi_loss, bound = pi_loss * 0, bound * 0
                loss = pi_loss + 0.5 * v_loss - (0.0 if args.init else 0.01) * dist.entropy().sum(1).mean() + 0.1 * bound
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
        if it % 25 == 0 or it == args.iterations - 1:
            total = counts.sum().clamp(min=1)
            g, h, f, to = (counts / total * 100).tolist()
            print(f"it {it:4d} episodes={int(counts.sum()):6d} goal={g:5.1f}% contact={h:5.1f}% "
                  f"fall={f:5.1f}% timeout={to:5.1f}% level={sim.level.float().mean():.1f} std={policy.log_std.exp().mean():.2f} "
                  f"min={(time.time() - start) / 60:.1f}", flush=True)
            counts.zero_()
            torch.save(policy.state_dict(), out / "policy.pt")
            export(policy, out / "policy.npz")


def distil(args, sim, student, out, device):
    """Drive with the student, label every state with the expert's action, and regress (DAgger)."""
    params = torch.tensor(EXPERT, device=device)
    N, size = args.envs, 1_500_000
    memory_obs = torch.zeros(size, nav.OBS_SIZE, device=device)
    memory_action = torch.zeros(size, 2, device=device)
    filled, cursor, start = 0, 0, time.time()
    opt = torch.optim.Adam(student.actor.parameters(), lr=1e-3)
    sim.level[:] = LEVELS - 1
    sim.reset(torch.ones(N, dtype=torch.bool, device=device))
    obs, critic_obs = sim.observe()
    counts = torch.zeros(4, device=device)
    for it in range(args.iterations):
        with torch.no_grad():
            beta = max(0.0, 1.0 - it / 50)      # share of environments the teacher still drives
            for t in range(16):
                label = expert(sim, params)
                index = (torch.arange(N, device=device) + cursor) % size
                memory_obs[index], memory_action[index] = obs, label
                cursor, filled = (cursor + N) % size, min(size, filled + N)
                own = student.actor(obs)
                drive = torch.rand(N, device=device) < beta
                _, hit, fell, goal, timeout = sim.step(torch.where(drive[:, None], label, own))
                if beta == 0.0:
                    counts += torch.stack([goal.sum(), hit.sum(), fell.sum(), timeout.sum()]).float()
                sim.level[:] = LEVELS - 1
                sim.reset(hit | fell | goal | timeout)
                obs, critic_obs = sim.observe()
        for g in opt.param_groups:
            g["lr"] = 1e-3 * (1.0 - 0.9 * it / args.iterations)
        for _ in range(100):
            i = torch.randint(filled, (4096,), device=device)
            loss = (student.actor(memory_obs[i]) - memory_action[i]).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if it % 25 == 0 or it == args.iterations - 1:
            total = counts.sum().clamp(min=1)
            g, h, f, to = (counts / total * 100).tolist()
            print(f"it {it:4d} imitation_mse={loss.item():.4f} goal={g:5.1f}% contact={h:5.1f}% "
                  f"fall={f:5.1f}% timeout={to:5.1f}% min={(time.time() - start) / 60:.1f}", flush=True)
            counts.zero_()
            torch.save(student.state_dict(), out / "policy.pt")
            export(student, out / "policy.npz")


if __name__ == "__main__":
    main()
