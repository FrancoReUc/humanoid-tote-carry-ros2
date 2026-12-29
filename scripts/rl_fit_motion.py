"""Fit the motion and fall-risk models of the fast RL simulator to SONIC recordings.

Every 0.1 s the motion model predicts the planar displacement in the body frame
(dx, dy, dyaw) from the last HISTORY commands and displacements. The risk model
predicts, from the same features, a fall within the next second. Both are judged
on episodes that were not used for fitting.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
HISTORY = 8
HORIZON = 30                      # 3 s open-loop rollout used for the report
SCALE = (0.06, 0.03, 0.08)        # typical dx, dy, dyaw per step
RISK_STEPS = 10


def load(path):
    """Episodes as (commands (n, 2), body-frame displacements (n - 1, 3), fell)."""
    z = np.load(path)
    episodes, start = [], 0
    for n, fell in zip(z["length"], z["fell"]):
        rows = z["data"][start:start + n]
        start += n
        cmd, pos, yaw = rows[:, :2], rows[:, 2:4], rows[:, 4]
        step = np.diff(pos, axis=0)
        c, s = np.cos(yaw[:-1]), np.sin(yaw[:-1])
        turn = np.angle(np.exp(1j * np.diff(yaw)))
        delta = np.stack([c * step[:, 0] + s * step[:, 1], c * step[:, 1] - s * step[:, 0], turn], axis=1)
        episodes.append((cmd.astype(np.float32), delta.astype(np.float32), bool(fell)))
    return episodes


def windows(episodes, length):
    """Windows of HISTORY past steps plus `length` further ones, padded with standing at the start."""
    commands, deltas, risk = [], [], []
    for cmd, delta, fell in episodes:
        c = np.concatenate([np.zeros((HISTORY, 2), np.float32), cmd[:len(delta)]])
        d = np.concatenate([np.zeros((HISTORY, 3), np.float32), delta / np.array(SCALE, np.float32)])
        for i in range(len(delta) - length + 1):
            commands.append(c[i:i + HISTORY + length])
            deltas.append(d[i:i + HISTORY + length])
            risk.append(fell and i + length >= len(delta) - RISK_STEPS)
    return (torch.tensor(np.array(commands)), torch.tensor(np.array(deltas)),
            torch.tensor(np.array(risk), dtype=torch.float32))


def features(commands, deltas, t):
    """Commands up to and including step t, displacements before it."""
    return torch.cat([commands[:, t - HISTORY + 1:t + 1].flatten(1), deltas[:, t - HISTORY:t].flatten(1)], dim=1)


def mlp(outputs):
    return nn.Sequential(nn.Linear(HISTORY * 5, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(),
                         nn.Linear(128, outputs))


def rollout(model, commands, deltas, length):
    """Open loop: after the first HISTORY steps the model feeds on its own predictions."""
    d = deltas[:, :HISTORY]
    for k in range(length):
        step = model(features(commands, d, HISTORY + k))
        d = torch.cat([d, step[:, None]], dim=1)
    return d[:, HISTORY:]


def path(deltas):
    """Positions reached by a sequence of scaled body-frame displacements."""
    d = deltas * torch.tensor(SCALE, device=deltas.device)
    yaw = torch.cumsum(d[..., 2], dim=1) - d[..., 2]
    x = torch.cumsum(torch.cos(yaw) * d[..., 0] - torch.sin(yaw) * d[..., 1], dim=1)
    y = torch.cumsum(torch.sin(yaw) * d[..., 0] + torch.cos(yaw) * d[..., 1], dim=1)
    return torch.stack([x, y], dim=-1)


def auc(score, label):
    order = np.argsort(score)
    rank = np.empty(len(score))
    rank[order] = np.arange(1, len(score) + 1)
    pos = label > 0.5
    return float((rank[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "outputs" / "rl" / "sonic_motion.npz"))
    parser.add_argument("--output", default=str(ROOT / "outputs" / "rl" / "motion_model.pt"))
    args = parser.parse_args()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    episodes = load(args.data)
    test = episodes[::10]
    train = [e for i, e in enumerate(episodes) if i % 10]

    model, risk_model = mlp(3).to(device), mlp(1).to(device)
    c, d, _ = (a.to(device) for a in windows(train, 10))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = 8000
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(len(c), (1024,), device=device)
        loss = (rollout(model, c[i], d[i], 10) - d[i, HISTORY:]).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()

    rc, rd, label = (a.to(device) for a in windows(train, 1))
    x = features(rc, rd, HISTORY)
    opt = torch.optim.AdamW(risk_model.parameters(), lr=1e-3, weight_decay=1e-2)
    for _ in range(3000):
        i = torch.randint(len(x), (2048,), device=device)
        loss = nn.functional.binary_cross_entropy_with_logits(risk_model(x[i])[:, 0], label[i])
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        tc, td, _ = (a.to(device) for a in windows(test, HORIZON))
        predicted, real = rollout(model, tc, td, HORIZON), td[:, HISTORY:]
        error = torch.linalg.norm(path(predicted) - path(real), dim=-1)
        # Reference: the robot does exactly what it is told (with SONIC's speed gain).
        ideal = torch.zeros_like(real)
        ideal[..., 0] = tc[:, HISTORY:, 0] * 0.1 / SCALE[0]
        ideal[..., 2] = tc[:, HISTORY:, 1] * 0.1 / SCALE[2]
        ideal_error = torch.linalg.norm(path(ideal) - path(real), dim=-1)
        yaw = lambda a: a[..., 2].sum(1) * SCALE[2]
        yaw_error = torch.rad2deg((yaw(predicted) - yaw(real)).abs())
        residual = (rollout(model, tc, td, 1)[:, 0] - td[:, HISTORY]).std(0)
        sc, sd, test_label = (a.to(device) for a in windows(test, 1))
        risk = torch.sigmoid(risk_model(features(sc, sd, HISTORY))[:, 0])
    report = {
        "train_episodes": len(train), "test_episodes": len(test),
        "position_error_m_after_1s": round(float(error[:, 9].median()), 3),
        "position_error_m_after_3s": round(float(error[:, -1].median()), 3),
        "position_error_m_after_3s_p90": round(float(error[:, -1].quantile(0.9)), 3),
        "ideal_robot_error_m_after_3s": round(float(ideal_error[:, -1].median()), 3),
        "yaw_error_deg_after_3s": round(float(yaw_error.median()), 1),
        "fall_risk_auc": round(auc(risk.cpu().numpy(), test_label.cpu().numpy()), 3),
        "test_fall_windows": int(test_label.sum()),
    }
    print(json.dumps(report, indent=1))
    torch.save({"motion": model.state_dict(), "risk": risk_model.state_dict(), "history": HISTORY,
                "scale": SCALE, "residual_std": residual.cpu(), "report": report}, args.output)


if __name__ == "__main__":
    main()
