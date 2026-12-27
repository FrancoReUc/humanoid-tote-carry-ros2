"""Train Unitree G1 lower-body PPO locomotion policies in MJX."""

import argparse
import json
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import optax
from flax import linen as nn

from g1_tote_carry import policy_interface as pi
from g1_tote_carry.mjx_locomotion_env import G1LocomotionEnv

ROOT = Path(__file__).resolve().parents[1]
HIDDEN = (512, 256, 128)


class ActorCritic(nn.Module):
    action_dim: int = pi.ACTION_DIM

    @nn.compact
    def __call__(self, obs):
        x = obs
        for h in HIDDEN:
            x = nn.elu(nn.Dense(h)(x))
        mean = nn.Dense(self.action_dim, kernel_init=nn.initializers.orthogonal(0.01))(x)
        log_std = self.param("log_std", nn.initializers.constant(-0.5), (self.action_dim,))
        v = obs
        for h in HIDDEN:
            v = nn.elu(nn.Dense(h)(v))
        value = nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.0))(v)[..., 0]
        return mean, log_std, value


def gaussian_log_prob(mean, log_std, action):
    var = jp.exp(2.0 * log_std)
    return -0.5 * jp.sum(jp.square((action - mean) / jp.exp(log_std)) + 2.0 * log_std + jp.log(2.0 * jp.pi), axis=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["mjx_dr", "mjx_no_dr"], required=True)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--unroll", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--minibatches", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--restore", default=None)
    args = parser.parse_args()

    tag = args.tag or args.mode
    ckpt_dir = ROOT / "checkpoints" / tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    env = G1LocomotionEnv(args.mode)
    net = ActorCritic()
    n = args.num_envs
    batch = n * args.unroll
    mb_size = batch // args.minibatches

    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.lr))
    key = jax.random.PRNGKey(args.seed)
    key, k_init, k_reset = jax.random.split(key, 3)
    params = net.init(k_init, jp.zeros((1, pi.OBS_DIM)))
    if args.restore:
        with open(args.restore, "rb") as f:
            params = jax.device_put(pickle.load(f)["params"])
    opt_state = optimizer.init(params)

    vreset = jax.vmap(env.reset)
    vstep = jax.vmap(env.step)
    states = vreset(jax.random.split(k_reset, n))

    def policy_stats(params, obs):
        mean, log_std, value = net.apply(params, obs)
        return mean, log_std, value

    @jax.jit
    def collect(params, states, key, ep_ret, ep_len):
        def body(carry, _):
            states, key, ep_ret, ep_len = carry
            key, k_act = jax.random.split(key)
            obs = states.obs
            mean, log_std, value = policy_stats(params, obs)
            noise = jax.random.normal(k_act, mean.shape)
            action = mean + jp.exp(log_std) * noise
            logp = gaussian_log_prob(mean, log_std, action)
            nxt = vstep(states, action)
            done = nxt.done > 0.5
            timeout = nxt.info["step"] >= 1000
            ep_ret = ep_ret + nxt.reward
            ep_len = ep_len + 1
            stats = (
                jp.sum(jp.where(done, ep_ret, 0.0)),
                jp.sum(jp.where(done, ep_len, 0.0)),
                jp.sum(done),
                jp.mean(nxt.metrics["vel_error"]),
            )
            key, k_r = jax.random.split(key)
            fresh = vreset(jax.random.split(k_r, n))
            merged = jax.tree.map(
                lambda a, b: jp.where(done.reshape(done.shape + (1,) * (a.ndim - 1)), a, b), fresh, nxt
            )
            trans = (obs, action, logp, value, nxt.reward, done & ~timeout, done)
            return (merged, key, jp.where(done, 0.0, ep_ret), jp.where(done, 0.0, ep_len)), (trans, stats)

        (states, key, ep_ret, ep_len), (traj, stats) = jax.lax.scan(
            body, (states, key, ep_ret, ep_len), None, args.unroll
        )
        _, _, last_value = policy_stats(params, states.obs)
        return states, key, ep_ret, ep_len, traj, stats, last_value

    def gae(rewards, values, terminated, dones, last_value, gamma=0.99, lam=0.95):
        def body(carry, xs):
            adv, next_value = carry
            reward, value, term, done = xs
            delta = reward + gamma * next_value * (1.0 - term) - value
            adv = delta + gamma * lam * (1.0 - done) * adv
            return (adv, value), adv

        _, adv = jax.lax.scan(body, (jp.zeros_like(last_value), last_value), (rewards, values, terminated, dones), reverse=True)
        return adv, adv + values

    def loss_fn(params, obs, actions, old_logp, adv, returns, clip=0.2):
        mean, log_std, value = policy_stats(params, obs)
        logp = gaussian_log_prob(mean, log_std, actions)
        ratio = jp.exp(logp - old_logp)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        pg = -jp.mean(jp.minimum(ratio * adv, jp.clip(ratio, 1 - clip, 1 + clip) * adv))
        v_loss = 0.5 * jp.mean(jp.square(value - returns))
        entropy = jp.mean(jp.sum(log_std + 0.5 * jp.log(2.0 * jp.pi * jp.e), axis=-1))
        return pg + v_loss - 0.005 * entropy, (pg, v_loss, entropy, jp.mean(log_std))

    @jax.jit
    def update(params, opt_state, traj, last_value, key, lr_scale):
        obs, actions, logp, values, rewards, terminated, dones = traj
        adv, returns = gae(rewards, values, terminated.astype(jp.float32), dones.astype(jp.float32), last_value)
        flat = lambda x: x.reshape((batch,) + x.shape[2:])
        data = (flat(obs), flat(actions), flat(logp), flat(adv), flat(returns))

        def epoch(carry, _):
            params, opt_state, key = carry
            key, k_perm = jax.random.split(key)
            perm = jax.random.permutation(k_perm, batch)
            shuffled = tuple(x[perm] for x in data)

            def minibatch(carry, i):
                params, opt_state = carry
                sl = lambda x: jax.lax.dynamic_slice_in_dim(x, i * mb_size, mb_size)
                mb = tuple(sl(x) for x in shuffled)
                (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, *mb)
                updates, opt_state = optimizer.update(grads, opt_state, params)
                updates = jax.tree.map(lambda u: u * lr_scale, updates)
                params = optax.apply_updates(params, updates)
                return (params, opt_state), aux

            (params, opt_state), aux = jax.lax.scan(minibatch, (params, opt_state), jp.arange(args.minibatches))
            return (params, opt_state, key), aux

        (params, opt_state, key), aux = jax.lax.scan(epoch, (params, opt_state, key), None, args.epochs)
        return params, opt_state, key, jax.tree.map(lambda x: jp.mean(x), aux)

    history = []
    ep_ret = jp.zeros(n)
    ep_len = jp.zeros(n)
    best_score = -1e9
    saved = {}
    start = time.time()
    steps_per_iter = batch
    early_iter = max(1, int(args.iterations * 0.1))
    mid_iter = max(1, int(args.iterations * 0.5))

    def save(name, params, step):
        path = ckpt_dir / f"{name}.pkl"
        with open(path, "wb") as f:
            pickle.dump({"params": jax.device_get(params), "step": step, "mode": args.mode, "hidden": HIDDEN}, f)
        saved[name] = str(path.relative_to(ROOT))
        print(f"saved {name} checkpoint at step {step}", flush=True)

    for it in range(1, args.iterations + 1):
        lr_scale = max(0.1, 1.0 - it / args.iterations)
        states, key, ep_ret, ep_len, traj, stats, last_value = collect(params, states, key, ep_ret, ep_len)
        params, opt_state, key, aux = update(params, opt_state, traj, last_value, key, lr_scale)
        ret_sum, len_sum, count, vel_err = [np.asarray(x) for x in stats]
        count_total = count.sum()
        mean_ret = float(ret_sum.sum() / count_total) if count_total > 0 else float("nan")
        mean_len = float(len_sum.sum() / count_total) if count_total > 0 else float("nan")
        steps = it * steps_per_iter
        row = {
            "iteration": it,
            "steps": steps,
            "episode_return": mean_ret,
            "episode_length": mean_len,
            "velocity_error": float(np.mean(vel_err)),
            "episodes": int(count_total),
            "policy_std": float(np.exp(aux[3])),
            "wall_time_s": time.time() - start,
        }
        history.append(row)
        if it % 10 == 0 or it == 1:
            sps = steps / (time.time() - start)
            print(
                f"[{tag}] it {it}/{args.iterations} steps {steps} return {mean_ret:.2f} "
                f"len {mean_len:.1f} vel_err {row['velocity_error']:.3f} std {row['policy_std']:.2f} "
                f"{sps:,.0f} steps/s",
                flush=True,
            )
        if it == early_iter:
            save("early", params, steps)
        if it == mid_iter:
            save("mid", params, steps)
        if count_total > 0 and it > early_iter:
            score = mean_ret
            if score > best_score:
                best_score = score
                save("best", params, steps)

    save("latest", params, steps)
    if "best" not in saved:
        save("best", params, steps)
    elapsed = time.time() - start
    result = {
        "mode": args.mode,
        "num_envs": n,
        "iterations": args.iterations,
        "unroll": args.unroll,
        "total_steps": args.iterations * steps_per_iter,
        "wall_time_s": elapsed,
        "steps_per_second": args.iterations * steps_per_iter / elapsed,
        "checkpoints": saved,
        "best_score": best_score,
        "history": history,
        "final": history[-1],
    }
    out = ROOT / "outputs" / f"phase2a_{tag}_training.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"done {tag}: {result['total_steps']} steps in {elapsed:.1f} s", flush=True)


if __name__ == "__main__":
    main()
