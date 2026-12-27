"""Export an Isaac Lab (rsl_rl) G1 locomotion checkpoint to the shared 47 -> 12 ONNX interface."""

import argparse
from pathlib import Path

import numpy as np
import onnx

from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]


def load_actor(checkpoint):
    import torch
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
    layers = []
    i = 0
    while f"mlp.{i}.weight" in state:
        layers.append((state[f"mlp.{i}.weight"].numpy(), state[f"mlp.{i}.bias"].numpy()))
        i += 2
    norm = {k: v.numpy() for k, v in state.items() if k.startswith("obs_normalizer") and "mean" in k or k.endswith("_var")}
    return layers, state


def export(checkpoint, output):
    layers, state = load_actor(checkpoint)
    initializers, nodes = [], []
    current = "obs"
    if "obs_normalizer._mean" in state:
        mean = state["obs_normalizer._mean"].numpy().reshape(1, -1).astype(np.float32)
        var = state["obs_normalizer._var"].numpy().reshape(1, -1).astype(np.float32)
        initializers += [numpy_helper.from_array(mean, "mean"), numpy_helper.from_array(np.sqrt(var + 1e-8).astype(np.float32), "std")]
        nodes.append(helper.make_node("Sub", [current, "mean"], ["centered"]))
        nodes.append(helper.make_node("Div", ["centered", "std"], ["normed"]))
        current = "normed"
    for i, (w, b) in enumerate(layers):
        initializers += [
            numpy_helper.from_array(w.astype(np.float32), f"W{i}"),
            numpy_helper.from_array(b.astype(np.float32), f"B{i}"),
        ]
        nodes.append(helper.make_node("Gemm", [current, f"W{i}", f"B{i}"], [f"h{i}"], transB=1))
        if i < len(layers) - 1:
            nodes.append(helper.make_node("Elu", [f"h{i}"], [f"a{i}"], alpha=1.0))
            current = f"a{i}"
        else:
            current = f"h{i}"
    nodes.append(helper.make_node("Identity", [current], ["action"]))
    graph = helper.make_graph(
        nodes,
        "g1_locomotion_policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 47])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, 12])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output))
    return layers, state


def parity(checkpoint, output, n=512):
    import onnxruntime as ort

    layers, state = load_actor(checkpoint)
    rng = np.random.default_rng(0)
    obs = rng.normal(0.0, 1.0, (n, 47)).astype(np.float32)
    x = obs.copy()
    if "obs_normalizer._mean" in state:
        mean = state["obs_normalizer._mean"].numpy().reshape(1, -1)
        var = state["obs_normalizer._var"].numpy().reshape(1, -1)
        x = (x - mean) / np.sqrt(var + 1e-8)
    for i, (w, b) in enumerate(layers):
        x = x @ w.T + b
        if i < len(layers) - 1:
            x = np.where(x > 0, x, np.exp(x) - 1.0)
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    got = np.concatenate([session.run(["action"], {"obs": o[None]})[0] for o in obs])
    torch_out = torch_reference(checkpoint, obs)
    return float(np.max(np.abs(x - got))), float(np.max(np.abs(torch_out - got)))


def torch_reference(checkpoint, obs):
    import torch
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
    layers, _ = load_actor(checkpoint)
    x = torch.tensor(obs)
    if "obs_normalizer._mean" in state:
        x = (x - state["obs_normalizer._mean"]) / torch.sqrt(state["obs_normalizer._var"] + 1e-8)
    with torch.no_grad():
        for i, (w, b) in enumerate(layers):
            x = x @ torch.tensor(w).T + torch.tensor(b)
            if i < len(layers) - 1:
                x = torch.nn.functional.elu(x)
    return x.numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default=str(ROOT / "models" / "g1_isaac_sim2sim.onnx"))
    args = parser.parse_args()
    export(args.checkpoint, Path(args.output))
    np_diff, torch_diff = parity(args.checkpoint, args.output)
    print(f"{args.output}: numpy max_abs_diff {np_diff:.3e}, torch max_abs_diff {torch_diff:.3e}")


if __name__ == "__main__":
    main()
