"""Export trained MJX locomotion policies to ONNX (47-dim obs -> 12-dim action)."""

import argparse
import pickle
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]


def export(checkpoint, output):
    with open(checkpoint, "rb") as f:
        params = pickle.load(f)["params"]["params"]
    layers = [params[f"Dense_{i}"] for i in range(4)]
    initializers = []
    nodes = []
    current = "obs"
    for i, layer in enumerate(layers):
        w = numpy_helper.from_array(np.asarray(layer["kernel"], dtype=np.float32), f"W{i}")
        b = numpy_helper.from_array(np.asarray(layer["bias"], dtype=np.float32), f"B{i}")
        initializers += [w, b]
        out = f"h{i}"
        nodes.append(helper.make_node("Gemm", [current, f"W{i}", f"B{i}"], [out]))
        if i < len(layers) - 1:
            nodes.append(helper.make_node("Elu", [out], [f"a{i}"], alpha=1.0))
            current = f"a{i}"
        else:
            current = out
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


def flax_action(checkpoint, obs):
    import os

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    import jax.numpy as jp

    with open(checkpoint, "rb") as f:
        params = pickle.load(f)["params"]["params"]
    x = jp.asarray(obs, dtype=jp.float32)
    for i in range(4):
        layer = params[f"Dense_{i}"]
        x = x @ layer["kernel"] + layer["bias"]
        if i < 3:
            x = jax.nn.elu(x)
    return np.asarray(x)


def parity(checkpoint, output, n=512):
    import onnxruntime as ort

    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    obs = rng.normal(0.0, 1.0, (n, 47)).astype(np.float32)
    ref = flax_action(checkpoint, obs)
    got = np.concatenate([session.run(["action"], {"obs": o[None]})[0] for o in obs])
    return float(np.max(np.abs(ref - got)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    export(args.checkpoint, Path(args.output))
    diff = parity(args.checkpoint, args.output)
    print(f"{args.output}: max_abs_diff {diff:.3e}")


if __name__ == "__main__":
    main()
