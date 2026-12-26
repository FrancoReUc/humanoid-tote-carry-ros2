"""Render the Phase 1 preview: warehouse aisle view and close view of the tote hold."""

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from g1_tote_carry import robot_spec as spec
from g1_tote_carry.upper_body_controller import BimanualUpperBodyController

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "assets" / "warehouse_tote_scene.xml"
OUTPUT = ROOT / "outputs" / "g1_warehouse_preview.png"

WIDTH, HEIGHT = 960, 720


def camera(lookat, distance, azimuth, elevation):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def main():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    controller = BimanualUpperBodyController(model)
    q_des, errors, _ = controller.solve_bimanual(data, spec.DEFAULT_TOTE_POS)
    controller.apply_position_targets(data, q_des)
    data.ctrl[controller.spec.legs.actuator_ids] = controller.spec.stand_ctrl[controller.spec.legs.actuator_ids]
    data.ctrl[controller.spec.waist.actuator_ids] = controller.spec.stand_ctrl[controller.spec.waist.actuator_ids]

    adr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tote_freejoint")]
    data.qpos[adr:adr + 3] = spec.DEFAULT_TOTE_POS
    data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    views = [
        camera([0.6, 0.0, 0.9], 3.6, 160, -10),
        camera([0.32, 0.0, 0.85], 1.55, 125, -12),
    ]
    images = []
    for cam in views:
        renderer.update_scene(data, cam)
        images.append(renderer.render().copy())
    renderer.close()

    divider = np.full((HEIGHT, 8, 3), 255, dtype=np.uint8)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate([images[0], divider, images[1]], axis=1)).save(OUTPUT)
    print(f"saved {OUTPUT}")
    print("hand-to-handle error [mm]: " + ", ".join(f"{k} {v * 1000:.3f}" for k, v in errors.items()))


if __name__ == "__main__":
    main()
