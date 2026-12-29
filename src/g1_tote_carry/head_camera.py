"""A forward camera at the height of the robot head, rendered with MuJoCo."""

import mujoco
import numpy as np

from g1_tote_carry.navigation import yaw_from_quat

WIDTH, HEIGHT = 640, 480
FOVY_DEG = 70.0
HEAD_FORWARD = 0.10      # m, ahead of the pelvis
HEAD_ABOVE = 0.50        # m, above the pelvis
PITCH_DEG = -20.0
CLASSES = {"agv": ("agv_",), "pallet_load": ("pallet_", "crate_")}


def camera_at(position, yaw, pitch_deg=PITCH_DEG):
    """A free MuJoCo camera whose eye is at position, looking along yaw and pitch."""
    pitch = np.radians(pitch_deg)
    forward = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = np.asarray(position) + forward
    camera.distance, camera.azimuth, camera.elevation = 1.0, np.degrees(yaw), pitch_deg
    return camera


def head_pose(data):
    yaw = yaw_from_quat(data.qpos[3:7])
    x, y, z = data.qpos[0:3]
    return np.array([x + HEAD_FORWARD * np.cos(yaw), y + HEAD_FORWARD * np.sin(yaw), z + HEAD_ABOVE]), yaw


class HeadCamera:
    def __init__(self, model):
        model.vis.global_.fovy = FOVY_DEG
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, WIDTH)
        model.vis.global_.offheight = max(model.vis.global_.offheight, HEIGHT)
        self.renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
        # Antialiasing blends segmentation ids at edges, so labels need their own context.
        samples, model.vis.quality.offsamples = model.vis.quality.offsamples, 0
        self.seg_renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
        self.seg_renderer.enable_segmentation_rendering()
        model.vis.quality.offsamples = samples
        self.class_of_geom = np.full(model.ngeom, -1)
        for index, prefixes in enumerate(CLASSES.values()):
            for g in range(model.ngeom):
                if model.geom(g).name.startswith(prefixes):
                    self.class_of_geom[g] = index

    def render(self, data, camera=None):
        self.renderer.update_scene(data, camera=camera or camera_at(*head_pose(data)))
        return self.renderer.render()

    def labels(self, data, camera=None):
        """Class index per pixel, -1 where there is no labelled object. Simulator truth."""
        self.seg_renderer.update_scene(data, camera=camera or camera_at(*head_pose(data)))
        seg = self.seg_renderer.render()
        ids, kinds = seg[..., 0], seg[..., 1]
        is_geom = (kinds == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
        out = np.full(ids.shape, -1, dtype=np.int8)
        out[is_geom] = self.class_of_geom[ids[is_geom]]
        return out
