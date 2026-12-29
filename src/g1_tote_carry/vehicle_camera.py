"""Tell which LiDAR hits belong to an AGV, using the head camera and a YOLO11 detector.

The detector is the ONNX model of the separate agv-synthetic-detector project.
"""

from pathlib import Path

import numpy as np

from g1_tote_carry import head_camera as hc

MODEL = Path(__file__).resolve().parents[3] / "agv-synthetic-detector" / "models" / "agv_pallet_seg.onnx"
AGV_CLASS = 0
CONFIDENCE = 0.5
SIZE = 640
PAD = (SIZE - hc.HEIGHT) // 2
HIT_HEIGHTS = (0.15, 0.25)     # m, where an AGV body shows up in the picture
REACH = 3                      # pixels around a projected hit


class VehicleCamera:
    def __init__(self, model, path=MODEL):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.camera = hc.HeadCamera(model)

    def mask(self, image):
        """Pixels of the camera image that the detector marks as AGV."""
        square = np.full((SIZE, SIZE, 3), 114, dtype=np.float32)
        square[PAD:PAD + hc.HEIGHT] = image
        out, protos = self.session.run(None, {self.session.get_inputs()[0].name:
                                              (square.transpose(2, 0, 1)[None] / 255.0)})
        out, protos = out[0], protos[0]
        classes = len(out) - 4 - len(protos)
        found = np.nonzero(out[4 + AGV_CLASS] > CONFIDENCE)[0]
        side = protos.shape[1]
        union = np.zeros((side, side), dtype=bool)
        if len(found):
            # Overlapping duplicates are harmless here, so take the union instead of suppressing them.
            found = found[np.argsort(-out[4 + AGV_CLASS, found])][:30]
            logits = (out[4 + classes:, found].T @ protos.reshape(len(protos), -1)).reshape(-1, side, side)
            yy, xx = np.mgrid[0:side, 0:side] * (SIZE / side)
            for logit, (cx, cy, w, h) in zip(logits, out[:4, found].T):
                union |= (logit > 0.0) & (np.abs(xx - cx) <= w / 2) & (np.abs(yy - cy) <= h / 2)
        full = union.repeat(SIZE // side, axis=0).repeat(SIZE // side, axis=1)
        return full[PAD:PAD + hc.HEIGHT]

    def see(self, data, ranges, bearings):
        """True per LiDAR hit that falls on the AGV in the picture."""
        mask = self.mask(self.camera.render(data))
        if not mask.any():
            return np.zeros(len(ranges), dtype=bool)
        return in_mask(mask, ranges, bearings, float(data.qpos[2]))


def in_mask(mask, ranges, bearings, pelvis_z):
    """Project hits (relative to the pelvis) into the head camera and look them up in mask."""
    pitch = np.radians(hc.PITCH_DEG)
    focal = 0.5 * hc.HEIGHT / np.tan(np.radians(hc.FOVY_DEG) / 2)
    hit = np.zeros(len(ranges), dtype=bool)
    ahead = ranges * np.cos(bearings) - hc.HEAD_FORWARD
    right = -ranges * np.sin(bearings)
    for height in HIT_HEIGHTS:
        up = height - (pelvis_z + hc.HEAD_ABOVE)
        depth = ahead * np.cos(pitch) + up * np.sin(pitch)
        above = -ahead * np.sin(pitch) + up * np.cos(pitch)
        with np.errstate(divide="ignore", invalid="ignore"):
            u = hc.WIDTH / 2 + focal * right / depth
            v = hc.HEIGHT / 2 - focal * above / depth
        inside = (depth > 0.1) & (u >= 0) & (u < hc.WIDTH) & (v >= 0) & (v < hc.HEIGHT)
        for i in np.nonzero(inside)[0]:
            r, c = int(v[i]), int(u[i])
            hit[i] |= mask[max(r - REACH, 0):r + REACH + 1, max(c - REACH, 0):c + REACH + 1].any()
    return hit
