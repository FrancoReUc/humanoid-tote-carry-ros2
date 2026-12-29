"""Obstacle layouts of the zigzag route: (boxes, pallet, AGVs), in route_demo.py's format.

"A" is the layout of route_demo.py, "B" and "C" are two more set by hand and
"R<seed>" is a random one.
"""
import numpy as np
import route_demo as rd

LENGTHS = (4.0, 6.0, 8.6, 6.0, 9.6, 7.8, 10.0)
HAND_MADE = (
    (rd.BOXES, rd.PALLET, rd.AGVS),
    (((2, 2.5, 0.75, 0.2, 0.3), (2, 5.5, -0.75, 0.2, 0.3), (4, 3.0, 0.75, 0.2, 0.3),
      (6, 3.0, -0.75, 0.2, 0.3), (6, 6.5, 0.75, 0.2, 0.3)), (4, 6.5, -0.75),
     ((1, -1, 0.6, 1.0), (3, 1, 0.5, 1.0), (5, 1, 0.6, 1.0))),
    (((1, 2.3, -0.75, 0.2, 0.3), (2, 3.0, 0.75, 0.3, 0.2), (2, 6.0, -0.75, 0.2, 0.3),
      (4, 4.0, -0.75, 0.25, 0.25), (5, 3.5, 0.75, 0.2, 0.3), (6, 6.0, -0.75, 0.3, 0.3)), (6, 3.0, 0.75),
     ((3, 1, 0.7, 1.0), (3, -1, 0.5, 6.0))),
)


def random_layout(seed):
    rng = np.random.default_rng(seed)
    legs = rng.permutation(np.arange(1, 7))
    agv_legs, box_legs = legs[:3], legs[3:]
    agvs = tuple((int(i), int(rng.choice((-1, 1))), round(float(rng.uniform(0.5, 0.7)), 2),
                  round(float(rng.uniform(1.0, 6.0)), 1)) for i in agv_legs)
    boxes = []
    for i in box_legs:
        length, side = LENGTHS[i], int(rng.choice((-1, 1)))
        x = float(rng.uniform(2.0, length - 2.0 if length < 7 else length / 2 - 0.5))
        boxes.append((int(i), round(x, 2), 0.75 * side, 0.2, 0.3))
        if length >= 7:
            boxes.append((int(i), round(float(rng.uniform(x + 2.5, length - 1.5)), 2), -0.75 * side, 0.2, 0.3))
    pallet_leg, px, py = boxes.pop(int(rng.integers(len(boxes))))[:3]
    return tuple(boxes), (pallet_leg, px, py), agvs


def layout(name):
    if name.startswith("R"):
        return random_layout(int(name[1:]))
    return HAND_MADE["ABC".index(name)]
