import numpy as np

from g1_tote_carry import perception as pc


def line(x0, x1, y0, y1, n=12):
    return np.stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n)], axis=1)


def run(tracker, frames):
    moving = None
    for i, points in enumerate(frames):
        moving = tracker.update(0.1 * i, points)
    return moving


def test_approaching_face_is_moving():
    assert run(pc.Tracker(), [line(4.0 - 0.04 * i, 4.0 - 0.04 * i, -0.7, -0.3) for i in range(20)]).all()


def test_standing_face_is_static():
    assert not run(pc.Tracker(), [line(2.2, 2.2, 0.1, 0.9)] * 20).any()


def test_sideways_slide_from_a_heading_error_is_static():
    assert not run(pc.Tracker(), [line(2.2, 2.2, 0.1 + 0.02 * i, 0.9 + 0.02 * i) for i in range(20)]).any()


def test_side_face_cut_by_the_field_of_view_is_static():
    assert not run(pc.Tracker(), [line(2.2 + 0.04 * i, 3.4, 0.1, 0.1) for i in range(20)]).any()


def test_clusters_split_on_gaps_and_join_across_the_wrap():
    points = np.vstack([line(1, 1, 0, 0.2), line(3, 3, 0, 0.2), line(1, 1, -0.2, -0.05)])
    groups = pc.clusters(points)
    assert sorted(len(g) for g in groups) == [12, 24]
