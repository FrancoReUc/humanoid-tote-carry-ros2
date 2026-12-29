from types import SimpleNamespace

from g1_tote_carry.fleet import Fleet

LAYOUT = SimpleNamespace(agv_x0=6.5, agv_y=-0.5, agv_speed=0.5, agv_delay_s=0.0, agv_end_x=-3.5)


def drive(position, seconds=10.0):
    fleet = Fleet(LAYOUT, lambda: position)
    for i in range(int(seconds / 0.01) + 1):
        x, v = fleet.state(i * 0.01)
    return fleet, x, v


def test_agv_stops_short_of_a_robot_in_its_lane():
    _, x, v = drive((2.0, -0.4, 0.0), seconds=15.0)
    assert v == 0.0 and x - 2.0 > 1.5


def test_agv_keeps_going_when_the_robot_is_out_of_the_lane():
    _, x, v = drive((2.0, 0.4, 0.0))
    assert v == -0.5 and x < 2.0


def test_agv_does_not_move_without_a_robot_position():
    _, x, v = drive(None)
    assert v == 0.0 and x == 6.5


def test_agv_waits_while_the_turned_tote_reaches_into_its_lane():
    _, _, v = drive((2.0, 0.2, -1.2), seconds=15.0)
    assert v == 0.0
