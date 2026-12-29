"""Simulation node for SLAM and Nav2.

Publishes /scan, /clock and the odom to base_link transform from drifting
odometry, and walks by /cmd_vel. The built-in navigator is not used.

In Nav2 mode a backward command stops the robot (Nav2 is configured forward
only) and a turn without forward speed becomes a slow arc.

With sensed:=true /cmd_vel is ignored: the built-in navigator walks on the LiDAR
scan, the map and the AMCL pose (see perception.py).

With mapping:=true the pallet and the AGV are removed and the robot walks down
the aisle by itself from its true pose, standing in for a person with a joystick.
The AGV of a layout starts with the first non-zero command.
"""

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from rclpy.time import Time
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformBroadcaster, TransformException, TransformListener

import common
from sim_node import SimNode
import mujoco
from g1_tote_carry import fleet, lidar, perception, rl_nav, vehicle_camera
from g1_tote_carry import sonic_task as st
from g1_tote_carry.navigation import yaw_from_quat

SCAN_EVERY = 5          # control steps: 10 Hz
COMMAND_TIMEOUT = 0.5   # s of simulated time


class ExternalCommand:
    """Stands in for the navigator: the command is the last /cmd_vel received."""

    state = "EXTERNAL"

    def __init__(self):
        self.value, self.time = np.zeros(3, dtype=np.float32), None
        self.first_motion = None

    def command(self, t, data):
        if self.time is None or t - self.time > COMMAND_TIMEOUT:
            return np.zeros(3, dtype=np.float32)
        vx, wz = max(float(self.value[0]), 0.0), float(self.value[2])
        if vx < 0.05:
            vx = 0.1 if abs(wz) > 0.15 else 0.0
        if vx == 0.0:
            wz = 0.0
        elif self.first_motion is None:
            self.first_motion = t
        return np.array([vx, 0.0, wz], dtype=np.float32)


class MappingDriver:
    """Walks to the end of the aisle and stands there."""

    state = "MAPPING"
    first_motion = None

    def command(self, t, data):
        x, y = data.qpos[0], data.qpos[1]
        if t < 2.0 or x >= 5.0:
            return np.zeros(3, dtype=np.float32)
        wz = np.clip(-1.0 * y - 1.5 * yaw_from_quat(data.qpos[3:7]), -0.6, 0.6)
        return np.array([0.35, 0.0, wz], dtype=np.float32)


class SensedCommand:
    """The built-in navigator on the LiDAR scan, the map and the AMCL pose."""

    first_motion = None

    def __init__(self, navigator):
        self.navigator = navigator

    @property
    def state(self):
        return self.navigator.state

    def command(self, t, data):
        cmd = self.navigator.command(t, data)
        if self.first_motion is None and np.any(cmd):
            self.first_motion = t
        return cmd


class NavSimNode(SimNode):
    def __init__(self):
        super().__init__()
        self.mapping = self.declare_parameter("mapping", False).value
        self.sensed = self.declare_parameter("sensed", False).value
        self.record_path = self.declare_parameter("record", "").value   # .npz for render_sensed.py
        self.frames = []
        map_path = self.declare_parameter("map", str(common.ROOT / "assets" / "maps" / "aisle.yaml")).value
        self.camera = self.declare_parameter("camera", False).value   # AGV detector on the head camera
        self.fleet = self.declare_parameter("fleet", False).value     # the AGV yields to the robot
        self.rl = self.declare_parameter("rl", "none").value          # weights of the learned navigator
        d = self.sim.data
        if self.mapping:
            m = self.sim.model
            m.body_pos[m.body("pallet").id][0] = -50.0
            m.body_pos[m.body("agv").id][1] = 50.0
            mujoco.mj_forward(m, d)
            self.navigator = MappingDriver()
        else:
            if self.sensed and self.rl != "none":
                self.navigator = SensedCommand(rl_nav.RLNavigator(self.sim.model, self.rl, pose_source=self.estimated_pose))
            elif self.sensed:
                # The estimate can read ahead of the robot, so aim a little past the judged goal.
                config = st.nav_config(goal_x=self.config.goal_x + 0.15)
                self.navigator = SensedCommand(perception.SensedNavigator(
                    self.sim.model, map_path, config, pose_source=self.estimated_pose,
                    vehicle_camera=vehicle_camera.VehicleCamera(self.sim.model) if self.camera else None))
            else:
                self.navigator = ExternalCommand()
            if self.fleet:
                # The fleet only knows the position the robot reports.
                self.sim.fleet = fleet.Fleet(self.sim.layout, self.reported_position)
            agv = self.sim.set_agv
            self.sim.set_agv = lambda t: agv(
                0.0 if self.navigator.first_motion is None else t - self.navigator.first_motion)
        if self.mapping:
            self.config = st.nav_config(goal_x=np.inf)
        elif not self.sensed:
            self.config = st.nav_config(goal_x=4.75)
        self.truth = {}
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.lidar = lidar.PlanarLidar(self.sim.model)
        self.odometry = lidar.DriftingOdometry(d.qpos[0], d.qpos[1], yaw_from_quat(d.qpos[3:7]))
        self.clock_pub = self.create_publisher(Clock, "/clock", 10)
        self.scan_pub = self.create_publisher(LaserScan, "/scan", 10)
        self.drift_pub = self.create_publisher(Odometry, "/odom", 10)
        self.tf = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        mount = TransformStamped()
        mount.header.frame_id, mount.child_frame_id = "base_link", "lidar"
        self.static_tf.sendTransform(mount)
        if not self.sensed:
            self.create_subscription(Twist, "/cmd_vel", self.receive_command, 10)

    def receive_command(self, msg):
        self.navigator.value = np.array([msg.linear.x, 0.0, msg.angular.z], dtype=np.float32)
        self.navigator.time = self.sim.time

    def estimated_pose(self, t, data):
        """Latest map to base_link transform: AMCL correction on the drifting odometry."""
        try:
            found = self.tf_buffer.lookup_transform("map", "base_link", Time())
        except TransformException:
            return None
        p, q = found.transform.translation, found.transform.rotation
        return p.x, p.y, yaw_from_quat((q.w, q.x, q.y, q.z))

    def record(self):
        """One video frame: true state, estimate and what the navigator sees."""
        nav = self.navigator.navigator
        pose = self.estimated_pose(self.sim.time, self.sim.data)
        self.frames.append((self.sim.time, self.sim.data.qpos.copy(), np.array(pose or (np.nan,) * 3),
                            nav._scan.points.copy(), nav._scan.moving.copy(), nav.state))

    def write_log(self):
        super().write_log()
        if not (self.record_path and self.frames):
            return
        t, qpos, pose, points, moving, state = zip(*self.frames)
        np.savez_compressed(
            self.record_path, layout=self.get_parameter("layout").value, t=t, qpos=qpos, pose=pose,
            counts=[len(p) for p in points], points=np.vstack(points), moving=np.concatenate(moving), state=state)

    def extra_fields(self):
        return {"loc_error": self.localization_error(), "pose_age_s": self.pose_age()}

    def reported_position(self):
        if not self.sensed:
            return perception.true_pose(self.sim.time, self.sim.data)
        return self.estimated_pose(self.sim.time, self.sim.data)

    def pose_age(self):
        """How old the latest map to base_link transform is."""
        try:
            stamp = self.tf_buffer.lookup_transform("map", "base_link", Time()).header.stamp
        except TransformException:
            return ""
        return round(self.sim.time - (stamp.sec + stamp.nanosec * 1e-9), 3)

    def localization_error(self):
        """Distance between the map to base_link transform and the true pose at its stamp."""
        try:
            found = self.tf_buffer.lookup_transform("map", "base_link", Time())
        except TransformException:
            return ""
        stamp = found.header.stamp
        key = round((stamp.sec + stamp.nanosec * 1e-9) / 0.02)
        if key not in self.truth:
            return ""
        p, (x, y) = found.transform.translation, self.truth[key]
        return round(float(np.hypot(p.x - x, p.y - y)), 4)

    def publish_state(self):
        d = self.sim.data
        stamp = rclpy.time.Time(nanoseconds=int(round(self.sim.time * 1e9))).to_msg()
        self.clock_pub.publish(Clock(clock=stamp))
        x, y, yaw = float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7])
        self.truth[round(self.sim.time / 0.02)] = (x, y)
        ox, oy, oyaw = (float(v) for v in self.odometry.update(x, y, yaw))
        transform = TransformStamped()
        transform.header.stamp, transform.header.frame_id, transform.child_frame_id = stamp, "odom", "base_link"
        transform.transform.translation.x, transform.transform.translation.y = ox, oy
        transform.transform.rotation.z, transform.transform.rotation.w = np.sin(oyaw / 2), np.cos(oyaw / 2)
        self.tf.sendTransform(transform)
        odom = Odometry()
        odom.header, odom.child_frame_id = transform.header, "base_link"
        odom.pose.pose.position.x, odom.pose.pose.position.y = ox, oy
        odom.pose.pose.orientation = transform.transform.rotation
        self.drift_pub.publish(odom)
        if self.step_count % SCAN_EVERY == 0:
            scan = LaserScan()
            scan.header.stamp, scan.header.frame_id = stamp, "lidar"
            scan.angle_min, scan.angle_max = float(lidar.ANGLES[0]), float(lidar.ANGLES[-1])
            scan.angle_increment = float(lidar.ANGLES[1] - lidar.ANGLES[0])
            scan.range_min, scan.range_max = lidar.RANGE_MIN, lidar.RANGE_MAX
            scan.ranges = self.lidar.scan(d, x, y, yaw).astype(np.float32).tolist()
            self.scan_pub.publish(scan)
        if self.sensed and self.record_path and self.step_count % 2 == 0:
            self.record()
        super().publish_state()


def main():
    rclpy.init()
    node = NavSimNode()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=1.0)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
