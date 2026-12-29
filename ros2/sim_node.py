"""Simulation node: MuJoCo bridge, navigation, arm control and telemetry.

The loop is lockstep: each state is published with a stamp and the physics only
advances when the joint targets with that stamp arrive.
"""

import csv
import time
from pathlib import Path

import mujoco
import numpy as np
import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import String

import common
import eval_agv_avoidance as ev
import eval_sonic_baseline as es
from g1_tote_carry import policy_interface as pi
from g1_tote_carry import sonic_task as st

NQ = es.sc.QPOS_DIM


def find_layout(name):
    """A named layout, or random_SEED_INDEX from the generator of validate_sonic."""
    if name.startswith("random_"):
        import validate_sonic
        _, seed, index = name.split("_")
        return validate_sonic.layouts(30, int(seed))[int(index)]
    return next(l for l in es.LAYOUTS if l.name == name)


class SimNode(Node):
    def __init__(self):
        super().__init__("g1_mujoco_sim")
        name = self.declare_parameter("layout", "agv_fast").value
        self.seconds = self.declare_parameter("seconds", 40.0).value
        self.realtime = self.declare_parameter("realtime", True).value
        self.show = self.declare_parameter("viewer", False).value
        self.log_path = Path(self.declare_parameter(
            "log", str(common.ROOT / "outputs" / "phase4" / "telemetry.csv")).value)
        layout = find_layout(name)
        self.sim = ev.AgvCarrySimulation(layout, ev.TOTE_MASS)
        es.apply_gains(self.sim)
        self.sim.reset()
        self.monitor = ev.CollisionMonitor(self.sim.model, self.sim.data)
        self.config = st.nav_config()
        self.navigator = ev.AvoidanceNavigator(self.sim.model, self.config)
        self.joint_names = [mujoco.mj_id2name(self.sim.model, mujoco.mjtObj.mjOBJ_JOINT, i)
                            for i in range(1, 1 + common.JOINT_NAMES_COUNT)]
        self.viewer = None
        if self.show:
            from mujoco import viewer
            self.viewer = viewer.launch_passive(self.sim.model, self.sim.data)
        self.joints_pub = self.create_publisher(JointState, common.JOINT_STATES, 10)
        self.imu_pub = self.create_publisher(Imu, common.IMU, 10)
        self.odom_pub = self.create_publisher(Odometry, common.ODOM, 10)
        self.cmd_pub = self.create_publisher(TwistStamped, common.CMD_VEL, 10)
        self.state_pub = self.create_publisher(String, common.STATE, 10)
        self.create_subscription(JointState, common.TARGETS, self.apply, 10)
        self.rows, self.done = [], False
        self.step_count, self.sent = 0, None
        self.started_wall = None
        self.command = np.zeros(3, dtype=np.float32)
        self.timer = self.create_timer(0.5, self.wait_for_controller)

    def wait_for_controller(self):
        # Volatile topics drop messages sent before discovery, so wait for all links.
        publishers = (self.joints_pub, self.imu_pub, self.odom_pub, self.cmd_pub)
        if all(p.get_subscription_count() for p in publishers) and self.count_publishers(common.TARGETS):
            self.timer.cancel()
            self.timer = self.create_timer(0.3, self.start)

    def start(self):
        self.timer.cancel()
        self.started_wall = time.monotonic()
        self.publish_state()

    def publish_state(self):
        sim, d = self.sim, self.sim.data
        self.command = self.navigator.command(sim.time, d)
        self.sent = self.step_count * int(round(pi.CONTROL_DT * 1e9))
        stamp = rclpy.time.Time(nanoseconds=self.sent).to_msg()
        joints = JointState()
        joints.header.stamp = stamp
        joints.name = self.joint_names
        joints.position = d.qpos[7:NQ].tolist()
        joints.velocity = d.qvel[6:6 + common.JOINT_NAMES_COUNT].tolist()
        quat = [float(v) for v in d.qpos[3:7]]
        imu = Imu()
        imu.header.stamp, imu.header.frame_id = stamp, "pelvis"
        o = imu.orientation
        o.w, o.x, o.y, o.z = quat
        w = imu.angular_velocity
        w.x, w.y, w.z = [float(v) for v in d.sensordata[sim.gyro:sim.gyro + 3]]
        odom = Odometry()
        odom.header.stamp, odom.header.frame_id, odom.child_frame_id = stamp, "world", "pelvis"
        p, o = odom.pose.pose.position, odom.pose.pose.orientation
        p.x, p.y, p.z = [float(v) for v in d.qpos[:3]]
        o.w, o.x, o.y, o.z = quat
        cmd = TwistStamped()
        cmd.header.stamp = stamp
        cmd.twist.linear.x, cmd.twist.linear.y = float(self.command[0]), float(self.command[1])
        cmd.twist.angular.z = float(self.command[2])
        self.joints_pub.publish(joints)
        self.imu_pub.publish(imu)
        self.odom_pub.publish(odom)
        self.cmd_pub.publish(cmd)
        self.state_pub.publish(String(data=self.navigator.state))

    def apply(self, msg):
        if self.done or common.stamp_key(msg.header.stamp) != self.sent:
            return
        sim, d = self.sim, self.sim.data
        es.step_sonic(sim, np.array(msg.position), self.monitor)
        self.step_count += 1
        yaw = ev.yaw_from_quat(d.qpos[3:7])
        self.rows.append({
            "t": round(sim.time, 3), "x": float(d.qpos[0]), "y": float(d.qpos[1]), "z": float(d.qpos[2]),
            "yaw": float(yaw), "cmd_vx": float(self.command[0]), "cmd_wz": float(self.command[2]),
            "vx": float(np.cos(yaw) * d.qvel[0] + np.sin(yaw) * d.qvel[1]),
            "agv_x": float(d.qpos[sim.agv_adr]), "state": self.navigator.state,
            **self.extra_fields(),
        })
        if self.viewer is not None:
            self.viewer.sync()
        if sim.fallen() or d.qpos[0] >= self.config.goal_x or sim.time >= self.seconds:
            self.finish()
            return
        if self.realtime:
            time.sleep(max(0.0, self.started_wall + sim.time - time.monotonic()))
        self.publish_state()

    def extra_fields(self):
        """Additional telemetry columns for subclasses."""
        return {}

    def write_log(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.rows[-1]))
            writer.writeheader()
            writer.writerows(self.rows)

    def finish(self):
        self.done = True
        self.write_log()
        summary = self.monitor.summary()
        self.get_logger().info(
            f"time={self.sim.time:.2f}s x={self.sim.data.qpos[0]:.3f} "
            f"goal={bool(self.sim.data.qpos[0] >= self.config.goal_x)} fell={self.sim.fallen()} "
            f"collisions={summary['collision_count']} log={self.log_path}")


def main():
    rclpy.init()
    node = SimNode()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=1.0)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node.viewer is not None:
            # close() only asks the render thread to stop; let it free its GL context.
            node.viewer.close()
            time.sleep(1.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
