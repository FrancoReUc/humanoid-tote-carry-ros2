"""Controller node: SONIC ONNX models from robot state and velocity command."""

import numpy as np
import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState

import common
import eval_sonic_baseline as es
from g1_tote_carry import sonic_task as st


class SonicNode(Node):
    def __init__(self):
        super().__init__("sonic_controller")
        models = self.declare_parameter("models", str(es.DEFAULT_MODELS)).value
        gain = self.declare_parameter("speed_gain", st.SPEED_GAIN).value
        self.task = st.SonicTask(es.sc.SonicController(models), speed_gain=gain)
        self.started = False
        self.pending = {}
        self.publisher = self.create_publisher(JointState, common.TARGETS, 10)
        for kind, msg_type, topic in (("joints", JointState, common.JOINT_STATES), ("imu", Imu, common.IMU),
                                      ("odom", Odometry, common.ODOM), ("cmd", TwistStamped, common.CMD_VEL)):
            self.create_subscription(msg_type, topic, lambda m, k=kind: self.receive(k, m), 10)

    def receive(self, kind, msg):
        key = common.stamp_key(msg.header.stamp)
        sample = self.pending.setdefault(key, {})
        sample[kind] = msg
        if len(sample) == 4:
            self.pending = {k: v for k, v in self.pending.items() if k > key}
            self.control(sample)

    def control(self, sample):
        pose, joints, imu, cmd = sample["odom"].pose.pose, sample["joints"], sample["imu"], sample["cmd"]
        p, o = pose.position, pose.orientation
        quat = np.array([o.w, o.x, o.y, o.z])
        qpos = np.concatenate([[p.x, p.y, p.z], quat, joints.position])
        if not self.started:
            self.task.reset(qpos)
            self.started = True
        w = imu.angular_velocity
        command = np.array([cmd.twist.linear.x, cmd.twist.linear.y, cmd.twist.angular.z], dtype=np.float32)
        targets = self.task.targets(qpos, np.array(joints.velocity), np.array([w.x, w.y, w.z]), quat, command)
        out = JointState()
        out.header.stamp = joints.header.stamp
        out.name = joints.name
        out.position = [float(v) for v in targets]
        self.publisher.publish(out)


def main():
    rclpy.init()
    node = SonicNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
