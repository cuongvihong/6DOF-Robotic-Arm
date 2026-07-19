#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray


def wrap_pi(a: np.ndarray) -> np.ndarray:
    """wrap angle to [-pi, pi] element-wise"""
    return np.arctan2(np.sin(a), np.cos(a))


class PID6DoFController(Node):
    """
    1 node PID điều khiển 6 khớp:
      Sub  /joint_states           (JointState)  -> q (actual)
      Sub  /desired_joint_states   (JointState)  -> q_des (from IK)
      Pub  /joint_commands         (Float64MultiArray) -> u[6]
    """

    def __init__(self):
        super().__init__("pid_6dof_controller")

        # ---------------- Parameters ----------------
        self.declare_parameter("joint_names",
                               ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"])
        self.declare_parameter("topic_joint_states", "/joint_states")
        self.declare_parameter("topic_desired", "/desired_joint_states")
        self.declare_parameter("topic_command", "/joint_commands")

        # mode: "velocity" or "effort"
        self.declare_parameter("mode", "velocity")

        # PID gains (vector 6 phần tử)
        self.declare_parameter("kp", [80.0, 80.0, 60.0, 30.0, 30.0, 20.0])
        self.declare_parameter("ki", [0.0,  0.0,  0.0,  0.0,  0.0,  0.0])
        self.declare_parameter("kd", [2.0,  2.0,  1.5,  0.8,  0.8,  0.5])

        # clamps
        self.declare_parameter("i_clamp", 1.0)    # clamp cho tích phân
        self.declare_parameter("u_clamp", 5.0)    # clamp output (rad/s nếu velocity, hoặc Nm nếu effort)

        # loop rate
        self.declare_parameter("rate_hz", 200.0)

        self.joint_names = list(self.get_parameter("joint_names").value)
        self.topic_joint_states = str(self.get_parameter("topic_joint_states").value)
        self.topic_desired = str(self.get_parameter("topic_desired").value)
        self.topic_command = str(self.get_parameter("topic_command").value)
        self.mode = str(self.get_parameter("mode").value).lower()

        self.kp = np.array(self.get_parameter("kp").value, dtype=float).reshape(6)
        self.ki = np.array(self.get_parameter("ki").value, dtype=float).reshape(6)
        self.kd = np.array(self.get_parameter("kd").value, dtype=float).reshape(6)

        self.i_clamp = float(self.get_parameter("i_clamp").value)
        self.u_clamp = float(self.get_parameter("u_clamp").value)
        self.rate_hz = float(self.get_parameter("rate_hz").value)

        if self.mode not in ("velocity", "effort"):
            raise ValueError("Parameter mode must be 'velocity' or 'effort'")

        # Pre-build diagonal gain matrices (nếu bạn muốn đúng “ma trận”)
        self.Kp = np.diag(self.kp)
        self.Ki = np.diag(self.ki)
        self.Kd = np.diag(self.kd)

        # ---------------- State ----------------
        self.q = None          # actual (6,)
        self.q_des = None      # desired (6,)
        self.I = np.zeros(6)   # integral
        self.e_prev = np.zeros(6)

        self._last_time = self.get_clock().now()

        # ---------------- ROS I/O ----------------
        self.sub_js = self.create_subscription(JointState, self.topic_joint_states, self.on_joint_states, 50)
        self.sub_des = self.create_subscription(JointState, self.topic_desired, self.on_desired, 50)
        self.pub_cmd = self.create_publisher(Float64MultiArray, self.topic_command, 50)

        self.timer = self.create_timer(1.0 / self.rate_hz, self.on_timer)

        self.get_logger().info(
            f"PID6DoFController started | mode={self.mode} | "
            f"Sub: {self.topic_joint_states}, {self.topic_desired} | Pub: {self.topic_command}"
        )

    # ---------------- Helpers ----------------
    def _extract_positions(self, msg: JointState) -> np.ndarray:
        """
        Lấy position theo đúng thứ tự joint_names.
        Nếu msg.name trống -> giả định msg.position đã đúng thứ tự 6 khớp.
        """
        if len(msg.position) < 6:
            raise ValueError("JointState.position must have at least 6 values")

        if msg.name and len(msg.name) >= 6:
            name_to_idx = {n: i for i, n in enumerate(msg.name)}
            vals = []
            for j in self.joint_names:
                if j not in name_to_idx:
                    raise ValueError(f"Missing joint '{j}' in JointState.name")
                vals.append(msg.position[name_to_idx[j]])
            return np.array(vals, dtype=float)
        else:
            return np.array(msg.position[:6], dtype=float)

    # ---------------- Callbacks ----------------
    def on_joint_states(self, msg: JointState):
        try:
            self.q = self._extract_positions(msg)
        except Exception as e:
            self.get_logger().error(f"joint_states parse error: {e}")

    def on_desired(self, msg: JointState):
        try:
            self.q_des = self._extract_positions(msg)
        except Exception as e:
            self.get_logger().error(f"desired_joint_states parse error: {e}")

    def on_timer(self):
        # cần đủ q và q_des
        if self.q is None or self.q_des is None:
            return

        now = self.get_clock().now()
        dt = (now - self._last_time).nanoseconds / 1e9
        self._last_time = now
        if dt <= 0.0:
            return

        # ---- PID vector/matrix form ----
        e = wrap_pi(self.q_des - self.q)              # (6,)
        de = (e - self.e_prev) / max(dt, 1e-6)        # (6,)

        self.I = self.I + e * dt
        self.I = np.clip(self.I, -self.i_clamp, self.i_clamp)

        # matrix form:
        u = (self.Kp @ e) + (self.Ki @ self.I) + (self.Kd @ de)  # (6,)
        u = np.clip(u, -self.u_clamp, self.u_clamp)

        self.e_prev = e

        # ---- Publish command ----
        out = Float64MultiArray()
        out.data = [float(x) for x in u]
        self.pub_cmd.publish(out)


def main():
    rclpy.init()
    node = PID6DoFController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
