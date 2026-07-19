#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import numpy as np

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped


# ===================== Math helpers =====================

def _normalize_quat_wxyz(q):
    q = np.asarray(q, dtype=float).reshape(4)
    n = np.linalg.norm(q)
    return q / n if n > 0 else np.array([1.0, 0.0, 0.0, 0.0])

def R2q_wxyz(R):
    R = np.asarray(R, dtype=float).reshape(3, 3)
    tr = R[0, 0] + R[1, 1] + R[2, 2]

    if tr > 0.0:
        S = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * S
        qx = (R[2, 1] - R[1, 2]) / S
        qy = (R[0, 2] - R[2, 0]) / S
        qz = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = math.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) * 2.0
        qw = (R[2, 1] - R[1, 2]) / S
        qx = 0.25 * S
        qy = (R[0, 1] + R[1, 0]) / S
        qz = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(max(0.0, 1.0 + R[1, 1] - R[0, 0] - R[2, 2])) * 2.0
        qw = (R[0, 2] - R[2, 0]) / S
        qx = (R[0, 1] + R[1, 0]) / S
        qy = 0.25 * S
        qz = (R[1, 2] + R[2, 1]) / S
    else:
        S = math.sqrt(max(0.0, 1.0 + R[2, 2] - R[0, 0] - R[1, 1])) * 2.0
        qw = (R[1, 0] - R[0, 1]) / S
        qx = (R[0, 2] + R[2, 0]) / S
        qy = (R[1, 2] + R[2, 1]) / S
        qz = 0.25 * S

    return _normalize_quat_wxyz([qw, qx, qy, qz])

def q_wxyz_to_R(q):
    q = _normalize_quat_wxyz(q)
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=float)

def slerp_wxyz(q0, q1, u):
    q0 = _normalize_quat_wxyz(q0)
    q1 = _normalize_quat_wxyz(q1)

    dotp = float(np.dot(q0, q1))
    if dotp < 0.0:
        q1 = -np.asarray(q1)
        dotp = -dotp

    if dotp > 0.9995:
        q = np.asarray(q0) + u*(np.asarray(q1) - np.asarray(q0))
        return _normalize_quat_wxyz(q)

    dotp = max(-1.0, min(1.0, dotp))
    theta = math.acos(dotp)
    den = math.sin(theta)

    s0 = math.sin((1.0 - u)*theta)
    s1 = math.sin(u*theta)
    q = (s0*np.asarray(q0) + s1*np.asarray(q1)) / den
    return _normalize_quat_wxyz(q)

def Rotation_Trajectory(t, t0, RA, tf, RB):
    if tf == t0:
        return np.asarray(RB, dtype=float).reshape(3, 3)
    u = (t - t0) / (tf - t0)
    u = max(0.0, min(1.0, float(u)))
    qA = R2q_wxyz(RA)
    qB = R2q_wxyz(RB)
    q = slerp_wxyz(qA, qB, u)
    return q_wxyz_to_R(q)

def Position_Trajectory(t, t0, p0, v0, tf, pf, vf):
    p0 = np.asarray(p0, dtype=float).reshape(3)
    v0 = np.asarray(v0, dtype=float).reshape(3)
    pf = np.asarray(pf, dtype=float).reshape(3)
    vf = np.asarray(vf, dtype=float).reshape(3)

    h = float(tf - t0)
    if h == 0.0:
        return p0.copy()

    tau = float(t - t0)

    a0 = p0
    a1 = v0
    a2 = (3*(pf - p0) - (2*v0 + vf)*h) / (h*h)
    a3 = (2*(p0 - pf) + (v0 + vf)*h) / (h*h*h)

    return a0 + a1*tau + a2*(tau**2) + a3*(tau**3)

def yaw_deg_to_Rz(yaw_deg):
    a = math.radians(float(yaw_deg))
    return np.array([
        [math.cos(a), -math.sin(a), 0.0],
        [math.sin(a),  math.cos(a), 0.0],
        [0.0,          0.0,         1.0],
    ], dtype=float)

class Waypoint:
    def __init__(self, p, v, R):
        self.p = np.asarray(p, dtype=float).reshape(3)
        self.v = np.asarray(v, dtype=float).reshape(3)
        self.R = np.asarray(R, dtype=float).reshape(3, 3)

def Trajectory_Generation_N(t, waypoints, T, loop: bool):
    """
    - Nếu loop=True: chạy vòng lặp (t mod T)
    - Nếu loop=False: chạy 1 lần, clamp t về [0, T]
    """
    N = len(waypoints)
    if N < 2:
        wp = waypoints[0]
        return wp.p, wp.R

    T = float(T)
    if T <= 0.0:
        wp = waypoints[0]
        return wp.p, wp.R

    segT = T / N

    if loop:
        t_in = t % T
        base = math.floor(t / T) * T
    else:
        t_in = max(0.0, min(T, t))
        base = 0.0

    k = int(math.floor(t_in / segT))
    if k >= N:
        k = N - 1

    t0 = base + k * segT
    t1 = base + (k + 1) * segT

    wp0 = waypoints[k]
    wp1 = waypoints[(k + 1) % N]

    p = Position_Trajectory(t_in if not loop else t, t0, wp0.p, wp0.v, t1, wp1.p, wp1.v)
    R = Rotation_Trajectory(t_in if not loop else t, t0, wp0.R, t1, wp1.R)
    return p, R


# ===================== ROS2 Trajectory Node =====================

class TrajectoryNode(Node):
    """
    Sub: /trajectory_cmd (std_msgs/String)
      - "wp x y z vx vy vz [yaw_deg]"
      - "done"  -> start
      - "reset" -> clear + stop

    Pub: /target_pose (geometry_msgs/PoseStamped)

    params:
      tf:    chu kỳ (giây)
      rate:  publish rate
      times: số chu kỳ chạy rồi dừng
             - times=1: chạy 1 vòng rồi stop (KHÔNG lặp)
             - times=N: chạy N vòng rồi stop
             - times=0: chạy vô hạn (lặp mãi)
    """
    def __init__(self):
        super().__init__("trajectory_node")

        self.declare_parameter("tf", 6.0)
        self.declare_parameter("rate", 50.0)
        self.declare_parameter("frame_id", "world")
        self.declare_parameter("topic_pose", "/target_pose")
        self.declare_parameter("topic_cmd", "/trajectory_cmd")
        self.declare_parameter("times", 1)  # ✅ mới: số vòng chạy, 0 = vô hạn

        self.tf = float(self.get_parameter("tf").value)
        self.rate = float(self.get_parameter("rate").value)
        self.frame_id = str(self.get_parameter("frame_id").value)
        self.topic_pose = str(self.get_parameter("topic_pose").value)
        self.topic_cmd = str(self.get_parameter("topic_cmd").value)
        self.times = int(self.get_parameter("times").value)

        self.pose_pub = self.create_publisher(PoseStamped, self.topic_pose, 10)
        self.cmd_sub = self.create_subscription(String, self.topic_cmd, self.on_cmd, 10)

        self.waypoints = []
        self.running = False
        self.t0 = None

        self.timer = self.create_timer(1.0 / self.rate, self.on_timer)
        self.get_logger().info(f"TrajectoryNode ready. Sub {self.topic_cmd}, Pub {self.topic_pose}, times={self.times}")

    def on_cmd(self, msg: String):
        s = msg.data.strip()
        if not s:
            return

        low = s.lower()

        if low == "reset":
            self.waypoints.clear()
            self.running = False
            self.t0 = None
            self.get_logger().info("Reset: cleared waypoints, stopped.")
            return

        if low == "done":
            if len(self.waypoints) < 2:
                self.get_logger().error("Need at least 2 waypoints before done.")
                return
            self.running = True
            self.t0 = self.get_clock().now()
            self.get_logger().info(f"Start trajectory with {len(self.waypoints)} waypoints. tf={self.tf}s, times={self.times}")
            return

        if low.startswith("wp"):
            parts = s.replace(",", " ").split()
            nums = []
            for tok in parts[1:]:
                try:
                    nums.append(float(tok))
                except:
                    self.get_logger().error("Bad wp format. Use: wp x y z vx vy vz [yaw_deg]")
                    return

            if len(nums) not in (6, 7):
                self.get_logger().error("wp needs 6 or 7 numbers: x y z vx vy vz [yaw_deg]")
                return

            x, y, z, vx, vy, vz = nums[:6]
            yaw = nums[6] if len(nums) == 7 else 0.0

            self.waypoints.append(Waypoint([x, y, z], [vx, vy, vz], yaw_deg_to_Rz(yaw)))
            self.get_logger().info(f"Added wp[{len(self.waypoints)-1}] p=({x:.3f},{y:.3f},{z:.3f}) yaw={yaw:.2f}")
            return

        self.get_logger().warn("Unknown command. Use: wp ... | done | reset")

    def on_timer(self):
        if not self.running or self.t0 is None:
            return

        now = self.get_clock().now()
        t = (now - self.t0).nanoseconds / 1e9

        # ✅ dừng sau khi chạy đủ times vòng (times=0 => chạy vô hạn)
        if self.times > 0:
            total = self.tf * self.times
            if t >= total:
                self.running = False
                self.get_logger().info("Trajectory finished -> stopped publishing (not looping).")
                return

        loop = (self.times == 0)  # times=0 thì loop vô hạn, times>0 thì chạy 1 lần (vì ta stop)

        p, R = Trajectory_Generation_N(t, self.waypoints, self.tf, loop=loop)
        q_wxyz = R2q_wxyz(R)  # w,x,y,z
        qx, qy, qz, qw = float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3]), float(q_wxyz[0])

        out = PoseStamped()
        out.header.stamp = now.to_msg()
        out.header.frame_id = self.frame_id
        out.pose.position.x = float(p[0])
        out.pose.position.y = float(p[1])
        out.pose.position.z = float(p[2])
        out.pose.orientation.x = qx
        out.pose.orientation.y = qy
        out.pose.orientation.z = qz
        out.pose.orientation.w = qw

        self.pose_pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = TrajectoryNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
