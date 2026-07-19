#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import numpy as np

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState


# ===================== Your IK code =====================

def MDH(d, theta, a_i_1, alpha_i_1):
    return np.array([
        [np.cos(theta), -np.sin(theta), 0, a_i_1],
        [np.cos(alpha_i_1) * np.sin(theta), np.cos(alpha_i_1) * np.cos(theta), -np.sin(alpha_i_1), -d * np.sin(alpha_i_1)],
        [np.sin(alpha_i_1) * np.sin(theta), np.sin(alpha_i_1) * np.cos(theta),  np.cos(alpha_i_1),  d * np.cos(alpha_i_1)],
        [0, 0, 0, 1]
    ], dtype=float)

class InverseKinematicsSolver:
    def __init__(self):
        self.the4_prev = 0.0
        self.the6_prev = 0.0
        self.Q_prev = None

    @staticmethod
    def wrap21(x):
        return np.clip(x, -1.0, 1.0)

    def fcn(self, Px, Py, Pz, R):
        R = np.asarray(R, dtype=float).reshape(3, 3)

        T07 = np.array([
            [R[0, 0], R[0, 1], R[0, 2], Px],
            [R[1, 0], R[1, 1], R[1, 2], Py],
            [R[2, 0], R[2, 1], R[2, 2], Pz],
            [0.0,     0.0,     0.0,     1.0]
        ], dtype=float)

        d1 = 37.5; d2 = 146.7; d3 = 15.0
        l2 = 160.0; l3 = 138.1; l4 = 20.0

        T67 = MDH(l4, 0.0, 0.0, 0.0)
        T06 = T07 @ np.linalg.inv(T67)
        Xc, Yc, Zc = T06[0, 3], T06[1, 3], T06[2, 3]

        den = float(np.sqrt(Xc**2 + Yc**2))
        if den < 1e-9:
            # trường hợp pose ở ngay trục z (Xc≈Yc≈0) -> chọn q1 = 0 để tránh NaN
            s1 = 0.0
        else:
            s1 = float(Yc / den)
        s1 = self.wrap21(s1)
            
        c1 = np.sqrt(1.0 - s1**2)

        q1 = np.zeros(2)
        q1[0] = np.arctan2(s1, c1)
        q1[1] = np.arctan2(-s1, c1)

        K = np.zeros(2)
        K[0] = ((Xc*np.cos(q1[0]) + Yc*np.sin(q1[0]) - d1)**2 + (Zc - d2)**2 - d3**2 - l2**2 - l3**2) / (2*l2)
        K[1] = ((Xc*np.cos(q1[1]) + Yc*np.sin(q1[1]) - d1)**2 + (Zc - d2)**2 - d3**2 - l2**2 - l3**2) / (2*l2)

        P = np.zeros(2)
        P[0] = np.sqrt(max(0.0, d3**2 + l3**2 - K[0]**2))
        P[1] = np.sqrt(max(0.0, d3**2 + l3**2 - K[1]**2))

        q3 = np.zeros(4)
        q3[0] = np.arctan2(d3, l3) - np.arctan2(K[0],  P[0])
        q3[1] = np.arctan2(d3, l3) - np.arctan2(K[0], -P[0])
        q3[2] = np.arctan2(d3, l3) - np.arctan2(K[1],  P[1])
        q3[3] = np.arctan2(d3, l3) - np.arctan2(K[1], -P[1])

        a = np.zeros(2)
        a[0] = Xc*np.cos(q1[0]) + Yc*np.sin(q1[0]) - d1
        a[1] = Xc*np.cos(q1[1]) + Yc*np.sin(q1[1]) - d1
        b = Zc - d2

        a11 = l3*np.cos(q3) + d3*np.sin(q3)
        a12 = l2 + d3*np.cos(q3) - l3*np.sin(q3)
        a21 = d3*np.cos(q3) - l3*np.sin(q3) + l2
        a22 = -d3*np.sin(q3) - l3*np.cos(q3)

        c2 = np.zeros(4); s2 = np.zeros(4)
        for i in range(4):
            denom = (a11[i]*a22[i] - a21[i]*a12[i])
            aa = a[0 if i < 2 else 1]
            c2[i] = (aa*a22[i] - b*a12[i]) / denom
            s2[i] = (b*a11[i] - aa*a21[i]) / denom
            c2[i] = self.wrap21(c2[i]); s2[i] = self.wrap21(s2[i])

        q2 = np.array([np.arctan2(s2[i], c2[i]) for i in range(4)], dtype=float)

        c5 = np.zeros(4)
        c5[0] = (R[0,2]*np.cos(q2[0]+q3[0])*np.cos(q1[0]) - R[2,2]*np.sin(q2[0]+q3[0]) + R[1,2]*np.cos(q2[0]+q3[0])*np.sin(q1[0]))
        c5[1] = (R[0,2]*np.cos(q2[1]+q3[1])*np.cos(q1[0]) - R[2,2]*np.sin(q2[1]+q3[1]) + R[1,2]*np.cos(q2[1]+q3[1])*np.sin(q1[0]))
        c5[2] = (R[0,2]*np.cos(q2[2]+q3[2])*np.cos(q1[1]) - R[2,2]*np.sin(q2[2]+q3[2]) + R[1,2]*np.cos(q2[2]+q3[2])*np.sin(q1[1]))
        c5[3] = (R[0,2]*np.cos(q2[3]+q3[3])*np.cos(q1[1]) - R[2,2]*np.sin(q2[3]+q3[3]) + R[1,2]*np.cos(q2[3]+q3[3])*np.sin(q1[1]))
        c5 = np.array([self.wrap21(x) for x in c5], dtype=float)
        s5 = np.sqrt(1.0 - c5**2)

        q5 = np.zeros(8)
        for i in range(4):
            q5[2*i+0] = np.arctan2( s5[i], c5[i])
            q5[2*i+1] = np.arctan2(-s5[i], c5[i])

        pairs = [(0,0),(0,0),(1,1),(1,1),(2,2),(2,2),(3,3),(3,3)]
        q4 = np.zeros(8); q6 = np.zeros(8)

        for i,(i23a,i23b) in enumerate(pairs):
            q1_use = q1[0] if i < 4 else q1[1]
            s4 = (R[1,2]*np.cos(q1_use) - R[0,2]*np.sin(q1_use)) / np.sin(q5[i])
            c4 = (R[0,2]*np.sin(q2[i23a]+q3[i23b])*np.cos(q1_use)
                  +R[2,2]*np.cos(q2[i23a]+q3[i23b])
                  +R[1,2]*np.sin(q2[i23a]+q3[i23b])*np.sin(q1_use)) / (-np.sin(q5[i]))
            s4 = self.wrap21(s4)
            q4[i] = np.arctan2(s4, c4)

            num_s6 = (R[0,1]*np.cos(q2[i23a]+q3[i23b])*np.cos(q1_use)
                      -R[2,1]*np.sin(q2[i23a]+q3[i23b])
                      +R[1,1]*np.cos(q2[i23a]+q3[i23b])*np.sin(q1_use))
            num_c6 = (R[0,0]*np.cos(q2[i23a]+q3[i23b])*np.cos(q1_use)
                      -R[2,0]*np.sin(q2[i23a]+q3[i23b])
                      +R[1,0]*np.cos(q2[i23a]+q3[i23b])*np.sin(q1_use))
            s6 = self.wrap21(num_s6 / (-np.sin(q5[i])))
            c6 = self.wrap21(num_c6 / ( np.sin(q5[i])))
            q6[i] = np.arctan2(s6, c6)

        N = np.vstack([
            [q1[0], q2[0], q3[0], q4[0], q5[0], q6[0]],
            [q1[0], q2[0], q3[0], q4[1], q5[1], q6[1]],
            [q1[0], q2[1], q3[1], q4[2], q5[2], q6[2]],
            [q1[0], q2[1], q3[1], q4[3], q5[3], q6[3]],
            [q1[1], q2[2], q3[2], q4[4], q5[4], q6[4]],
            [q1[1], q2[2], q3[2], q4[5], q5[5], q6[5]],
            [q1[1], q2[3], q3[3], q4[6], q5[6], q6[6]],
            [q1[1], q2[3], q3[3], q4[7], q5[7], q6[7]],
        ])
        N = N.astype(float)


        if self.Q_prev is None:
            self.Q_prev = N[0].copy()

        def wrap_angle(x):
            return np.arctan2(np.sin(x), np.cos(x))

        dists = [np.linalg.norm(wrap_angle(N[i]-self.Q_prev)) for i in range(8)]
        Q_out = N[int(np.argmin(dists))]
        self.Q_prev = Q_out.copy()

        the1, the2, the3, the4, the5, the6 = Q_out
        if abs(the5) < 1e-5:
            the4 = self.the4_prev
            the6 = self.the6_prev
        self.the4_prev = the4
        self.the6_prev = the6
        return the1, the2, the3, the4, the5, the6


def quat_xyzw_to_R(qx, qy, qz, qw):
    n = math.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
    if n == 0.0:
        qw,qx,qy,qz = 1.0,0.0,0.0,0.0
    else:
        qx,qy,qz,qw = qx/n, qy/n, qz/n, qw/n
    return np.array([
        [1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw), 2*(qx*qz+qy*qw)],
        [2*(qx*qy+qz*qw), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw)],
        [2*(qx*qz-qy*qw), 2*(qy*qz+qx*qw), 1-2*(qx*qx+qy*qy)]
    ], dtype=float)


# ===================== ROS2 IK Node =====================

class IKNode(Node):
    def __init__(self):
        super().__init__("ik_node")
        self.declare_parameter("topic_pose", "/target_pose")
        self.declare_parameter("topic_js", "/desired_joint_states")

        self.topic_pose = str(self.get_parameter("topic_pose").value)
        self.topic_js = str(self.get_parameter("topic_js").value)

        self.solver = InverseKinematicsSolver()
        self.pose_sub = self.create_subscription(PoseStamped, self.topic_pose, self.on_pose, 20)
        self.joint_pub = self.create_publisher(JointState, self.topic_js, 20)

        self.get_logger().info(f"IKNode ready. Sub {self.topic_pose}, Pub {self.topic_js}")

    def on_pose(self, msg: PoseStamped):
        Px = msg.pose.position.x
        Py = msg.pose.position.y
        Pz = msg.pose.position.z
        qx = msg.pose.orientation.x
        qy = msg.pose.orientation.y
        qz = msg.pose.orientation.z
        qw = msg.pose.orientation.w

        R = quat_xyzw_to_R(qx, qy, qz, qw)

        try:
            the1, the2, the3, the4, the5, the6 = self.solver.fcn(Px, Py, Pz, R)
        except Exception as e:
            self.get_logger().error(f"IK solver error: {e}")
            return

        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = ["joint1","joint2","joint3","joint4","joint5","joint6"]
        js.position = [float(the1), float(the2), float(the3), float(the4), float(the5), float(the6)]
        self.joint_pub.publish(js)


def main():
    rclpy.init()
    node = IKNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
