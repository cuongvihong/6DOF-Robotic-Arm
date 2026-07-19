#!/usr/bin/env python3
import threading
import time
import serial
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
from sensor_msgs.msg import JointState


class SerialHW(Node):
    def __init__(self):
        super().__init__("serial_hw")

        # ===== Params =====
        self.declare_parameter("port1", "/dev/ttyUSB0")  # Arduino1
        self.declare_parameter("baud1", 2400)
        self.declare_parameter("port2", "/dev/ttyUSB1")  # Arduino2
        self.declare_parameter("baud2", 9600)

        # steps_per_rad for converting rad/s -> step/s
        # YOU MUST set these properly later.
        self.declare_parameter("steps_per_rad", [1000.0,1000.0,1000.0,1000.0,1000.0,1000.0])

        self.declare_parameter("joint_names", ["joint1","joint2","joint3","joint4","joint5","joint6"])

        # low baud => run slow
        self.declare_parameter("send_hz", 5.0)  # send commands to Arduino
        self.declare_parameter("pub_hz",  5.0)  # publish joint_states

        self.port1 = str(self.get_parameter("port1").value)
        self.baud1 = int(self.get_parameter("baud1").value)
        self.port2 = str(self.get_parameter("port2").value)
        self.baud2 = int(self.get_parameter("baud2").value)

        self.steps_per_rad = list(self.get_parameter("steps_per_rad").value)
        self.joint_names = list(self.get_parameter("joint_names").value)

        self.send_hz = float(self.get_parameter("send_hz").value)
        self.pub_hz = float(self.get_parameter("pub_hz").value)

        # ===== Serial open =====
        self.ser1 = serial.Serial(self.port1, self.baud1, timeout=0.3)
        self.ser2 = serial.Serial(self.port2, self.baud2, timeout=0.7)
        time.sleep(1.2)

        # ===== State =====
        # joints positions rad
        # q = [j1,j2,j3,j4,j5,j6]
        self.q = [0.0]*6

        # latest commanded joint velocities rad/s (from PID)
        self.latest_u = [0.0]*6

        self.lock = threading.Lock()
        self._stop = False

        # ===== ROS I/O =====
        self.sub_cmd = self.create_subscription(Float64MultiArray, "/joint_commands", self.on_cmd, 20)
        self.pub_js = self.create_publisher(JointState, "/joint_states", 20)

        # timers
        self.timer_send = self.create_timer(1.0/max(self.send_hz, 1e-6), self.send_commands)
        self.timer_pub  = self.create_timer(1.0/max(self.pub_hz,  1e-6), self.publish_joint_states)

        # reader threads
        threading.Thread(target=self.reader_arduino1, daemon=True).start()
        threading.Thread(target=self.reader_arduino2, daemon=True).start()

        self.get_logger().info(
            f"SerialHW started: A1 {self.port1}@{self.baud1}, A2 {self.port2}@{self.baud2}, send_hz={self.send_hz}, pub_hz={self.pub_hz}"
        )

    def destroy_node(self):
        self._stop = True
        try: self.ser1.close()
        except: pass
        try: self.ser2.close()
        except: pass
        super().destroy_node()

    # ===== callbacks =====
    def on_cmd(self, msg: Float64MultiArray):
        u = list(msg.data)
        if len(u) < 6:
            u = u + [0.0]*(6-len(u))
        u = u[:6]
        with self.lock:
            self.latest_u = u

    # ===== send commands 5Hz =====
    def send_commands(self):
        with self.lock:
            u = self.latest_u[:]

        # rad/s -> step/s integer
        sps = []
        for i in range(6):
            spr = float(self.steps_per_rad[i])
            sps.append(int(u[i] * spr))

        # Arduino1 controls joints 1,4,5,6 => s1 s4 s5 s6
        cmd1 = f"V {sps[0]} {sps[3]} {sps[4]} {sps[5]}\n"
        # Arduino2 controls joints 2,3 => s2 s3
        cmd2 = f"V {sps[1]} {sps[2]}\n"

        try:
            self.ser1.write(cmd1.encode())
        except Exception:
            pass

        try:
            self.ser2.write(cmd2.encode())
        except Exception:
            pass

    # ===== serial readers =====
    def reader_arduino1(self):
        # expects: E q4 q6
        while rclpy.ok() and not self._stop:
            try:
                line = self.ser1.readline().decode(errors="ignore").strip()
                if not line.startswith("E "):
                    continue
                parts = line.split()
                if len(parts) >= 3:
                    q4 = float(parts[1])
                    q6 = float(parts[2])
                    with self.lock:
                        self.q[3] = q4
                        self.q[5] = q6
            except Exception:
                continue

    def reader_arduino2(self):
        # expects: E q1 q2 q3 q5
        while rclpy.ok() and not self._stop:
            try:
                line = self.ser2.readline().decode(errors="ignore").strip()
                if not line.startswith("E "):
                    continue
                parts = line.split()
                if len(parts) >= 5:
                    q1 = float(parts[1])
                    q2 = float(parts[2])
                    q3 = float(parts[3])
                    q5 = float(parts[4])
                    with self.lock:
                        self.q[0] = q1
                        self.q[1] = q2
                        self.q[2] = q3
                        self.q[4] = q5
            except Exception:
                continue

    # ===== publish /joint_states =====
    def publish_joint_states(self):
        with self.lock:
            q = self.q[:]

        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = self.joint_names
        js.position = [float(x) for x in q]
        self.pub_js.publish(js)


def main(args=None):
    rclpy.init(args=args)
    node = SerialHW()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
