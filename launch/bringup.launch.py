from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([

        # ========= SERIAL → ARDUINO =========
        Node(
            package="robotarm",
            executable="serial_hw",
            name="serial_hw",
            output="screen",
            parameters=[{
                "port1": "/dev/ttyUSB0",   # Arduino 1 (9600)
                "baud1": 9600,
                "port2": "/dev/ttyUSB2",   # Arduino 2 (2400) — đổi nếu có 2 port
                "baud2": 2400,
                "send_hz": 5.0,
                "pub_hz": 5.0
            }]
        ),

        # ========= PID =========
        Node(
            package="robotarm",
            executable="pid",
            name="pid",
            output="screen",
        ),

        # ========= IK =========
        Node(
            package="robotarm",
            executable="ik",
            name="ik",
            output="screen",
        ),

        # ========= TRAJECTORY =========
        Node(
            package="robotarm",
            executable="trajec",
            name="trajec",
            output="screen",
            parameters=[{
                "times": 1
            }]
        ),
    ])
