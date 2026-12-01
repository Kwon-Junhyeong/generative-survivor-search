"""2D LiDAR (PACECAT LDS-50C-E-12) -> /scan in the `laser` frame.

Needs the vendor packages `pacecat` and `base` from github.com/BlueSeaLidar/PacecatLidar2D
(ros2/ folder) in the workspace, and the Jetson wired port at 192.168.158.15/24.
Driver parameters (network, angle masks, resampling): config/lidar.yaml.

    ros2 launch nlos_bringup lidar.launch.py
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(get_package_share_directory("nlos_bringup"), "config", "lidar.yaml")
    return LaunchDescription([
        Node(
            package="pacecat",
            executable="pacecat_node",
            name="pacecat_node",
            parameters=[params],
            output="screen",
            emulate_tty=True,
        ),
    ])
