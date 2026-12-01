"""OV5647 camera: /camera/image_raw (bgr8) and /camera/camera_info.

    ros2 launch nlos_camera camera.launch.py

Starts ov5647_camera_node with config/ov5647.yaml and remaps its private topics to /camera/*.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(get_package_share_directory("nlos_camera"), "config", "ov5647.yaml")
    return LaunchDescription([
        Node(
            package="nlos_camera",
            executable="ov5647_camera_node",
            name="ov5647_camera",
            parameters=[params],
            remappings=[
                ("~/image_raw", "/camera/image_raw"),
                ("~/camera_info", "/camera/camera_info"),
            ],
            output="screen",
        ),
    ])
