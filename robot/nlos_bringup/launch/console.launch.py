"""Sensors that need no motor power, plus the web console: microphone capture (nlos_audio), camera
(nlos_camera), robot model / TF (robot_state_publisher) and the console (nlos_viewer) on http://<robot IP>:8080.
LiDAR is optional (it runs on the motor battery): lidar:=true.

    ros2 launch nlos_bringup console.launch.py [lidar:=true] [camera:=false] [port:=8080] [rsp:=false]

mapping.launch.py starts this together with the drive base and SLAM (with rsp:=false, because
base.launch.py already runs robot_state_publisher).
"""
import os

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _robot_state_publisher(context):
    """robot_state_publisher with the URDF built from robot.yaml, or nothing when rsp is false."""
    if LaunchConfiguration("rsp").perform(context).lower() not in ("true", "1"):
        return []
    share = get_package_share_directory("nlos_bringup")
    with open(os.path.join(share, "config", "robot.yaml"), encoding="utf-8") as f:
        robot = yaml.safe_load(f)
    description = xacro.process_file(
        os.path.join(share, "urdf", "nlos.urdf.xacro"),
        mappings={k: str(robot[k]) for k in ("wheel_radius", "wheel_separation", "counts_per_rev", "max_counts_per_sec")}
        | {"serial_port": robot["serial_port"]},
    ).toxml()
    return [Node(package="robot_state_publisher", executable="robot_state_publisher",
                 parameters=[{"robot_description": description}])]


def generate_launch_description():
    here = os.path.join(get_package_share_directory("nlos_bringup"), "launch")
    cam_params = os.path.join(get_package_share_directory("nlos_camera"), "config", "ov5647.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("lidar", default_value="false"),
        DeclareLaunchArgument("camera", default_value="true"),
        DeclareLaunchArgument("rsp", default_value="true"),
        DeclareLaunchArgument("port", default_value="8080"),
        OpaqueFunction(function=_robot_state_publisher),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(here, "lidar.launch.py")),
                                 condition=IfCondition(LaunchConfiguration("lidar"))),
        # camera at 640 x 480, 15 fps for viewing (ov5647.yaml keeps 1280 x 720 for camera.launch.py)
        Node(package="nlos_camera", executable="ov5647_camera_node", name="ov5647_camera", output="screen",
             parameters=[cam_params, {"sensor_mode": 3, "fps": 15.0}],
             remappings=[("~/image_raw", "/camera/image_raw"), ("~/camera_info", "/camera/camera_info")],
             condition=IfCondition(LaunchConfiguration("camera"))),
        Node(package="nlos_audio", executable="capture", output="screen"),
        Node(package="nlos_viewer", executable="viewer", output="screen",
             parameters=[{"port": LaunchConfiguration("port")}]),
    ])
