"""Mapping run: drive base + LiDAR + SLAM + microphone capture + camera + web console.

Drive with the joystick (or W A S D) on http://<robot IP>:8080 and save the map from the same page.

    ros2 launch nlos_bringup mapping.launch.py [port:=8080] [camera:=true] [slam:=rtabmap|slam_toolbox]

Includes base.launch.py (with robot_state_publisher and the default imu:=true), slam.launch.py and
console.launch.py (lidar:=true, rsp:=false).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    here = os.path.join(get_package_share_directory("nlos_bringup"), "launch")
    src = lambda name: PythonLaunchDescriptionSource(os.path.join(here, name))
    return LaunchDescription([
        DeclareLaunchArgument("port", default_value="8080"),
        DeclareLaunchArgument("camera", default_value="true"),
        DeclareLaunchArgument("slam", default_value="rtabmap"),
        IncludeLaunchDescription(src("base.launch.py"), launch_arguments={"rsp": "true"}.items()),
        IncludeLaunchDescription(src("slam.launch.py"), launch_arguments={"slam": LaunchConfiguration("slam")}.items()),
        IncludeLaunchDescription(src("console.launch.py"), launch_arguments={
            "lidar": "true", "rsp": "false", "camera": LaunchConfiguration("camera"),
            "port": LaunchConfiguration("port")}.items()),
    ])
