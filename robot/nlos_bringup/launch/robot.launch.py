"""Drive base + LiDAR + SLAM, without the web console (which runs as a service and starts this file
from its System card). robot_state_publisher comes from the console (console.launch.py), so rsp:=false here.

    ros2 launch nlos_bringup robot.launch.py [rsp:=true] [imu:=false] [slam:=rtabmap|slam_toolbox]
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
        DeclareLaunchArgument("rsp", default_value="false"),
        DeclareLaunchArgument("imu", default_value="true"),
        DeclareLaunchArgument("slam", default_value="rtabmap"),
        IncludeLaunchDescription(src("base.launch.py"), launch_arguments={
            "rsp": LaunchConfiguration("rsp"), "imu": LaunchConfiguration("imu")}.items()),
        IncludeLaunchDescription(src("lidar.launch.py")),
        IncludeLaunchDescription(src("slam.launch.py"), launch_arguments={"slam": LaunchConfiguration("slam")}.items()),
    ])
