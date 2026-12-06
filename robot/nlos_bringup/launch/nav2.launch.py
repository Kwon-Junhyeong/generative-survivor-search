"""Nav2 without AMCL / map_server (the SLAM node provides map -> odom); goals: NavigateToPose /navigate_to_pose.
Velocity chain: controller_server / behavior_server -> /cmd_vel_raw -> velocity_smoother -> /cmd_vel_nav -> web
console (manual joystick commands win) -> /cmd_vel.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(get_package_share_directory("nlos_bringup"), "config", "nav2.yaml")
    nodes = ["controller_server", "planner_server", "behavior_server", "bt_navigator", "velocity_smoother"]
    raw = [("cmd_vel", "/cmd_vel_raw")]
    return LaunchDescription([
        Node(package="nav2_controller", executable="controller_server", output="screen",
             parameters=[params], remappings=raw),
        Node(package="nav2_planner", executable="planner_server", name="planner_server", output="screen",
             parameters=[params]),
        Node(package="nav2_behaviors", executable="behavior_server", name="behavior_server", output="screen",
             parameters=[params], remappings=raw),
        Node(package="nav2_bt_navigator", executable="bt_navigator", name="bt_navigator", output="screen",
             parameters=[params]),
        Node(package="nav2_velocity_smoother", executable="velocity_smoother", name="velocity_smoother",
             output="screen", parameters=[params],
             remappings=[("cmd_vel", "/cmd_vel_raw"), ("cmd_vel_smoothed", "/cmd_vel_nav")]),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_navigation",
             output="screen", parameters=[{"autostart": True, "node_names": nodes, "bond_timeout": 4.0}]),
    ])
