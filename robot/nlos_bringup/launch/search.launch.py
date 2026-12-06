"""Sound-source search node (nlos_search); needs mapping.launch.py and nav2.launch.py running.

    ros2 launch nlos_bringup search.launch.py [acoustic_url:=http://<host>:8765] [method:=cpost|frontier]
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    python = os.path.expanduser("~/nlos_ws/venv/bin/python")
    # site parameters (e.g. acoustic_url, move_m), read when the file exists; after the -p arguments so that they win
    site = os.path.expanduser("~/nlos_ws/data/search_params.yaml")
    site_args = ["--params-file", site] if os.path.exists(site) else []
    return LaunchDescription([
        DeclareLaunchArgument("model", default_value=os.path.expanduser("~/nlos_ws/models/map_diff.pt")),
        DeclareLaunchArgument("listen_s", default_value="2.0"),
        DeclareLaunchArgument("method", default_value="cpost"),
        DeclareLaunchArgument("samples", default_value="8"),
        DeclareLaunchArgument("steps", default_value="10"),
        DeclareLaunchArgument("acoustic_url", default_value="http://localhost:8765"),
        ExecuteProcess(
            cmd=[python, "-m", "nlos_search.search_node", "--ros-args",
                 "-p", ["acoustic_url:=", LaunchConfiguration("acoustic_url")],
                 "-p", ["model:=", LaunchConfiguration("model")],
                 "-p", ["listen_s:=", LaunchConfiguration("listen_s")],
                 "-p", ["method:=", LaunchConfiguration("method")],
                 "-p", ["samples:=", LaunchConfiguration("samples")],
                 "-p", ["steps:=", LaunchConfiguration("steps")],
                 *site_args],
            name="nlos_search", output="screen"),
    ])
