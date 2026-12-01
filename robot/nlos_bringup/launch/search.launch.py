"""Sound-source search node (nlos_search) with the Python that has PyTorch (~/Documents/nlos_ws/venv, JetPack 7 cu132 wheels).
Needs mapping.launch.py (drive, LiDAR, SLAM, microphone capture, console) and nav2.launch.py running.

    ros2 launch nlos_bringup search.launch.py [acoustic_url:=http://GPU_PC_IP:8765] [method:=cpost|frontier]
        [model:=~/Documents/nlos_ws/models/map_diff.pt] [samples:=8] [steps:=10]

Default: method cpost (posterior of the source computed from the reports of the acoustic model, the map hypotheses
from the map completion model without sound, map_diff.pt; ~/Documents/nlos_ws/models/obs_model.npz must exist).
frontier: the nearest frontier, without sound. The planner keeps the earlier methods (gs, post, pfw, pf, doa), which
need weights or a direction node that are not part of this repository.

Site settings: parameters in ~/Documents/nlos_ws/data/search_params.yaml (when the file exists), e.g. move_m: 1.0 for a
small test area (distance moved between two listens; 3 m by default), or acoustic_url for a search started from the
web console. The file is read last, so its values win over the arguments above:

    nlos_search:
      ros__parameters:
        acoustic_url: http://GPU_PC_IP:8765

Start / stop from the web console (Start search / Stop) or: ros2 service call /search/start std_srvs/srv/Trigger
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    python = os.path.expanduser("~/Documents/nlos_ws/venv/bin/python")
    # Settings of the test site (parameters of nlos_search such as acoustic_url, move_m, human_min, arrive_prob), kept
    # apart from the code: ~/Documents/nlos_ws/data/search_params.yaml, read when it exists. It comes after the -p
    # arguments because the later setting of a parameter wins.
    site = os.path.expanduser("~/Documents/nlos_ws/data/search_params.yaml")
    site_args = ["--params-file", site] if os.path.exists(site) else []
    return LaunchDescription([
        DeclareLaunchArgument("model", default_value=os.path.expanduser("~/Documents/nlos_ws/models/map_diff.pt")),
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
