"""2D LiDAR SLAM from /scan (`laser` frame) and odom -> base_link: RTAB-Map (default, LiDAR-only graph SLAM with ICP)
or slam_toolbox. Both publish /map (OccupancyGrid, 0.05 m, latched) and map -> odom.

    ros2 launch nlos_bringup slam.launch.py [slam:=rtabmap|slam_toolbox]

RTAB-Map settings follow rtabmap_demos' turtlebot3_scan example with this robot's ranges; -d deletes
~/.ros/rtabmap.db, so every launch starts a new map. slam_toolbox 2.8 (Jazzy) is a lifecycle node: it is configured
and activated here, as in its own online_async_launch.py; otherwise it publishes no map.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, LogInfo, RegisterEventHandler
from launch.conditions import IfCondition
from launch.events import matches_action
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import LifecycleNode, Node
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
from lifecycle_msgs.msg import Transition

RTABMAP = {
    "frame_id": "base_link", "odom_frame_id": "odom", "map_frame_id": "map",      # odometry from TF (the EKF)
    "subscribe_depth": False, "subscribe_rgb": False, "subscribe_scan": True, "approx_sync": True,
    "qos_scan": 2,                                 # best effort: matches a sensor-data or a reliable publisher
    "Reg/Strategy": "1",                           # ICP
    "Reg/Force3DoF": "true",
    "RGBD/NeighborLinkRefining": "true",           # correct the odometry between consecutive scans by ICP
    "RGBD/ProximityBySpace": "true",               # loop closure by scan matching against nearby past scans
    "RGBD/LinearUpdate": "0.05",                   # a new node every 5 cm ...
    "RGBD/AngularUpdate": "0.05",                  # ... or 0.05 rad, so a turn in place also updates the map
    "Grid/Sensor": "0",                            # occupancy grid from the laser scan
    "Grid/RangeMin": "0.12", "Grid/RangeMax": "12.0", "Grid/CellSize": "0.05",
    "Icp/RangeMin": "0.12", "Icp/RangeMax": "12.0",
    "Optimizer/GravitySigma": "0",                 # no IMU gravity constraint (planar robot)
}


def generate_launch_description():
    which = LaunchConfiguration("slam")
    is_rtabmap = IfCondition(PythonExpression(["'", which, "' == 'rtabmap'"]))
    is_toolbox = IfCondition(PythonExpression(["'", which, "' == 'slam_toolbox'"]))
    rtabmap = Node(package="rtabmap_slam", executable="rtabmap", name="rtabmap", output="screen",
                   arguments=["-d"], parameters=[RTABMAP], condition=is_rtabmap)
    params = os.path.join(get_package_share_directory("nlos_bringup"), "config", "slam_toolbox.yaml")
    toolbox = LifecycleNode(
        package="slam_toolbox",
        executable="async_slam_toolbox_node",
        name="slam_toolbox",
        namespace="",
        parameters=[params, {"use_lifecycle_manager": False}],
        output="screen",
        condition=is_toolbox,
    )
    configure = EmitEvent(event=ChangeState(
        lifecycle_node_matcher=matches_action(toolbox), transition_id=Transition.TRANSITION_CONFIGURE),
        condition=is_toolbox)
    activate = RegisterEventHandler(OnStateTransition(
        target_lifecycle_node=toolbox, start_state="configuring", goal_state="inactive",
        entities=[
            LogInfo(msg="slam_toolbox configured, activating"),
            EmitEvent(event=ChangeState(
                lifecycle_node_matcher=matches_action(toolbox), transition_id=Transition.TRANSITION_ACTIVATE)),
        ]), condition=is_toolbox)
    return LaunchDescription([
        DeclareLaunchArgument("slam", default_value="rtabmap", description="rtabmap or slam_toolbox"),
        rtabmap, toolbox, configure, activate,
    ])
