"""Drive base: robot_state_publisher, ros2_control (Nano), joint_state_broadcaster and
diff_drive_controller. Velocity commands: /cmd_vel (geometry_msgs/TwistStamped). Odometry: /odom
and the odom -> base_link transform.

imu:=true (default): the BNO085 (nlos_imu) and robot_localization's EKF (config/ekf.yaml) are started; the wheel
odometry goes to /odom_wheel without a transform, and the EKF fuses its velocities with the IMU's yaw and yaw
rate into /odom and odom -> base_link, so SLAM and Nav2 need no change. imu:=false: wheel odometry alone
(/odom and the transform from diff_drive_controller).

Geometry and the Nano's serial port come from config/robot.yaml (the launch fails while wheel_separation <= 0);
the controllers from config/controllers.yaml. rsp:=false leaves robot_state_publisher to another launch file.

    ros2 launch nlos_bringup base.launch.py [serial_port:=/dev/serial/by-id/...] [imu:=false] [rsp:=false]
"""
import os

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _setup(context):
    """Build the URDF from robot.yaml and return the nodes for the given rsp / imu / serial_port arguments."""
    share = get_package_share_directory("nlos_bringup")
    with open(os.path.join(share, "config", "robot.yaml"), encoding="utf-8") as f:
        robot = yaml.safe_load(f)
    if float(robot["wheel_separation"]) <= 0.0:
        raise RuntimeError(
            "nlos_bringup/config/robot.yaml: set wheel_separation to the measured value (m)")

    port = LaunchConfiguration("serial_port").perform(context) or robot["serial_port"]
    description = xacro.process_file(
        os.path.join(share, "urdf", "nlos.urdf.xacro"),
        mappings={
            "wheel_radius": str(robot["wheel_radius"]),
            "wheel_separation": str(robot["wheel_separation"]),
            "serial_port": port,
            "counts_per_rev": str(robot["counts_per_rev"]),
            "max_counts_per_sec": str(robot["max_counts_per_sec"]),
        },
    ).toxml()
    controllers = os.path.join(share, "config", "controllers.yaml")
    imu = LaunchConfiguration("imu").perform(context).lower() in ("true", "1")
    diff_drive_args = " ".join([
        f"-p wheel_separation:={float(robot['wheel_separation'])}",
        f"-p wheel_radius:={float(robot['wheel_radius'])}",
        "-r /diff_drive_controller/cmd_vel:=/cmd_vel",
        "-r /diff_drive_controller/odom:=" + ("/odom_wheel" if imu else "/odom"),
    ] + (["-p enable_odom_tf:=false"] if imu else []))

    rsp = LaunchConfiguration("rsp").perform(context).lower() in ("true", "1")
    return ([
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[{"robot_description": description}],
        ),
    ] if rsp else []) + [
        Node(
            package="controller_manager",
            executable="ros2_control_node",
            parameters=[controllers],
            remappings=[("~/robot_description", "/robot_description")],
            output="screen",
        ),
        Node(
            package="controller_manager",
            executable="spawner",
            arguments=["joint_state_broadcaster", "--param-file", controllers],
        ),
        Node(
            package="controller_manager",
            executable="spawner",
            arguments=[
                "diff_drive_controller",
                "--param-file", controllers,
                # one token: a separate value starting with "-p" is taken by argparse as an option
                f"--controller-ros-args={diff_drive_args}",
            ],
        ),
    ] + ([
        Node(package="nlos_imu", executable="imu", output="screen"),
        Node(
            package="robot_localization",
            executable="ekf_node",
            name="ekf_filter_node",
            parameters=[os.path.join(share, "config", "ekf.yaml")],
            remappings=[("odometry/filtered", "/odom")],
            output="screen",
        ),
    ] if imu else [])


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("rsp", default_value="true",
                              description="start robot_state_publisher (false when the web console already runs it)"),
        DeclareLaunchArgument("imu", default_value="true",
                              description="fuse the BNO085 with the wheel odometry (false: wheel odometry alone)"),
        DeclareLaunchArgument(
            "serial_port", default_value="",
            description="Nano serial device; empty uses serial_port from config/robot.yaml "
                        "(not named port, which is the web console's port in mapping.launch.py)"),
        OpaqueFunction(function=_setup),
    ])
