"""IMU node: BNO085 (GY-BNO08X board) on the Jetson I2C bus -> sensor_msgs/Imu.

Published:
  /imu/data  sensor_msgs/Imu, frame `imu_link`, one message per orientation report (about `rate_hz`):
             orientation       game rotation vector (gyroscope + accelerometer, no magnetometer: no jump next to
                               motors or steel, yaw relative to the pose at power-up and slowly drifting)
             angular_velocity  calibrated gyroscope (rad/s)
             linear_acceleration  accelerometer with gravity (m/s^2)
The chip's z axis points up on the robot (gravity reads +9.7 m/s^2 on z, checked on the robot), so the yaw and the
yaw rate are those of base_link whatever the board's rotation about z; roll, pitch and the horizontal
accelerations are in the chip's own x / y axes until imu_joint in the URDF carries that rotation.

The sensor has no reset or interrupt wire: it is polled, and when it restarts (reset report, or no report for
`stale_s`) the requested reports are sent again. I2C errors are retried.

Parameters: bus (7: header pins 3 and 5), address (0x4B), rate_hz (50), frame_id (imu_link), stale_s (1.0),
yaw_variance (rad^2), gyro_variance ((rad/s)^2), accel_variance ((m/s^2)^2).

    ros2 run nlos_imu imu        (started by nlos_bringup/launch/base.launch.py with imu:=true, for the EKF)
"""
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu

from .bno08x import ACCELEROMETER, BNO08x, GAME_ROTATION_VECTOR, GYROSCOPE


class ImuNode(Node):
    def __init__(self):
        super().__init__("imu")
        p = lambda n, v: self.declare_parameter(n, v).value
        self.bus_no, self.address = int(p("bus", 7)), int(p("address", 0x4B))
        self.rate = float(p("rate_hz", 50.0))
        self.frame = p("frame_id", "imu_link")
        self.stale = float(p("stale_s", 1.0))
        self.var_yaw, self.var_gyro, self.var_acc = float(p("yaw_variance", 1e-3)), float(p("gyro_variance", 3e-4)), \
            float(p("accel_variance", 0.05))
        self.pub = self.create_publisher(Imu, "/imu/data", 20)     # reliable: robot_localization subscribes reliably
        self.dev = None
        self.gyro, self.acc = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        self.t_last = time.monotonic()
        self.n_err = 0
        self.timer = self.create_timer(0.004, self.tick)

    def connect(self):
        """Open the bus, drain the start-up packets, read the product ID and request the three reports."""
        self.dev = BNO08x(self.bus_no, self.address)
        self.dev.drain()
        pid = self.dev.product_id()
        if pid is None:
            raise OSError("no product ID response")
        self.dev.enable(GAME_ROTATION_VECTOR, self.rate)
        self.dev.enable(GYROSCOPE, self.rate)
        self.dev.enable(ACCELEROMETER, self.rate)
        self.t_last = time.monotonic()
        self.get_logger().info("BNO08x on bus %d address 0x%02X: part %d, software %s, reset cause %d; reports at "
                               "%.0f Hz" % (self.bus_no, self.address, pid["part"], pid["version"], pid["reset_cause"],
                                            self.rate))

    def tick(self):
        """Timer every 4 ms: (re)connect if needed, read pending packets, re-request reports after a restart
        or `stale_s` without orientation; after 50 I2C errors in a row the device is reopened."""
        try:
            if self.dev is None:
                self.connect()
            for _ in range(8):                           # at most 8 packets per tick
                reports = self.dev.poll()
                if not reports:
                    break
                for rid, v in reports:
                    if rid == "reset":
                        self.get_logger().warn("sensor restarted: sending the report settings again")
                        self.dev.restore()
                    elif rid == GYROSCOPE:
                        self.gyro = v
                    elif rid == ACCELEROMETER:
                        self.acc = v
                    elif rid == GAME_ROTATION_VECTOR:
                        self.publish(v)
                        self.t_last = time.monotonic()
            if time.monotonic() - self.t_last > self.stale:
                self.get_logger().warn("no orientation report for %.1f s: sending the report settings again" % self.stale)
                self.dev.restore()
                self.t_last = time.monotonic()
            self.n_err = 0
        except OSError as e:
            self.n_err += 1
            if self.n_err in (1, 50) or self.n_err % 500 == 0:
                self.get_logger().error("I2C error (%d in a row): %r" % (self.n_err, e))
            if self.n_err >= 50 and self.dev is not None:      # reopen the bus and start over
                try:
                    self.dev.close()
                except OSError:
                    pass
                self.dev = None
            time.sleep(0.02)

    def publish(self, q):
        """Publish orientation q (w, x, y, z) with the latest gyroscope and accelerometer values."""
        m = Imu()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = self.frame
        m.orientation.w, m.orientation.x, m.orientation.y, m.orientation.z = q
        m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = self.gyro
        m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = self.acc
        m.orientation_covariance = [self.var_yaw, 0.0, 0.0, 0.0, self.var_yaw, 0.0, 0.0, 0.0, self.var_yaw]
        m.angular_velocity_covariance = [self.var_gyro, 0.0, 0.0, 0.0, self.var_gyro, 0.0, 0.0, 0.0, self.var_gyro]
        m.linear_acceleration_covariance = [self.var_acc, 0.0, 0.0, 0.0, self.var_acc, 0.0, 0.0, 0.0, self.var_acc]
        self.pub.publish(m)


def main():
    rclpy.init()
    node = ImuNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if node.dev is not None:
                node.dev.enable(GAME_ROTATION_VECTOR, 0)
                node.dev.enable(GYROSCOPE, 0)
                node.dev.enable(ACCELEROMETER, 0)
                node.dev.close()
        except OSError:
            pass
        try:
            node.destroy_node()
            rclpy.try_shutdown()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
