// ros2_control SystemInterface for the Arduino Nano drive board (plugin nlos_base/NanoSystem, see nlos_base.xml).
// Joints: <left_joint>, <right_joint>, each with command "velocity" (rad/s) and
// states "position" (rad) and "velocity" (rad/s).
// Loaded through the <ros2_control> block of nlos_bringup/urdf/nlos.urdf.xacro, which also sets the hardware
// parameters below. read() parses the Nano's "e" lines, write() sends one "v" line per control cycle
// (protocol in nano_protocol.hpp).
#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

#include "hardware_interface/system_interface.hpp"
#include "hardware_interface/types/hardware_component_interface_params.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/state.hpp"

#include "nlos_base/nano_protocol.hpp"
#include "nlos_base/serial_port.hpp"

namespace nlos_base
{

class NanoSystem : public hardware_interface::SystemInterface
{
public:
  hardware_interface::CallbackReturn on_init(
    const hardware_interface::HardwareComponentInterfaceParams & params) override;
  hardware_interface::CallbackReturn on_configure(const rclcpp_lifecycle::State &) override;
  hardware_interface::CallbackReturn on_cleanup(const rclcpp_lifecycle::State &) override;
  hardware_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State &) override;
  hardware_interface::CallbackReturn on_deactivate(const rclcpp_lifecycle::State &) override;
  hardware_interface::CallbackReturn on_shutdown(const rclcpp_lifecycle::State &) override;

  hardware_interface::return_type read(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;
  hardware_interface::return_type write(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  struct Wheel
  {
    std::string joint;
    int64_t total = 0;      // accumulated counts since activation
    int32_t last_raw = 0;   // last cumulative counter reported by the Nano
    double velocity = 0.0;  // rad/s
  };
  // Wheel totals at one Nano timestamp, kept for the velocity estimate over velocity_window_s.
  struct HistoryEntry
  {
    uint32_t stamp_ms;
    int64_t left;
    int64_t right;
  };

  bool wait_for_ready();
  void handle_sample(const EncoderSample & sample);
  void reset_odometry_state();
  void send_stop();
  int32_t to_counts_per_sec(double rad_per_sec) const;
  double counts_to_rad(double counts) const;

  // parameters (URDF <hardware><param>)
  std::string port_;
  int baud_ = 115200;
  double counts_per_rev_ = 0.0;        // encoder counts per wheel turn; required
  int32_t max_counts_per_sec_ = 1800;  // command clamp, the firmware's MAX_TARGET
  double ready_timeout_s_ = 4.0;       // wait for the boot banner or a first sample in on_configure
  double feedback_timeout_s_ = 0.3;    // velocity state reads 0 when no sample arrived for this long
  double velocity_window_s_ = 0.1;     // span of Nano time over which the wheel velocity is differenced

  SerialPort serial_;
  std::vector<std::string> lines_;
  Wheel left_;
  Wheel right_;
  bool have_sample_ = false;           // false until the first sample after configure, activate or a Nano reset
  std::deque<HistoryEntry> history_;
  std::chrono::steady_clock::time_point last_sample_time_{};
};

}  // namespace nlos_base
