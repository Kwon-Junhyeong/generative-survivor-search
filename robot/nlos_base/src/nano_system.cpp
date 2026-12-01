// NanoSystem: ros2_control hardware plugin for the Arduino Nano drive board (firmware/nano_drive).
// Commands: wheel velocity in rad/s, converted to encoder counts/s and sent as "v <left> <right>".
// States: wheel position (rad, accumulated since activation) and velocity (rad/s) from the "e" lines.
#include "nlos_base/nano_system.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <thread>

#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace nlos_base
{
namespace
{

using hardware_interface::CallbackReturn;
using hardware_interface::return_type;
constexpr double kTwoPi = 2.0 * M_PI;

// Value of a <hardware><param>, or `fallback` when it is absent.
std::string param_or(
  const std::unordered_map<std::string, std::string> & params, const std::string & key,
  const std::string & fallback)
{
  const auto it = params.find(key);
  return it == params.end() ? fallback : it->second;
}

bool has_interface(
  const std::vector<hardware_interface::InterfaceInfo> & list, const std::string & name)
{
  return std::any_of(
    list.begin(), list.end(), [&](const auto & i) {return i.name == name;});
}

}  // namespace

// Reads and checks the hardware parameters and the joint interfaces; does not touch the serial port.
CallbackReturn NanoSystem::on_init(
  const hardware_interface::HardwareComponentInterfaceParams & params)
{
  if (SystemInterface::on_init(params) != CallbackReturn::SUCCESS) {
    return CallbackReturn::ERROR;
  }
  const auto & hw = info_.hardware_parameters;
  const std::string empty;
  try {
    port_ = param_or(hw, "port", "/dev/ttyUSB0");
    baud_ = std::stoi(param_or(hw, "baud", "115200"));
    counts_per_rev_ = std::stod(param_or(hw, "counts_per_rev", empty));
    max_counts_per_sec_ = std::stoi(param_or(hw, "max_counts_per_sec", "1800"));
    ready_timeout_s_ = std::stod(param_or(hw, "ready_timeout_s", "4.0"));
    feedback_timeout_s_ = std::stod(param_or(hw, "feedback_timeout_s", "0.3"));
    velocity_window_s_ = std::stod(param_or(hw, "velocity_window_s", "0.1"));
    left_.joint = param_or(hw, "left_joint", empty);
    right_.joint = param_or(hw, "right_joint", empty);
  } catch (const std::exception & e) {
    RCLCPP_FATAL(get_logger(), "bad or missing hardware parameter (counts_per_rev is required): %s",
      e.what());
    return CallbackReturn::ERROR;
  }
  if (counts_per_rev_ <= 0.0 || max_counts_per_sec_ <= 0) {
    RCLCPP_FATAL(get_logger(), "counts_per_rev and max_counts_per_sec must be positive");
    return CallbackReturn::ERROR;
  }
  if (left_.joint.empty() || right_.joint.empty()) {
    RCLCPP_FATAL(get_logger(), "hardware parameters left_joint and right_joint are required");
    return CallbackReturn::ERROR;
  }
  for (const auto * name : {&left_.joint, &right_.joint}) {
    const auto it = std::find_if(
      info_.joints.begin(), info_.joints.end(), [&](const auto & j) {return j.name == *name;});
    if (it == info_.joints.end()) {
      RCLCPP_FATAL(get_logger(), "joint '%s' is not in the ros2_control block", name->c_str());
      return CallbackReturn::ERROR;
    }
    if (!has_interface(it->command_interfaces, hardware_interface::HW_IF_VELOCITY) ||
      !has_interface(it->state_interfaces, hardware_interface::HW_IF_POSITION) ||
      !has_interface(it->state_interfaces, hardware_interface::HW_IF_VELOCITY))
    {
      RCLCPP_FATAL(get_logger(),
        "joint '%s' needs command 'velocity' and states 'position' and 'velocity'",
        name->c_str());
      return CallbackReturn::ERROR;
    }
  }
  RCLCPP_INFO(get_logger(), "port %s @ %d, %.1f counts/rev, limit %d counts/s",
    port_.c_str(), baud_, counts_per_rev_, max_counts_per_sec_);
  return CallbackReturn::SUCCESS;
}

CallbackReturn NanoSystem::on_configure(const rclcpp_lifecycle::State &)
{
  try {
    serial_.open(port_, baud_);
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "%s", e.what());
    return CallbackReturn::ERROR;
  }
  if (!wait_for_ready()) {
    RCLCPP_ERROR(get_logger(), "no READY line or encoder sample from the Nano within %.1f s",
      ready_timeout_s_);
    serial_.close();
    return CallbackReturn::ERROR;
  }
  reset_odometry_state();
  return CallbackReturn::SUCCESS;
}

CallbackReturn NanoSystem::on_cleanup(const rclcpp_lifecycle::State &)
{
  send_stop();
  serial_.close();
  return CallbackReturn::SUCCESS;
}

CallbackReturn NanoSystem::on_activate(const rclcpp_lifecycle::State &)
{
  send_stop();
  reset_odometry_state();
  for (const auto * w : {&left_, &right_}) {
    set_command(w->joint + "/" + hardware_interface::HW_IF_VELOCITY, 0.0);
  }
  return CallbackReturn::SUCCESS;
}

CallbackReturn NanoSystem::on_deactivate(const rclcpp_lifecycle::State &)
{
  send_stop();
  return CallbackReturn::SUCCESS;
}

CallbackReturn NanoSystem::on_shutdown(const rclcpp_lifecycle::State &)
{
  send_stop();
  serial_.close();
  return CallbackReturn::SUCCESS;
}

// Consumes every complete line received since the last cycle. The velocity state is forced to 0 when no
// sample arrived within feedback_timeout_s; the position state keeps its last value.
return_type NanoSystem::read(const rclcpp::Time &, const rclcpp::Duration &)
{
  lines_.clear();
  if (!serial_.read_lines(lines_)) {
    RCLCPP_ERROR(get_logger(), "serial port %s failed (unplugged?)", port_.c_str());
    return return_type::ERROR;
  }
  for (const auto & line : lines_) {
    if (const auto sample = parse_encoder_line(line)) {
      handle_sample(*sample);
    } else if (is_ready_line(line)) {
      // The Nano rebooted and its counters restarted from zero: re-baseline on the next sample
      // while keeping the accumulated wheel positions.
      RCLCPP_WARN(get_logger(), "Nano reset detected: %s", line.c_str());
      have_sample_ = false;
      history_.clear();
    }
  }
  const auto age = std::chrono::duration<double>(
    std::chrono::steady_clock::now() - last_sample_time_).count();
  if (!have_sample_ || age > feedback_timeout_s_) {
    left_.velocity = 0.0;
    right_.velocity = 0.0;
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
      "no encoder samples from the Nano for %.2f s", have_sample_ ? age : -1.0);
  }
  for (const auto * w : {&left_, &right_}) {
    set_state(w->joint + "/" + hardware_interface::HW_IF_POSITION,
      counts_to_rad(static_cast<double>(w->total)));
    set_state(w->joint + "/" + hardware_interface::HW_IF_VELOCITY, w->velocity);
  }
  return return_type::OK;
}

// Sends the commanded wheel velocities every cycle; the steady stream keeps the Nano's 300 ms command
// timeout from stopping the wheels. A failed write is only logged.
return_type NanoSystem::write(const rclcpp::Time &, const rclcpp::Duration &)
{
  const double wl = get_command<double>(left_.joint + "/" + hardware_interface::HW_IF_VELOCITY);
  const double wr = get_command<double>(right_.joint + "/" + hardware_interface::HW_IF_VELOCITY);
  const int32_t cl = to_counts_per_sec(wl);
  const int32_t cr = to_counts_per_sec(wr);
  if (std::abs(cl) > max_counts_per_sec_ || std::abs(cr) > max_counts_per_sec_) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
      "wheel command %d / %d counts/s clamped to %d", cl, cr, max_counts_per_sec_);
  }
  if (!serial_.write(format_velocity_command(cl, cr, max_counts_per_sec_))) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "serial write failed");
  }
  return return_type::OK;
}

bool NanoSystem::wait_for_ready()
{
  // Opening the port resets the Nano (DTR); the bootloader takes about 1-2 s before the banner.
  const auto deadline = std::chrono::steady_clock::now() +
    std::chrono::duration_cast<std::chrono::steady_clock::duration>(
    std::chrono::duration<double>(ready_timeout_s_));
  while (std::chrono::steady_clock::now() < deadline) {
    lines_.clear();
    if (!serial_.read_lines(lines_)) {
      return false;
    }
    for (const auto & line : lines_) {
      if (is_ready_line(line)) {
        RCLCPP_INFO(get_logger(), "Nano: %s", line.c_str());
        return true;
      }
      if (parse_encoder_line(line)) {
        RCLCPP_INFO(get_logger(), "Nano already running (encoder samples without banner)");
        return true;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

// Accumulates the count differences into the wheel totals (the first sample only sets the baseline) and
// differences the totals over the shortest run of samples spanning at least velocity_window_s of Nano time.
void NanoSystem::handle_sample(const EncoderSample & s)
{
  if (!have_sample_) {
    left_.last_raw = s.left;
    right_.last_raw = s.right;
    have_sample_ = true;
  } else {
    left_.total += count_delta(s.left, left_.last_raw);
    right_.total += count_delta(s.right, right_.last_raw);
    left_.last_raw = s.left;
    right_.last_raw = s.right;
  }
  last_sample_time_ = std::chrono::steady_clock::now();

  history_.push_back({s.stamp_ms, left_.total, right_.total});
  const auto window_ms = static_cast<uint32_t>(velocity_window_s_ * 1000.0);
  while (history_.size() > 2 && stamp_delta(history_.back().stamp_ms, history_[1].stamp_ms) >=
    window_ms)
  {
    history_.pop_front();
  }
  if (history_.size() >= 2) {
    const double dt =
      stamp_delta(history_.back().stamp_ms, history_.front().stamp_ms) * 1e-3;
    if (dt > 0.0) {
      left_.velocity = counts_to_rad(
        static_cast<double>(history_.back().left - history_.front().left)) / dt;
      right_.velocity = counts_to_rad(
        static_cast<double>(history_.back().right - history_.front().right)) / dt;
    }
  }
}

// Wheel positions back to 0 and the next sample becomes the new baseline.
void NanoSystem::reset_odometry_state()
{
  have_sample_ = false;
  history_.clear();
  left_.total = right_.total = 0;
  left_.velocity = right_.velocity = 0.0;
  last_sample_time_ = std::chrono::steady_clock::now();
}

void NanoSystem::send_stop()
{
  if (serial_.is_open()) {
    serial_.write(format_velocity_command(0, 0, max_counts_per_sec_));
  }
}

// rad/s of the wheel -> encoder counts/s (NaN or inf -> 0).
int32_t NanoSystem::to_counts_per_sec(double rad_per_sec) const
{
  if (!std::isfinite(rad_per_sec)) {
    return 0;
  }
  const double counts = rad_per_sec * counts_per_rev_ / kTwoPi;
  const double bound = 2.0 * max_counts_per_sec_;  // keep the cast in range; clamped later
  return static_cast<int32_t>(std::lround(std::clamp(counts, -bound, bound)));
}

double NanoSystem::counts_to_rad(double counts) const
{
  return counts * kTwoPi / counts_per_rev_;
}

}  // namespace nlos_base

PLUGINLIB_EXPORT_CLASS(nlos_base::NanoSystem, hardware_interface::SystemInterface)
