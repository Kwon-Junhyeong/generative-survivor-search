// Line protocol of the Arduino Nano drive firmware (firmware/nano_drive):
//   Jetson -> Nano : "v <left> <right>\n"     wheel targets in encoder counts/s, |x| <= 1800,
//                                             out-of-range lines are dropped by the Nano;
//                                             the Nano stops if no line arrives for 300 ms
//   Nano -> Jetson : "e <left> <right> <ms>\n" cumulative signed 32-bit counts every 20 ms,
//                                             <ms> is the Nano's millis()
//                    "# ..."                   comments, "# READY NANO JETSON DRIVE v1" at boot
// One count is one rising edge of encoder channel A. Pure functions, no I/O: used by the ros2_control
// plugin (nano_system) and the unit tests.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace nlos_base
{

// Fields of one "e" line.
struct EncoderSample
{
  int32_t left;       // cumulative counts
  int32_t right;      // cumulative counts
  uint32_t stamp_ms;  // Nano millis()
};

// Parses one "e" line (without the trailing newline). Returns nullopt for anything else.
std::optional<EncoderSample> parse_encoder_line(std::string_view line);

// True for the firmware's boot banner.
bool is_ready_line(std::string_view line);

// Formats a velocity command; targets are clamped to [-limit, limit].
std::string format_velocity_command(int32_t left, int32_t right, int32_t limit);

// Difference of two cumulative 32-bit counters, correct across wrap-around.
inline int32_t count_delta(int32_t now, int32_t before)
{
  return static_cast<int32_t>(static_cast<uint32_t>(now) - static_cast<uint32_t>(before));
}

// Difference of two millis() stamps, correct across wrap-around.
inline uint32_t stamp_delta(uint32_t now, uint32_t before) { return now - before; }

}  // namespace nlos_base
