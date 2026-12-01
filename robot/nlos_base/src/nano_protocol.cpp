// Parsing and formatting of the Nano line protocol. The message format is described in
// include/nlos_base/nano_protocol.hpp.
#include "nlos_base/nano_protocol.hpp"

#include <algorithm>
#include <charconv>
#include <cstdio>

namespace nlos_base
{
namespace
{

void skip_blanks(std::string_view & s)
{
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) {
    s.remove_prefix(1);
  }
}

// Skips blanks, parses one number of type T and advances `s` past it. False if none is there.
template<typename T>
bool take_number(std::string_view & s, T & out)
{
  skip_blanks(s);
  if (s.empty()) {
    return false;
  }
  const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
  if (ec != std::errc() || ptr == s.data()) {
    return false;
  }
  s.remove_prefix(static_cast<size_t>(ptr - s.data()));
  return true;
}

}  // namespace

std::optional<EncoderSample> parse_encoder_line(std::string_view line)
{
  while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) {
    line.remove_suffix(1);
  }
  if (line.size() < 2 || line[0] != 'e' || (line[1] != ' ' && line[1] != '\t')) {
    return std::nullopt;
  }
  line.remove_prefix(1);
  EncoderSample s{};
  if (!take_number(line, s.left) || !take_number(line, s.right) ||
    !take_number(line, s.stamp_ms))
  {
    return std::nullopt;
  }
  skip_blanks(line);
  if (!line.empty()) {
    return std::nullopt;
  }
  return s;
}

bool is_ready_line(std::string_view line)
{
  return line.rfind("# READY", 0) == 0;
}

std::string format_velocity_command(int32_t left, int32_t right, int32_t limit)
{
  left = std::clamp(left, -limit, limit);
  right = std::clamp(right, -limit, limit);
  char buf[32];
  const int n = std::snprintf(buf, sizeof(buf), "v %d %d\n", left, right);
  return std::string(buf, static_cast<size_t>(n));
}

}  // namespace nlos_base
