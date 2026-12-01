// Minimal non-blocking POSIX serial port with line splitting.
#pragma once

#include <string>
#include <vector>

namespace nlos_base
{

class SerialPort
{
public:
  SerialPort() = default;
  ~SerialPort();
  SerialPort(const SerialPort &) = delete;
  SerialPort & operator=(const SerialPort &) = delete;

  // Opens the device raw 8N1 without flow control. Throws std::runtime_error on failure.
  void open(const std::string & device, int baud);
  void close();
  bool is_open() const {return fd_ >= 0;}

  // Reads whatever is available and appends complete lines (without '\n') to `lines`.
  // Returns false if the device reported an error or disappeared.
  bool read_lines(std::vector<std::string> & lines);

  // Writes the whole string; returns false on error.
  bool write(const std::string & data);

  // Drops anything already received or queued.
  void flush();

private:
  int fd_ = -1;
  std::string pending_;
};

}  // namespace nlos_base
