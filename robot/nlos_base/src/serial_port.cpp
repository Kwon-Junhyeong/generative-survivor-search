// Non-blocking POSIX serial port (termios, raw 8N1, VMIN = VTIME = 0) used for the Nano link.
// read_lines() never waits: it drains what the driver holds and returns the complete lines.
#include "nlos_base/serial_port.hpp"

#include <fcntl.h>
#include <termios.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace nlos_base
{
namespace
{

speed_t to_speed(int baud)
{
  switch (baud) {
    case 9600: return B9600;
    case 19200: return B19200;
    case 38400: return B38400;
    case 57600: return B57600;
    case 115200: return B115200;
    case 230400: return B230400;
    case 460800: return B460800;
    case 921600: return B921600;
    default: throw std::runtime_error("unsupported baud rate " + std::to_string(baud));
  }
}

constexpr size_t kMaxPending = 4096;  // drop garbage that never ends in '\n'

}  // namespace

SerialPort::~SerialPort() {close();}

void SerialPort::open(const std::string & device, int baud)
{
  close();
  const int fd = ::open(device.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0) {
    throw std::runtime_error("cannot open " + device + ": " + std::strerror(errno));
  }
  termios tio{};
  if (tcgetattr(fd, &tio) != 0) {
    const std::string err = std::strerror(errno);
    ::close(fd);
    throw std::runtime_error("tcgetattr " + device + ": " + err);
  }
  cfmakeraw(&tio);
  tio.c_cflag |= CLOCAL | CREAD;
  tio.c_cflag &= ~(CSTOPB | PARENB | CRTSCTS);
  tio.c_cc[VMIN] = 0;
  tio.c_cc[VTIME] = 0;
  const speed_t speed = to_speed(baud);
  cfsetispeed(&tio, speed);
  cfsetospeed(&tio, speed);
  if (tcsetattr(fd, TCSANOW, &tio) != 0) {
    const std::string err = std::strerror(errno);
    ::close(fd);
    throw std::runtime_error("tcsetattr " + device + ": " + err);
  }
  fd_ = fd;
  pending_.clear();
  flush();
}

void SerialPort::close()
{
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  pending_.clear();
}

bool SerialPort::read_lines(std::vector<std::string> & lines)
{
  if (fd_ < 0) {
    return false;
  }
  char buf[512];
  while (true) {
    const ssize_t n = ::read(fd_, buf, sizeof(buf));
    if (n > 0) {
      pending_.append(buf, static_cast<size_t>(n));
      continue;
    }
    if (n == 0) {
      break;  // nothing more right now (VMIN = 0)
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
      break;
    }
    return false;  // EIO etc.: unplugged
  }
  size_t start = 0;
  for (size_t i = 0; i < pending_.size(); ++i) {
    if (pending_[i] == '\n') {
      lines.emplace_back(pending_, start, i - start);
      start = i + 1;
    }
  }
  pending_.erase(0, start);
  if (pending_.size() > kMaxPending) {
    pending_.clear();
  }
  return true;
}

bool SerialPort::write(const std::string & data)
{
  if (fd_ < 0) {
    return false;
  }
  size_t done = 0;
  while (done < data.size()) {
    const ssize_t n = ::write(fd_, data.data() + done, data.size() - done);
    if (n > 0) {
      done += static_cast<size_t>(n);
    } else if (n < 0 && (errno == EAGAIN || errno == EINTR)) {
      return false;  // output buffer full: skip this command, the next cycle sends a fresh one
    } else {
      return false;
    }
  }
  return true;
}

void SerialPort::flush()
{
  if (fd_ >= 0) {
    tcflush(fd_, TCIOFLUSH);
  }
}

}  // namespace nlos_base
