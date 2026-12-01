// V4L2 capture for the OV5647 node: device open and capability check, control lookup by normalized name,
// format setting, mmap streaming and frame dequeue / requeue. Interface in v4l2_capture.hpp.
#include "nlos_camera/v4l2_capture.hpp"

#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace nlos_camera
{
namespace
{

std::runtime_error sys_error(const std::string & what)
{
  return std::runtime_error(what + ": " + std::strerror(errno));
}

}  // namespace

V4L2Capture::~V4L2Capture() {close();}

// ioctl retried while interrupted by a signal.
int V4L2Capture::xioctl(unsigned long request, void * arg) const
{
  int r;
  do {
    r = ::ioctl(fd_, request, arg);
  } while (r == -1 && errno == EINTR);
  return r;
}

std::string V4L2Capture::normalize_name(const std::string & name)
{
  std::string out;
  bool pending_underscore = false;
  for (const char ch : name) {
    const auto c = static_cast<unsigned char>(ch);
    if (std::isalnum(c)) {
      if (pending_underscore) {
        out += '_';
      }
      pending_underscore = false;
      out += static_cast<char>(std::tolower(c));
    } else if (!out.empty()) {
      pending_underscore = true;
    }
  }
  return out;
}

void V4L2Capture::open(const std::string & device)
{
  close();
  fd_ = ::open(device.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
  if (fd_ < 0) {
    throw sys_error("cannot open " + device);
  }
  device_ = device;
  v4l2_capability cap{};
  if (xioctl(VIDIOC_QUERYCAP, &cap) < 0) {
    const auto err = sys_error("VIDIOC_QUERYCAP " + device);
    close();
    throw err;
  }
  const uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps :
    cap.capabilities;
  if (!(caps & V4L2_CAP_VIDEO_CAPTURE) || !(caps & V4L2_CAP_STREAMING)) {
    close();
    throw std::runtime_error(device + " is not a streaming single-planar capture device");
  }
  enumerate_controls();
}

void V4L2Capture::close()
{
  if (fd_ >= 0) {
    try {
      stop();
    } catch (...) {
    }
    ::close(fd_);
    fd_ = -1;
  }
  controls_.clear();
}

// Fills controls_ with every enabled control (control classes skipped), keyed by normalize_name().
void V4L2Capture::enumerate_controls()
{
  controls_.clear();
  v4l2_query_ext_ctrl q{};
  q.id = V4L2_CTRL_FLAG_NEXT_CTRL | V4L2_CTRL_FLAG_NEXT_COMPOUND;
  while (xioctl(VIDIOC_QUERY_EXT_CTRL, &q) == 0) {
    if (!(q.flags & V4L2_CTRL_FLAG_DISABLED) && q.type != V4L2_CTRL_TYPE_CTRL_CLASS) {
      controls_[normalize_name(q.name)] = Control{q.id, q.type, q.minimum, q.maximum};
    }
    q.id |= V4L2_CTRL_FLAG_NEXT_CTRL | V4L2_CTRL_FLAG_NEXT_COMPOUND;
  }
}

bool V4L2Capture::has_control(const std::string & name) const
{
  return controls_.count(name) > 0;
}

const V4L2Capture::Control & V4L2Capture::control(const std::string & name) const
{
  const auto it = controls_.find(name);
  if (it == controls_.end()) {
    throw std::runtime_error(device_ + " has no control '" + name + "'");
  }
  return it->second;
}

std::pair<int64_t, int64_t> V4L2Capture::control_range(const std::string & name) const
{
  const auto & c = control(name);
  return {c.minimum, c.maximum};
}

std::vector<std::string> V4L2Capture::control_names() const
{
  std::vector<std::string> names;
  for (const auto & kv : controls_) {
    names.push_back(kv.first);
  }
  return names;
}

void V4L2Capture::set_control(const std::string & name, int64_t value)
{
  const auto & c = control(name);
  value = std::clamp(value, c.minimum, c.maximum);
  v4l2_ext_control ctrl{};
  ctrl.id = c.id;
  if (c.type == V4L2_CTRL_TYPE_INTEGER64) {
    ctrl.value64 = value;
  } else {
    ctrl.value = static_cast<int32_t>(value);
  }
  v4l2_ext_controls ctrls{};
  ctrls.which = V4L2_CTRL_WHICH_CUR_VAL;
  ctrls.count = 1;
  ctrls.controls = &ctrl;
  if (xioctl(VIDIOC_S_EXT_CTRLS, &ctrls) < 0) {
    throw sys_error("set control " + name);
  }
}

int64_t V4L2Capture::get_control(const std::string & name)
{
  const auto & c = control(name);
  v4l2_ext_control ctrl{};
  ctrl.id = c.id;
  v4l2_ext_controls ctrls{};
  ctrls.which = V4L2_CTRL_WHICH_CUR_VAL;
  ctrls.count = 1;
  ctrls.controls = &ctrl;
  if (xioctl(VIDIOC_G_EXT_CTRLS, &ctrls) < 0) {
    throw sys_error("get control " + name);
  }
  return c.type == V4L2_CTRL_TYPE_INTEGER64 ? ctrl.value64 : ctrl.value;
}

void V4L2Capture::set_format(
  uint32_t width, uint32_t height, uint32_t fourcc, uint32_t bytes_per_line)
{
  v4l2_format fmt{};
  fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  fmt.fmt.pix.width = width;
  fmt.fmt.pix.height = height;
  fmt.fmt.pix.pixelformat = fourcc;
  fmt.fmt.pix.field = V4L2_FIELD_ANY;
  fmt.fmt.pix.bytesperline = bytes_per_line;
  if (xioctl(VIDIOC_S_FMT, &fmt) < 0) {
    throw sys_error("VIDIOC_S_FMT");
  }
  if (fmt.fmt.pix.width != width || fmt.fmt.pix.height != height ||
    fmt.fmt.pix.pixelformat != fourcc)
  {
    throw std::runtime_error(
            "driver changed the format to " + std::to_string(fmt.fmt.pix.width) + "x" +
            std::to_string(fmt.fmt.pix.height));
  }
  width_ = fmt.fmt.pix.width;
  height_ = fmt.fmt.pix.height;
  bytes_per_line_ = fmt.fmt.pix.bytesperline;
}

// Requests and maps buffer_count mmap buffers (at least 2 must be granted), queues them all and starts streaming.
void V4L2Capture::start(unsigned buffer_count)
{
  if (streaming_) {
    return;
  }
  v4l2_requestbuffers req{};
  req.count = buffer_count;
  req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  req.memory = V4L2_MEMORY_MMAP;
  if (xioctl(VIDIOC_REQBUFS, &req) < 0) {
    throw sys_error("VIDIOC_REQBUFS");
  }
  if (req.count < 2) {
    throw std::runtime_error("driver gave fewer than 2 buffers");
  }
  buffers_.clear();
  for (unsigned i = 0; i < req.count; ++i) {
    v4l2_buffer buf{};
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;
    buf.index = i;
    if (xioctl(VIDIOC_QUERYBUF, &buf) < 0) {
      throw sys_error("VIDIOC_QUERYBUF");
    }
    void * p = ::mmap(nullptr, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, buf.m.offset);
    if (p == MAP_FAILED) {
      throw sys_error("mmap");
    }
    buffers_.push_back({p, buf.length});
    if (xioctl(VIDIOC_QBUF, &buf) < 0) {
      throw sys_error("VIDIOC_QBUF");
    }
  }
  int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  if (xioctl(VIDIOC_STREAMON, &type) < 0) {
    throw sys_error("VIDIOC_STREAMON");
  }
  streaming_ = true;
}

// Stops streaming, unmaps the buffers and frees them in the driver (REQBUFS with count 0).
void V4L2Capture::stop()
{
  if (fd_ < 0) {
    return;
  }
  if (streaming_) {
    int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    xioctl(VIDIOC_STREAMOFF, &type);
    streaming_ = false;
  }
  for (auto & b : buffers_) {
    ::munmap(b.start, b.length);
  }
  if (!buffers_.empty()) {
    buffers_.clear();
    v4l2_requestbuffers req{};
    req.count = 0;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    xioctl(VIDIOC_REQBUFS, &req);
  }
}

bool V4L2Capture::wait_frame(int timeout_ms, Frame & frame)
{
  pollfd pfd{fd_, POLLIN, 0};
  const int r = ::poll(&pfd, 1, timeout_ms);
  if (r < 0) {
    if (errno == EINTR) {
      return false;
    }
    throw sys_error("poll");
  }
  if (r == 0) {
    return false;
  }
  v4l2_buffer buf{};
  buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  buf.memory = V4L2_MEMORY_MMAP;
  if (xioctl(VIDIOC_DQBUF, &buf) < 0) {
    if (errno == EAGAIN) {
      return false;
    }
    throw sys_error("VIDIOC_DQBUF");
  }
  frame.index = static_cast<int>(buf.index);
  frame.data = static_cast<const uint8_t *>(buffers_.at(buf.index).start);
  frame.bytes_used = buf.bytesused;
  frame.sequence = buf.sequence;
  const bool monotonic =
    (buf.flags & V4L2_BUF_FLAG_TIMESTAMP_MASK) == V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC;
  frame.stamp_monotonic_ns = monotonic ?
    static_cast<int64_t>(buf.timestamp.tv_sec) * 1000000000LL + buf.timestamp.tv_usec * 1000LL :
    -1;
  return true;
}

void V4L2Capture::release(const Frame & frame)
{
  if (frame.index < 0) {
    return;
  }
  v4l2_buffer buf{};
  buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  buf.memory = V4L2_MEMORY_MMAP;
  buf.index = static_cast<uint32_t>(frame.index);
  if (xioctl(VIDIOC_QBUF, &buf) < 0) {
    throw sys_error("VIDIOC_QBUF");
  }
}

}  // namespace nlos_camera
