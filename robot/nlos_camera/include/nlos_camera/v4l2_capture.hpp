// Minimal V4L2 single-planar mmap capture with controls addressed by name (the names
// v4l2-ctl prints, e.g. "sensor_mode", "exposure", "gain", "frame_rate").
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace nlos_camera
{

// A dequeued buffer. `data` points into the driver's mmap buffer and stays valid until release().
struct Frame
{
  int index = -1;                   // buffer index; -1 = no buffer
  const uint8_t * data = nullptr;
  size_t bytes_used = 0;
  uint32_t sequence = 0;
  int64_t stamp_monotonic_ns = -1;  // -1 if the driver did not give a monotonic stamp
};

class V4L2Capture
{
public:
  V4L2Capture() = default;
  ~V4L2Capture();
  V4L2Capture(const V4L2Capture &) = delete;
  V4L2Capture & operator=(const V4L2Capture &) = delete;

  void open(const std::string & device);  // throws std::runtime_error
  void close();
  bool is_open() const {return fd_ >= 0;}

  bool has_control(const std::string & name) const;
  std::pair<int64_t, int64_t> control_range(const std::string & name) const;
  void set_control(const std::string & name, int64_t value);  // clamps to the range; throws
  int64_t get_control(const std::string & name);
  std::vector<std::string> control_names() const;

  // Sets the format and reads back what the driver accepted. bytes_per_line 0 = driver default.
  void set_format(uint32_t width, uint32_t height, uint32_t fourcc, uint32_t bytes_per_line);
  uint32_t width() const {return width_;}
  uint32_t height() const {return height_;}
  uint32_t bytes_per_line() const {return bytes_per_line_;}

  void start(unsigned buffer_count);
  void stop();
  bool streaming() const {return streaming_;}

  // Waits up to timeout_ms for a filled buffer. Returns false on timeout. Throws on errors.
  bool wait_frame(int timeout_ms, Frame & frame);
  void release(const Frame & frame);  // hands the buffer back to the driver (requeue)

  // v4l2-ctl's control-name normalization: lower case, runs of other characters become one '_'.
  static std::string normalize_name(const std::string & name);

private:
  struct Control
  {
    uint32_t id;
    uint32_t type;
    int64_t minimum;
    int64_t maximum;
  };
  struct Buffer
  {
    void * start;
    size_t length;
  };

  void enumerate_controls();
  const Control & control(const std::string & name) const;
  int xioctl(unsigned long request, void * arg) const;

  int fd_ = -1;
  std::string device_;
  std::map<std::string, Control> controls_;
  std::vector<Buffer> buffers_;
  uint32_t width_ = 0;
  uint32_t height_ = 0;
  uint32_t bytes_per_line_ = 0;
  bool streaming_ = false;
};

}  // namespace nlos_camera
