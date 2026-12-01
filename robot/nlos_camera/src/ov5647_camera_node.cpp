// OV5647 camera node for JetPack 7 (raw V4L2 path, no Argus/ISP).
// Publishes ~/image_raw (bgr8) and ~/camera_info. Black level, lens shading, white balance,
// demosaicing, color correction, gamma and auto exposure run here because the sensor has no
// ISP tuning on this platform.
//
//   ros2 launch nlos_camera camera.launch.py      (parameters: config/ov5647.yaml)
//
// nlos_bringup/launch/console.launch.py also starts it, with sensor_mode 3 and 15 fps. Capture runs on its
// own thread; on any device error the device is closed and reopened after 2 s.
#include <linux/videodev2.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"

#include "nlos_camera/raw_processing.hpp"
#include "nlos_camera/v4l2_capture.hpp"

namespace nlos_camera
{
namespace
{

struct Mode
{
  int width;
  int height;
  int bytes_per_line;  // 0 = driver default
  double max_fps;
};

// Modes of the ov5647-jetson driver (sensor_mode control). The V4L2 format must match the
// selected mode or the Orin VI times out; 1296x972 needs a 2624-byte stride.
const std::map<int, Mode> kModes = {
  {0, {2592, 1944, 0, 15.0}},
  {1, {1920, 1080, 0, 30.0}},
  {2, {1296, 972, 2624, 30.0}},
  {3, {640, 480, 0, 90.0}},
  {4, {1280, 720, 0, 60.0}},
};

// Current time of a POSIX clock in nanoseconds.
int64_t clock_ns(clockid_t id)
{
  timespec ts{};
  clock_gettime(id, &ts);
  return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

}  // namespace

class Ov5647CameraNode : public rclcpp::Node
{
public:
  explicit Ov5647CameraNode(const rclcpp::NodeOptions & options)
  : Node("ov5647_camera", options)
  {
    device_ = declare_parameter("device", std::string("/dev/video0"));
    sensor_mode_ = declare_parameter("sensor_mode", 4);
    fps_ = declare_parameter("fps", 30.0);
    frame_id_ = declare_parameter("frame_id", std::string("camera_optical_frame"));
    pattern_ = declare_parameter("bayer_pattern", std::string("bggr"));
    gamma_ = declare_parameter("gamma", 2.2);
    auto_exposure_ = declare_parameter("auto_exposure", true);
    target_level_ = declare_parameter("target_level", 0.18);
    exposure_us_ = declare_parameter("exposure_us", 20000.0);
    gain_ = declare_parameter("gain", 32.0);
    max_exposure_us_ = declare_parameter("max_exposure_us", 30000.0);
    max_gain_ = declare_parameter("max_gain", 160.0);
    auto_wb_ = declare_parameter("auto_white_balance", true);
    wb_gains_ = declare_parameter("wb_gains", std::vector<double>{1.0, 1.0, 1.0});  // r g b
    black_ = declare_parameter("black_level", 0);
    anti_flicker_hz_ = declare_parameter("anti_flicker_hz", 0.0);
    shading_.grid_w = static_cast<int>(declare_parameter("lens_shading.grid_w", 0));
    shading_.grid_h = static_cast<int>(declare_parameter("lens_shading.grid_h", 0));
    shading_.r = declare_parameter("lens_shading.r", std::vector<double>{});
    shading_.g = declare_parameter("lens_shading.g", std::vector<double>{});
    shading_.b = declare_parameter("lens_shading.b", std::vector<double>{});
    color_.ct_curve = declare_parameter("awb.ct_curve", std::vector<double>{});
    awb_on_curve_ = declare_parameter("awb.on_curve", true);
    color_.ccm_ct = declare_parameter("ccm.ct", std::vector<double>{});
    const auto ccm_values = declare_parameter("ccm.matrices", std::vector<double>{});
    buffers_ = declare_parameter("buffers", 4);
    log_timing_ = declare_parameter("log_timing", false);
    k_ = declare_parameter("camera_info.k", std::vector<double>(9, 0.0));
    d_ = declare_parameter("camera_info.d", std::vector<double>(5, 0.0));

    const auto mode_it = kModes.find(static_cast<int>(sensor_mode_));
    if (mode_it == kModes.end()) {
      throw std::invalid_argument("sensor_mode must be 0..4");
    }
    mode_ = mode_it->second;
    if (fps_ <= 0.0 || fps_ > mode_.max_fps) {
      RCLCPP_WARN(get_logger(), "fps %.1f out of range for mode %ld, using %.1f", fps_,
        sensor_mode_, mode_.max_fps);
      fps_ = mode_.max_fps;
    }
    if (wb_gains_.size() != 3) {
      throw std::invalid_argument("wb_gains needs three values (r g b)");
    }
    if (k_.size() != 9) {
      throw std::invalid_argument("camera_info.k needs nine values (row-major 3x3)");
    }
    if (black_ < 0 || black_ > 32767) {
      throw std::invalid_argument("black_level is in 16-bit units and must lie in 0..32767");
    }
    if (ccm_values.size() != 9 * color_.ccm_ct.size()) {
      throw std::invalid_argument("ccm.matrices needs nine values per entry of ccm.ct");
    }
    for (size_t i = 0; i < color_.ccm_ct.size(); ++i) {
      std::array<double, 9> m{};
      std::copy_n(ccm_values.begin() + 9 * i, 9, m.begin());
      color_.ccms.push_back(m);
    }
    color_.validate();
    if (color_.ccms.size() > 1 && !color_.has_curve()) {
      throw std::invalid_argument("several color matrices need awb.ct_curve to choose between them");
    }
    shading_.validate();

    converter_ = std::make_unique<BayerConverter>(pattern_, gamma_, static_cast<uint16_t>(black_));
    converter_->set_gains(wb_gains_[0], wb_gains_[1], wb_gains_[2]);
    update_ccm(wb_gains_[0], wb_gains_[2]);
    image_pub_ = create_publisher<sensor_msgs::msg::Image>("~/image_raw", rclcpp::SensorDataQoS());
    info_pub_ = create_publisher<sensor_msgs::msg::CameraInfo>(
      "~/camera_info", rclcpp::SensorDataQoS());

    running_ = true;
    thread_ = std::thread([this] {run();});
  }

  ~Ov5647CameraNode() override
  {
    running_ = false;
    if (thread_.joinable()) {
      thread_.join();
    }
  }

private:
  // Capture thread: open, stream, and on an error close and retry after 2 s until shutdown.
  void run()
  {
    while (running_ && rclcpp::ok()) {
      try {
        open_and_configure();
        capture_loop();
      } catch (const std::exception & e) {
        RCLCPP_ERROR(get_logger(), "%s; retrying in 2 s", e.what());
      }
      cam_.close();
      for (int i = 0; i < 20 && running_; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
    }
  }

  // Selects the sensor mode and RAW10 format, sets the exposure limits and start values, builds the lens
  // shading map for the image size and starts streaming.
  void open_and_configure()
  {
    cam_.open(device_);
    for (const char * c : {"sensor_mode", "exposure", "gain", "frame_rate"}) {
      if (!cam_.has_control(c)) {
        throw std::runtime_error(device_ + " lacks control '" + std::string(c) +
                "' (is the ov5647 driver loaded?)");
      }
    }
    cam_.set_control("sensor_mode", sensor_mode_);
    cam_.set_format(mode_.width, mode_.height, V4L2_PIX_FMT_SBGGR10, mode_.bytes_per_line);

    const auto er = cam_.control_range("exposure");
    const auto gr = cam_.control_range("gain");
    // exposure cannot exceed the frame period
    const double frame_us = 1e6 / fps_;
    limits_ = {static_cast<double>(er.first),
      std::min({max_exposure_us_, static_cast<double>(er.second), 0.95 * frame_us}),
      static_cast<double>(std::max<int64_t>(gr.first, 1)),
      std::min(max_gain_, static_cast<double>(gr.second))};
    exposure_us_ = std::clamp(exposure_us_, limits_.min_exposure, limits_.max_exposure);
    gain_ = std::clamp(gain_, limits_.min_gain, limits_.max_gain);
    apply_exposure();
    converter_->set_lens_shading(shading_, static_cast<int>(cam_.width()),
      static_cast<int>(cam_.height()));

    cam_.start(static_cast<unsigned>(buffers_));
    // the driver resets frame_rate at stream start, so set it afterwards
    cam_.set_control("frame_rate", static_cast<int64_t>(std::llround(fps_ * 1e6)));
    RCLCPP_INFO(get_logger(), "%s mode %ld: %ux%u stride %u @ %.1f fps, exposure %.0f us gain %.0f",
      device_.c_str(), sensor_mode_, cam_.width(), cam_.height(), cam_.bytes_per_line(), fps_,
      exposure_us_, gain_);
  }

  // Writes exposure_us_ (microseconds) and gain_ (1/16 steps) to the driver controls.
  void apply_exposure()
  {
    cam_.set_control("exposure", static_cast<int64_t>(std::llround(exposure_us_)));
    cam_.set_control("gain", static_cast<int64_t>(std::llround(gain_)));
  }

  // Color matrix for the illuminant implied by the white-balance gains (gains = 1 / white point).
  void update_ccm(double wb_r, double wb_b)
  {
    if (color_.has_curve()) {
      ct_ = color_.closest(1.0 / wb_r, 1.0 / wb_b).ct;
      converter_->set_ccm(color_.ccm_at(ct_));
    } else {
      converter_->set_ccm(color_.ccm_at(0.0));  // the single matrix, or the identity
    }
  }

  // Per frame: auto exposure / white balance statistics (every 3rd frame), conversion to bgr8, publishing of
  // the image and its CameraInfo. Throws after 3 s without a frame.
  void capture_loop()
  {
    const double flicker_us = anti_flicker_hz_ > 0.0 ? 1e6 / (2.0 * anti_flicker_hz_) : 0.0;
    const AutoExposure ae(target_level_, limits_, flicker_us);
    const int w = static_cast<int>(cam_.width());
    const int h = static_cast<int>(cam_.height());
    const size_t stride = cam_.bytes_per_line();
    const auto black = static_cast<uint16_t>(black_);
    int timeouts = 0;
    uint64_t count = 0;
    double wb_r = wb_gains_[0];
    double wb_b = wb_gains_[2];
    BayerConverter::Timing sum{};
    int timed = 0;
    auto window_start = std::chrono::steady_clock::now();

    while (running_ && rclcpp::ok()) {
      Frame f;
      if (!cam_.wait_frame(1000, f)) {
        if (++timeouts >= 3) {
          throw std::runtime_error("no frames for 3 s");
        }
        continue;
      }
      timeouts = 0;
      if (f.bytes_used < stride * static_cast<size_t>(h)) {
        cam_.release(f);
        continue;
      }
      const auto * raw = reinterpret_cast<const uint16_t *>(f.data);

      // statistics every 3rd frame: the sensor applies new settings two frames later
      if (count % 3 == 0 && (auto_exposure_ || auto_wb_)) {
        const ChannelMeans m = bayer_means(raw, w, h, stride, pattern_, 8, black);
        if (auto_wb_ && m.r > 1e-4 && m.g > 1e-4 && m.b > 1e-4) {
          // gray world, moved onto the sensor's white-point curve when one is given
          double rg = m.r / m.g;
          double bg = m.b / m.g;
          if (color_.has_curve() && awb_on_curve_) {
            const auto wp = color_.closest(rg, bg);
            rg = wp.r_over_g;
            bg = wp.b_over_g;
          }
          wb_r = 0.8 * wb_r + 0.2 * std::clamp(1.0 / rg, 0.25, 4.0);
          wb_b = 0.8 * wb_b + 0.2 * std::clamp(1.0 / bg, 0.25, 4.0);
          converter_->set_gains(wb_r, 1.0, wb_b);
          update_ccm(wb_r, wb_b);
        }
        if (auto_exposure_) {
          const double level = 0.299 * m.r * wb_r + 0.587 * m.g + 0.114 * m.b * wb_b;
          if (ae.update(level, exposure_us_, gain_)) {
            apply_exposure();
          }
        }
      }

      auto msg = std::make_unique<sensor_msgs::msg::Image>();
      msg->header.frame_id = frame_id_;
      msg->header.stamp = to_ros_time(f.stamp_monotonic_ns);
      msg->height = static_cast<uint32_t>(h);
      msg->width = static_cast<uint32_t>(w);
      msg->encoding = "bgr8";
      msg->is_bigendian = 0;
      msg->step = static_cast<uint32_t>(w * 3);
      msg->data.resize(static_cast<size_t>(w) * h * 3);
      cv::Mat out(h, w, CV_8UC3, msg->data.data());
      converter_->convert(raw, w, h, stride, out);
      cam_.release(f);
      if (log_timing_) {
        const auto & t = converter_->last_timing();
        sum.prepare_ms += t.prepare_ms;
        sum.demosaic_ms += t.demosaic_ms;
        sum.ccm_ms += t.ccm_ms;
        sum.tone_ms += t.tone_ms;
        ++timed;
        const double secs = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - window_start).count();
        if (secs >= 5.0) {
          RCLCPP_INFO(get_logger(),
            "%.1f fps | per frame: prepare %.1f ms, demosaic %.1f ms, ccm %.1f ms, tone %.1f ms | "
            "exposure %.0f us gain %.0f, wb r %.2f b %.2f, ct %.0f K",
            timed / secs, sum.prepare_ms / timed, sum.demosaic_ms / timed, sum.ccm_ms / timed,
            sum.tone_ms / timed, exposure_us_, gain_, wb_r, wb_b, ct_);
          sum = {};
          timed = 0;
          window_start = std::chrono::steady_clock::now();
        }
      }

      auto info = std::make_unique<sensor_msgs::msg::CameraInfo>();
      info->header = msg->header;
      info->width = msg->width;
      info->height = msg->height;
      info->distortion_model = "plumb_bob";
      info->d = d_;
      std::copy_n(k_.begin(), std::min<size_t>(9, k_.size()), info->k.begin());
      info->r = {1, 0, 0, 0, 1, 0, 0, 0, 1};
      info->p = {k_[0], k_[1], k_[2], 0.0, k_[3], k_[4], k_[5], 0.0, k_[6], k_[7], k_[8], 0.0};
      image_pub_->publish(std::move(msg));
      info_pub_->publish(std::move(info));
      ++count;
    }
  }

  // Driver CLOCK_MONOTONIC stamp -> system time, using the current offset between the two clocks;
  // now() when the driver gave no monotonic stamp.
  rclcpp::Time to_ros_time(int64_t mono_ns) const
  {
    if (mono_ns < 0) {
      return now();
    }
    const int64_t offset = clock_ns(CLOCK_REALTIME) - clock_ns(CLOCK_MONOTONIC);
    return rclcpp::Time(mono_ns + offset, RCL_SYSTEM_TIME);
  }

  // parameters
  std::string device_;
  int64_t sensor_mode_;
  double fps_;
  std::string frame_id_;
  std::string pattern_;
  double gamma_;
  bool auto_exposure_;
  double target_level_;
  double exposure_us_;
  double gain_;
  double max_exposure_us_;
  double max_gain_;
  bool auto_wb_;
  std::vector<double> wb_gains_;
  int64_t black_;
  double anti_flicker_hz_;
  LensShading shading_;
  ColorModel color_;
  bool awb_on_curve_;
  int64_t buffers_;
  bool log_timing_;
  double ct_ = 0.0;
  std::vector<double> k_;
  std::vector<double> d_;

  Mode mode_{};
  AutoExposure::Limits limits_{};
  V4L2Capture cam_;
  std::unique_ptr<BayerConverter> converter_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image_pub_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr info_pub_;
  std::atomic<bool> running_{false};
  std::thread thread_;
};

}  // namespace nlos_camera

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<nlos_camera::Ov5647CameraNode>(rclcpp::NodeOptions());
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
