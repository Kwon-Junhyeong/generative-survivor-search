// Raw Bayer handling for sensors without an ISP path (OV5647 on JetPack 7 delivers RAW10
// left-aligned in 16-bit samples): black level, lens shading, white balance, demosaic, color
// correction, gamma, and exposure control.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

namespace nlos_camera
{

// Channel index used throughout: 0 = blue, 1 = green, 2 = red (OpenCV BGR order).
struct ChannelMeans
{
  double b = 0.0;
  double g = 0.0;
  double r = 0.0;
};

// pattern: the top-left 2x2 block in reading order, e.g. "bggr" (OV5647 in this driver).
// Returns the OpenCV demosaic code (cv::COLOR_Bayer??2BGR). Throws on an unknown pattern.
int opencv_bayer_code(const std::string & pattern);

// Per-channel means of a 16-bit Bayer image above the black level, sampling every `step`-th
// 2x2 block. Values are fractions of the range between the black level and full scale (0..1).
ChannelMeans bayer_means(
  const uint16_t * raw, int width, int height, size_t stride_bytes, const std::string & pattern,
  int step, uint16_t black_level = 0);

// Lens shading gains on a coarse grid, one table per channel, row-major, values at the cell
// centers of a grid_w x grid_h division of the image. Empty tables mean no correction.
struct LensShading
{
  int grid_w = 0;
  int grid_h = 0;
  std::vector<double> r;
  std::vector<double> g;
  std::vector<double> b;

  bool empty() const {return grid_w <= 0 || grid_h <= 0;}
  void validate() const;  // throws std::invalid_argument
};

// Bilinear interpolation of a grid table at pixel (x, y) of a width x height image. In the
// outer half cells, beyond the outermost cell centers, the surface is extended linearly (shading
// keeps growing towards the corners); the result is clamped to 1/16..16.
double grid_gain(
  const std::vector<double> & table, int grid_w, int grid_h, double x, double y, int width,
  int height);

// Color model in the form of a Raspberry Pi tuning file: the white point of the sensor along
// the color-temperature (CT) curve, and color correction matrices at several CTs.
struct ColorModel
{
  std::vector<double> ct_curve;              // (ct, r/g, b/g) triples, ct ascending
  std::vector<double> ccm_ct;                // ascending
  std::vector<std::array<double, 9>> ccms;   // camera RGB -> linear sRGB, row-major, rows R G B

  bool has_curve() const {return ct_curve.size() >= 6;}
  void validate() const;  // throws std::invalid_argument

  // Point of the curve closest to (r/g, b/g); returns its CT and its (r/g, b/g).
  struct WhitePoint
  {
    double ct;
    double r_over_g;
    double b_over_g;
  };
  WhitePoint closest(double r_over_g, double b_over_g) const;
  // Matrix at `ct`, linear in CT between the tabulated ones, held beyond the ends; identity when
  // the model has no matrices.
  std::array<double, 9> ccm_at(double ct) const;
};

// Converts 16-bit Bayer to 8-bit BGR:
//   raw - black level, lens shading and white-balance gains (on the Bayer samples)
//   -> demosaic (16-bit, linear) -> color correction matrix -> gamma lookup to 8 bits.
class BayerConverter
{
public:
  BayerConverter(const std::string & pattern, double gamma, uint16_t black_level = 0);

  // Builds the per-pixel shading map for a width x height image; an empty table clears it.
  void set_lens_shading(const LensShading & ls, int width, int height);
  void set_gains(double r, double g, double b);
  // Camera RGB -> linear sRGB, row-major with rows R G B. The identity matrix skips the step.
  void set_ccm(const std::array<double, 9> & rgb);
  // `bgr` must already be CV_8UC3 of the image size (it may wrap an external buffer).
  void convert(const uint16_t * raw, int width, int height, size_t stride_bytes, cv::Mat & bgr);

  struct Timing
  {
    double prepare_ms = 0.0;   // black level, shading, white balance
    double demosaic_ms = 0.0;
    double ccm_ms = 0.0;
    double tone_ms = 0.0;      // gamma lookup to 8 bits
  };
  const Timing & last_timing() const {return timing_;}

private:
  std::array<int, 4> site_channel_{};  // channel of (0,0), (0,1), (1,0), (1,1)
  int black_ = 0;
  std::array<float, 3> gain_{1.0f, 1.0f, 1.0f};   // white balance x range normalization
  float range_scale_ = 1.0f;                      // 65535 / (65535 - black)
  std::vector<float> shading_;                    // per pixel, empty = none
  int shading_w_ = 0;
  int shading_h_ = 0;
  bool ccm_identity_ = true;
  cv::Matx33f ccm_bgr_ = cv::Matx33f::eye();
  std::vector<uint8_t> lut_;                      // 65536 entries
  int cv_code_ = 0;
  cv::Mat bayer16_;
  cv::Mat linear16_;
  cv::Mat corrected16_;
  Timing timing_;
};

// Software auto exposure on a linear brightness measurement (0..1 of full scale).
// Exposure is raised first, then gain; both are lowered in the reverse order. With a flicker
// period (half the mains period, the same unit as the exposure), exposures of at least one
// period are whole multiples of it, so lamps on AC mains do not band the image.
class AutoExposure
{
public:
  struct Limits
  {
    double min_exposure;
    double max_exposure;
    double min_gain;
    double max_gain;
  };

  AutoExposure(double target_level, Limits limits, double flicker_period = 0.0);
  // Updates exposure/gain in place. Returns true if they changed enough to send.
  bool update(double measured_level, double & exposure, double & gain) const;

private:
  double target_;
  Limits lim_;
  double flicker_period_;
};

}  // namespace nlos_camera
