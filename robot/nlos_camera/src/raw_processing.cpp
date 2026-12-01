// Software ISP of the OV5647 node: Bayer statistics, lens shading grid, color model, BayerConverter
// (16-bit Bayer -> 8-bit BGR) and AutoExposure. The interfaces are documented in raw_processing.hpp.
#include "nlos_camera/raw_processing.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace nlos_camera
{
namespace
{

int channel_of(char c)
{
  switch (c) {
    case 'b': case 'B': return 0;
    case 'g': case 'G': return 1;
    case 'r': case 'R': return 2;
    default: throw std::invalid_argument(std::string("bad Bayer letter '") + c + "'");
  }
}

// Channel index (0 b, 1 g, 2 r) of the 2x2 sites (0,0), (0,1), (1,0), (1,1) for a pattern such as "bggr".
std::array<int, 4> site_channels(const std::string & pattern)
{
  if (pattern.size() != 4) {
    throw std::invalid_argument("Bayer pattern must have 4 letters, got '" + pattern + "'");
  }
  std::array<int, 4> s{};
  for (int i = 0; i < 4; ++i) {
    s[i] = channel_of(pattern[i]);
  }
  return s;
}

double ms_since(std::chrono::steady_clock::time_point t0)
{
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

int opencv_bayer_code(const std::string & pattern)
{
  // OpenCV names a Bayer layout after the 2x2 block that starts at row 1, column 1, i.e.
  // one pixel down and right of the top-left block. A "bggr" sensor is therefore BayerRG.
  std::string p;
  for (const char c : pattern) {
    p += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  if (p == "bggr") {return cv::COLOR_BayerRG2BGR;}
  if (p == "rggb") {return cv::COLOR_BayerBG2BGR;}
  if (p == "gbrg") {return cv::COLOR_BayerGR2BGR;}
  if (p == "grbg") {return cv::COLOR_BayerGB2BGR;}
  throw std::invalid_argument("unknown Bayer pattern '" + pattern + "'");
}

ChannelMeans bayer_means(
  const uint16_t * raw, int width, int height, size_t stride_bytes, const std::string & pattern,
  int step, uint16_t black_level)
{
  const auto site = site_channels(pattern);
  step = std::max(step, 1);
  std::array<double, 3> sum{0.0, 0.0, 0.0};
  std::array<double, 3> count{0.0, 0.0, 0.0};
  const auto * base = reinterpret_cast<const uint8_t *>(raw);
  for (int y = 0; y + 1 < height; y += 2 * step) {
    for (int dy = 0; dy < 2; ++dy) {
      const auto * row = reinterpret_cast<const uint16_t *>(base + (y + dy) * stride_bytes);
      for (int x = 0; x + 1 < width; x += 2 * step) {
        for (int dx = 0; dx < 2; ++dx) {
          const int c = site[dy * 2 + dx];
          const uint16_t v = row[x + dx];
          sum[c] += v > black_level ? v - black_level : 0;
          count[c] += 1.0;
        }
      }
    }
  }
  const double range = 65535.0 - black_level;
  ChannelMeans m;
  m.b = count[0] > 0 ? sum[0] / count[0] / range : 0.0;
  m.g = count[1] > 0 ? sum[1] / count[1] / range : 0.0;
  m.r = count[2] > 0 ? sum[2] / count[2] / range : 0.0;
  return m;
}

void LensShading::validate() const
{
  if (empty()) {
    return;
  }
  const size_t n = static_cast<size_t>(grid_w) * grid_h;
  for (const auto * t : {&r, &g, &b}) {
    if (t->size() != n) {
      throw std::invalid_argument("lens shading tables need grid_w x grid_h values each");
    }
    for (const double v : *t) {
      if (!(v > 0.0 && v <= 16.0)) {
        throw std::invalid_argument("lens shading gains must lie in (0, 16]");
      }
    }
  }
}

double grid_gain(
  const std::vector<double> & table, int grid_w, int grid_h, double x, double y, int width,
  int height)
{
  // position in cell-center units; fx, fy fall outside 0..1 in the outer half cells
  const double gx = x * grid_w / width - 0.5;
  const double gy = y * grid_h / height - 0.5;
  const int i0 = grid_w > 1 ? std::clamp(static_cast<int>(std::floor(gx)), 0, grid_w - 2) : 0;
  const int j0 = grid_h > 1 ? std::clamp(static_cast<int>(std::floor(gy)), 0, grid_h - 2) : 0;
  const int i1 = grid_w > 1 ? i0 + 1 : 0;
  const int j1 = grid_h > 1 ? j0 + 1 : 0;
  const double fx = grid_w > 1 ? gx - i0 : 0.0;
  const double fy = grid_h > 1 ? gy - j0 : 0.0;
  const auto at = [&](int i, int j) {return table[static_cast<size_t>(j) * grid_w + i];};
  const double v = (1 - fy) * ((1 - fx) * at(i0, j0) + fx * at(i1, j0)) +
    fy * ((1 - fx) * at(i0, j1) + fx * at(i1, j1));
  return std::clamp(v, 1.0 / 16.0, 16.0);
}

void ColorModel::validate() const
{
  if (!ct_curve.empty()) {
    if (ct_curve.size() % 3 != 0 || ct_curve.size() < 6) {
      throw std::invalid_argument("awb.ct_curve needs at least two (ct, r/g, b/g) triples");
    }
    for (size_t i = 3; i < ct_curve.size(); i += 3) {
      if (ct_curve[i] <= ct_curve[i - 3]) {
        throw std::invalid_argument("awb.ct_curve must be sorted by color temperature");
      }
    }
  }
  if (ccm_ct.size() != ccms.size()) {
    throw std::invalid_argument("ccm.ct and ccm.matrices describe a different number of matrices");
  }
  for (size_t i = 1; i < ccm_ct.size(); ++i) {
    if (ccm_ct[i] <= ccm_ct[i - 1]) {
      throw std::invalid_argument("ccm.ct must be ascending");
    }
  }
}

ColorModel::WhitePoint ColorModel::closest(double rg, double bg) const
{
  WhitePoint best{ct_curve[0], ct_curve[1], ct_curve[2]};
  double best_d = std::numeric_limits<double>::infinity();
  for (size_t i = 3; i < ct_curve.size(); i += 3) {
    const double c0 = ct_curve[i - 3], r0 = ct_curve[i - 2], b0 = ct_curve[i - 1];
    const double c1 = ct_curve[i], r1 = ct_curve[i + 1], b1 = ct_curve[i + 2];
    const double dr = r1 - r0, db = b1 - b0;
    const double len2 = dr * dr + db * db;
    const double t = len2 > 0.0 ? std::clamp(((rg - r0) * dr + (bg - b0) * db) / len2, 0.0, 1.0) :
      0.0;
    const double pr = r0 + t * dr, pb = b0 + t * db;
    const double d = (rg - pr) * (rg - pr) + (bg - pb) * (bg - pb);
    if (d < best_d) {
      best_d = d;
      best = {c0 + t * (c1 - c0), pr, pb};
    }
  }
  return best;
}

std::array<double, 9> ColorModel::ccm_at(double ct) const
{
  if (ccms.empty()) {
    return {1, 0, 0, 0, 1, 0, 0, 0, 1};
  }
  if (ct <= ccm_ct.front()) {
    return ccms.front();
  }
  if (ct >= ccm_ct.back()) {
    return ccms.back();
  }
  size_t i = 1;
  while (ccm_ct[i] < ct) {
    ++i;
  }
  const double t = (ct - ccm_ct[i - 1]) / (ccm_ct[i] - ccm_ct[i - 1]);
  std::array<double, 9> m{};
  for (int k = 0; k < 9; ++k) {
    m[k] = (1 - t) * ccms[i - 1][k] + t * ccms[i][k];
  }
  return m;
}

BayerConverter::BayerConverter(const std::string & pattern, double gamma, uint16_t black_level)
: site_channel_(site_channels(pattern)), black_(black_level),
  range_scale_(static_cast<float>(65535.0 / (65535.0 - black_level))), lut_(65536),
  cv_code_(opencv_bayer_code(pattern))
{
  gamma = gamma > 0.0 ? gamma : 1.0;
  for (int v = 0; v < 65536; ++v) {
    const double x = v / 65535.0;
    lut_[v] = static_cast<uint8_t>(std::lround(255.0 * std::pow(x, 1.0 / gamma)));
  }
  set_gains(1.0, 1.0, 1.0);
}

void BayerConverter::set_lens_shading(const LensShading & ls, int width, int height)
{
  shading_.clear();
  shading_w_ = shading_h_ = 0;
  if (ls.empty()) {
    return;
  }
  ls.validate();
  shading_.resize(static_cast<size_t>(width) * height);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int c = site_channel_[(y & 1) * 2 + (x & 1)];
      const auto & table = c == 0 ? ls.b : (c == 1 ? ls.g : ls.r);
      shading_[static_cast<size_t>(y) * width + x] = static_cast<float>(
        grid_gain(table, ls.grid_w, ls.grid_h, x + 0.5, y + 0.5, width, height));
    }
  }
  shading_w_ = width;
  shading_h_ = height;
}

void BayerConverter::set_gains(double r, double g, double b)
{
  const auto scaled = [this](double x) {
      return static_cast<float>(std::clamp(x, 0.0, 16.0)) * range_scale_;
    };
  gain_ = {scaled(b), scaled(g), scaled(r)};
}

void BayerConverter::set_ccm(const std::array<double, 9> & m)
{
  static const std::array<double, 9> eye{1, 0, 0, 0, 1, 0, 0, 0, 1};
  ccm_identity_ = true;
  for (int k = 0; k < 9; ++k) {
    ccm_identity_ = ccm_identity_ && std::abs(m[k] - eye[k]) < 1e-6;
  }
  // rows and columns R G B -> B G R
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      ccm_bgr_(i, j) = static_cast<float>(m[(2 - i) * 3 + (2 - j)]);
    }
  }
}

void BayerConverter::convert(
  const uint16_t * raw, int width, int height, size_t stride_bytes, cv::Mat & bgr)
{
  if (bgr.rows != height || bgr.cols != width || bgr.type() != CV_8UC3) {
    throw std::invalid_argument("output image has the wrong size or type");
  }
  if (!shading_.empty() && (shading_w_ != width || shading_h_ != height)) {
    throw std::invalid_argument("the lens shading map was built for another image size");
  }
  auto t0 = std::chrono::steady_clock::now();

  // black level, lens shading and white balance on the Bayer samples, still linear
  bayer16_.create(height, width, CV_16UC1);
  const auto * base = reinterpret_cast<const uint8_t *>(raw);
  const int black = black_;
  for (int y = 0; y < height; ++y) {
    const auto * in = reinterpret_cast<const uint16_t *>(base + y * stride_bytes);
    auto * out = bayer16_.ptr<uint16_t>(y);
    const float g[2] = {gain_[site_channel_[(y & 1) * 2]], gain_[site_channel_[(y & 1) * 2 + 1]]};
    const float * s = shading_.empty() ? nullptr : &shading_[static_cast<size_t>(y) * width];
    for (int x = 0; x < width; ++x) {
      float v = static_cast<float>(std::max(static_cast<int>(in[x]) - black, 0)) * g[x & 1];
      if (s) {
        v *= s[x];
      }
      out[x] = static_cast<uint16_t>(std::min(v + 0.5f, 65535.0f));
    }
  }
  timing_.prepare_ms = ms_since(t0);

  t0 = std::chrono::steady_clock::now();
  cv::cvtColor(bayer16_, linear16_, cv_code_);
  timing_.demosaic_ms = ms_since(t0);

  t0 = std::chrono::steady_clock::now();
  const cv::Mat * lin = &linear16_;
  if (!ccm_identity_) {
    cv::transform(linear16_, corrected16_, cv::Mat(ccm_bgr_));  // saturates to 0..65535
    lin = &corrected16_;
  }
  timing_.ccm_ms = ms_since(t0);

  t0 = std::chrono::steady_clock::now();
  for (int y = 0; y < height; ++y) {
    const auto * in = lin->ptr<uint16_t>(y);
    auto * out = bgr.ptr<uint8_t>(y);
    for (int i = 0; i < width * 3; ++i) {
      out[i] = lut_[in[i]];
    }
  }
  timing_.tone_ms = ms_since(t0);
}

AutoExposure::AutoExposure(double target_level, Limits limits, double flicker_period)
: target_(target_level), lim_(limits), flicker_period_(flicker_period) {}

bool AutoExposure::update(double measured, double & exposure, double & gain) const
{
  double ratio = measured > 1e-5 ? target_ / measured : 4.0;
  if (std::abs(std::log(ratio)) < std::log(1.08)) {
    return false;  // inside the dead band (within a factor 1.08 of the target)
  }
  ratio = std::clamp(ratio, 0.25, 4.0);
  ratio = std::pow(ratio, 0.6);  // partial step: the sensor applies changes with a delay
  const double total = exposure * gain * ratio;
  double new_exposure = std::clamp(total / lim_.min_gain, lim_.min_exposure, lim_.max_exposure);
  if (flicker_period_ > 0.0 && new_exposure >= flicker_period_) {
    new_exposure = std::floor(new_exposure / flicker_period_ + 1e-9) * flicker_period_;
  }
  const double new_gain = std::clamp(total / new_exposure, lim_.min_gain, lim_.max_gain);
  const bool changed = std::abs(new_exposure - exposure) > 0.02 * exposure ||
    std::abs(new_gain - gain) > 0.02 * gain;
  exposure = new_exposure;
  gain = new_gain;
  return changed;
}

}  // namespace nlos_camera
