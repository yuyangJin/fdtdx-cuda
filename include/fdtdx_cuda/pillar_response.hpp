#pragma once
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <string>

namespace fdtdx_cuda {
using PillarPhasor = std::array<float,4>; // Ex.re, Ex.im, Ey.re, Ey.im
struct PillarResponse {
  double power, phase;
  float cross;
};

inline bool pillar_response(const PillarPhasor& pillar, const PillarPhasor& empty,
                            int pol, PillarResponse& result) {
  if (pol != 0 && pol != 1) return false;
  const float c = empty[2*pol], d = empty[2*pol+1];
  if ((c == 0 && d == 0) || !std::isfinite(c) || !std::isfinite(d)) return false;
  // Scaled complex64 division, including the rounded reciprocal.
  const bool real_larger = std::abs(c) >= std::abs(d);
  const float r = real_larger ? d/c : c/d;
  const float inv = 1.f / (real_larger ? c+d*r : d+c*r);
  auto ratio = [&](int i) {
    const float x = pillar[2*i], y = pillar[2*i+1];
    return std::array<float,2>{(real_larger ? x+y*r : y+x*r)*inv,
                               (real_larger ? y-x*r : y*r-x)*inv};
  };
  const auto co = ratio(pol), cross = ratio(1-pol);
  // HOLO promotes the co-polarized ratio before taking its magnitude.
  // The cross-polarized magnitude and square stay in single precision.
  const double mag = std::hypot(double(co[0]),double(co[1]));
  const float other = std::hypot(cross[0],cross[1]);
  // The baseline uses libm powers. A constant exponent lets the compiler
  // replace pow by multiplication, which differs by one ulp on some inputs.
  const volatile float exponent = 2.f;
  result = {std::pow(mag,double(exponent)),std::atan2(double(co[1]),double(co[0])),
            std::pow(other,float(exponent))};
  return std::isfinite(result.power) && std::isfinite(result.phase) && std::isfinite(result.cross);
}

inline int write_pillar_response(const std::string& path, const PillarResponse (&responses)[2]) {
  std::ofstream out(path);
  out << std::setprecision(std::numeric_limits<double>::max_digits10)
      << "{\"result\":{";
  for (int i=0; i<2; ++i) {
    const auto& value = responses[i];
    if (i) out << ',';
    out << '"' << "xy"[i] << "\":{\"T_rel\":" << value.power
        << ",\"phase_rad\":" << value.phase << ",\"cross_rel\":" << value.cross << '}';
  }
  out << "}}\n";
  out.close();
  return !out;
}
} // namespace fdtdx_cuda
