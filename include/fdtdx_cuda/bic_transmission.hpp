#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

namespace fdtdx_cuda {
constexpr int waves = 351;
// Each wavelength has Ex.real, Ex.imag, Ey.real, Ey.imag.
using Spectrum = std::array<float,4*waves>;

// Follow the baseline's complex64 scaled division and vector magnitude.
// Keep the reciprocal and each float rounding, including the explicit
// fused square-plus-one in the magnitude.
inline float transmission(float x, float y, float c, float d) {
  if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(c) || !std::isfinite(d)
      || (c == 0 && d == 0)) return std::numeric_limits<float>::quiet_NaN();
  const bool real_larger = std::abs(c) >= std::abs(d);
  const float r = real_larger ? d/c : c/d;
  const float inv = 1.f / (real_larger ? c + d*r : d + c*r);
  const float re = std::abs((real_larger ? x+y*r : y+x*r)*inv);
  const float im = std::abs((real_larger ? y-x*r : y*r-x)*inv);
  const float hi = std::max(re,im);
  if (hi == 0) return 0;
  const float t = std::min(re,im)/hi;
  const float mag = hi*std::sqrt(std::fma(t,t,1.f));
  return mag*mag;
}

inline int write_transmission(const Spectrum& bars, const Spectrum& empty,
                              char pol, const std::string& path) {
  std::array<float,waves> result{};
  for (int i=0; i<waves; ++i) {
    const int q = 4*i + (pol == 'y' ? 2 : 0);
    result[i] = transmission(bars[q],bars[q+1],empty[q],empty[q+1]);
    if (!std::isfinite(result[i])) {
      std::cerr << "invalid or zero reference or nonfinite transmission at index " << i << '\n';
      return 1;
    }
  }
  std::ofstream out(path);
  out << "wavelength_nm,T_rel\n" << std::setprecision(std::numeric_limits<float>::max_digits10);
  for (int i=0; i<waves; ++i)
    out << (6150+i)/10 << '.' << i%10 << ',' << result[i] << '\n';
  out.close();
  return !out;
}
} // namespace fdtdx_cuda
