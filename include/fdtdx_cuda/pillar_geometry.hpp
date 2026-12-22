#pragma once

#include <array>
#include <cmath>
#include <stdexcept>

namespace fdtdx_cuda {

// A centered rectangle in one periodic cell. Each transverse pixel has
// 8 x 8 sample centers. Count on each axis independently, then multiply.
struct PillarRectangle {
  double width_x_nm = 200.;
  double width_y_nm = 120.;
  static constexpr double period_nm = 400.;
  static constexpr int samples = 8;
  static constexpr int full = samples*samples;
  static constexpr int substrate = full+1;

  bool valid() const {
    return width_x_nm >= 0 && width_x_nm <= period_nm &&
           width_y_nm >= 0 && width_y_nm <= period_nm;
  }

  template<int MaxSide>
  struct Coverage {
    unsigned char x[MaxSide]{}, y[MaxSide]{};
  };

  template<int MaxSide>
  Coverage<MaxSide> coverage(int nx, int ny) const {
    if (!valid() || nx < 1 || ny < 1 || nx > MaxSide || ny > MaxSide)
      throw std::invalid_argument("invalid pillar or grid dimensions");
    Coverage<MaxSide> counts;
    auto sample = [](unsigned char* axis, int cells, double width) {
      const int total = cells*samples;
      for (int i = 0; i < total; ++i) {
        const double pos = (i + .5 - total/2.) * (period_nm/total);
        if (std::abs(pos) <= width/2.) ++axis[i/samples];
      }
    };
    sample(counts.x, nx, width_x_nm);
    sample(counts.y, ny, width_y_nm);
    return counts;
  }

  // The reference mixes inverse permittivities, including at corners.
  static std::array<float, substrate+1> inverse_permittivities() {
    std::array<float, substrate+1> values{};
    for (int occupied = 0; occupied <= full; ++occupied)
      values[occupied] = 1.f + (float(occupied)/full)*(.25f-1.f);
    values[substrate] = float(1./(1.45*1.45));
    return values;
  }
};

} // namespace fdtdx_cuda
