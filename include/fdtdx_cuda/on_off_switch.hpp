#pragma once

#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace fdtdx_cuda {

// Host-side counterpart of fdtdx OnOffSwitch. All indices are zero-based.
// Times and interval endpoints use double, independently of the FP32 fields.
struct OnOffSwitch {
  std::optional<double> start_time, start_after_periods;
  std::optional<double> end_time, end_after_periods;
  std::optional<double> on_for_time, on_for_periods, period;
  std::optional<std::vector<int>> fixed_on_time_steps;
  bool is_always_off = false;
  int interval = 1;

  bool calculate_on_list(int steps, double dt, std::vector<bool>& output,
                         std::string* error = nullptr) const {
    auto fail = [&](const char* message) {
      if (error) *error = message;
      return false;
    };
    if (steps < 0 || !(dt > 0)) return fail("invalid switch duration");
    std::vector<bool> active(steps,false);
    if (fixed_on_time_steps) {
      // Explicit indices override the window and interval. Negative
      // indices count backwards from the end, as in the original list.
      for (int i : *fixed_on_time_steps) {
        if (i < -steps || i >= steps) return fail("switch index outside simulation");
        active[i < 0 ? steps+i : i] = true;
      }
    } else if (!is_always_off && steps > 0) {
      if (!interval) return fail("switch interval cannot be zero");
      if ((start_after_periods || end_after_periods || on_for_periods) && !period)
        return fail("period-based switch requires a period");
      if ((start_time && start_after_periods) || (end_time && end_after_periods) ||
          (on_for_time && on_for_periods))
        return fail("duplicate switch time specification");

      auto seconds = [&](std::optional<double> time, std::optional<double> cycles) {
        if (cycles) time = *cycles * *period;
        return time;
      };
      auto start = seconds(start_time,start_after_periods);
      auto end = seconds(end_time,end_after_periods);
      const auto duration = seconds(on_for_time,on_for_periods);
      if (duration && start && end) return fail("overdetermined switch time window");
      if (duration) {
        if (end) start = *end - *duration;
        else end = start.value_or(0.) + *duration;
      }
      const double lo = start.value_or(0.);
      const double hi = end.value_or(std::numeric_limits<double>::infinity());
      for (int t=0; t<steps; ++t) {
        const double time = t * dt;
        active[t] = time >= lo && time <= hi && t%interval == 0;
      }
    }
    output.swap(active);
    return true;
  }
};

}  // namespace fdtdx_cuda
