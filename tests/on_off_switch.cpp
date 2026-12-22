#include "fdtdx_cuda/on_off_switch.hpp"
#include <iostream>

using namespace fdtdx_cuda;

int main() {
  int steps, interval, off, fixed;
  double dt;
  while (std::cin >> steps >> dt >> interval >> off >> fixed) {
    OnOffSwitch sw;
    sw.interval = interval;
    sw.is_always_off = off;
    if (fixed >= 0) {
      sw.fixed_on_time_steps.emplace(fixed);
      for (int& t : *sw.fixed_on_time_steps) if (!(std::cin >> t)) return 2;
    }
    for (auto p : {&sw.start_time,&sw.start_after_periods,&sw.end_time,
                   &sw.end_after_periods,&sw.on_for_time,&sw.on_for_periods,&sw.period}) {
      std::string value;
      if (!(std::cin >> value)) return 2;
      if (value != "-") *p = std::stod(value);
    }
    std::vector<bool> active;
    if (sw.calculate_on_list(steps,dt,active)) {
      for (bool on : active) std::cout << int(on);
    } else std::cout << "error";
    std::cout << '\n';
  }
  return !std::cin.eof();
}
