#include "fdtdx_cuda/pillar_response.hpp"
#include <iostream>
int main() {
  fdtdx_cuda::PillarPhasor a{},b{};
  fdtdx_cuda::PillarResponse r;
  if (fdtdx_cuda::pillar_response(a,b,0,r)) return 1;
  while (std::cin.read(reinterpret_cast<char*>(a.data()),sizeof(a))) {
    if (!std::cin.read(reinterpret_cast<char*>(b.data()),sizeof(b))) return 2;
    for (int pol=0; pol<2; ++pol) {
      if (!fdtdx_cuda::pillar_response(a,b,pol,r)) return 3;
      const double values[] = {r.power,r.phase,r.cross};
      std::cout.write(reinterpret_cast<const char*>(values),sizeof(values));
    }
  }
  return !std::cout;
}
