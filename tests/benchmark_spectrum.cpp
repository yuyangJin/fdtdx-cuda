#include "fdtdx_cuda/cuda_stepper.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <utility>

using namespace fdtdx_cuda;
using Clock = std::chrono::steady_clock;

static CaseData fixture(GridShape shape) {
  CaseData data;
  data.shape = shape;
  const auto n = cell_count(shape);
  std::mt19937 rng(85);
  std::uniform_real_distribution<float> dist(-1.f,1.f);
  for (auto field : {&data.E,&data.H}) {
    field->resize(3*n);
    for (float& x : *field) x = dist(rng);
  }
  for (auto f : {&data.psi_E,&data.psi_H,&data.a}) f->resize(6*n);
  for (auto f : {&data.b,&data.invk}) f->assign(6*n,1.f);
  for (auto f : {&data.inv_eps,&data.inv_mu}) f->assign(3*n,1.f);
  for (auto f : {&data.sigma_e,&data.sigma_h}) f->resize(3*n);
  for (size_t i=0; i<3*n; ++i)
    if (i%shape.nz < size_t(shape.nz/2)) data.inv_eps[i] = .25f;
  return data;
}

int main() {
  constexpr int steps = 128;
  for (int side : {40,80,160}) {
    GridShape shape{side,side,17};
    CudaStepper solver(fixture(shape));
    DetectorSpec spec{shape,steps,7};
    const float dt = .99*400e-9/side/(299792458.*std::sqrt(3.));
    std::string error;
    auto check = [&](bool ok) { if (!ok) throw std::runtime_error(error); };
    SourceData src;
    check(generate_source({shape,steps,9},src,&error));
    for (int count : {1,5,351}) {
      std::vector<float> omega(count), output;
      for (int i=0; i<count; ++i) {
        const double nm = 615.+35.*i/std::max(1,count-1);
        omega[i] = 6.283185307179586f*float(299792458./(nm*1.e-9));
      }
      std::vector<double> wall, gpu;
      for (int trial=0; trial<=9; ++trial) {
        check(solver.initialize_spectrum(&src,spec,dt,omega,&error));
        const auto start = Clock::now();
        check(solver.run(0,steps,&error));
        check(solver.copy_detector_phasor(output,&error));
        const auto stop = Clock::now();
        const double elapsed = solver.kernel_seconds(&error);
        check(elapsed>0);
        if (output.size()!=4*omega.size()) return 1;
        for (float v : output) if (!std::isfinite(v)) return 1;
        if (trial) {
          wall.push_back(std::chrono::duration<double,std::milli>(stop-start).count());
          gpu.push_back(elapsed*1.e3);
        }
      }
      std::sort(wall.begin(),wall.end());
      std::sort(gpu.begin(),gpu.end());
      std::cout << "side=" << side << " waves=" << count << " wall_ms=" << wall[4]
                << " event_ms=" << gpu[4] << " first=" << output[0] << std::endl;
    }
  }
}
