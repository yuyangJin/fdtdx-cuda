#include "fdtdx_cuda/cuda_stepper.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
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

static void spatial_benchmark(bool reduce) {
  constexpr int steps = 128;
  for (int side : {40,80,160}) {
    const GridShape shape{side,side,17};
    CudaStepper solver(fixture(shape));
    const double dt = .99*400e-9/side/(299792458.*std::sqrt(3.));
    FieldProbe region{0,0,7,{side,side,1}};
    region.reduce_volume = reduce;
    for (int waves : {1,5,32}) {
      std::vector<float> omega(waves), result;
      for (int i=0; i<waves; ++i)
        omega[i] = 6.283185307179586f*float(299792458./((615.+i)*1.e-9));
      std::vector<double> wall, gpu;
      for (int trial=0; trial<=9; ++trial) {
        std::string error;
        if (!solver.initialize_field_phasor(nullptr,region,steps,dt,omega,{},&error))
          throw std::runtime_error(error);
        const auto start = Clock::now();
        if (!solver.run(0,steps,&error) || !solver.copy_detector_phasor(result,&error))
          throw std::runtime_error(error);
        const auto stop = Clock::now();
        const double seconds = solver.kernel_seconds(&error);
        if (seconds<=0 || result.size()!=12*omega.size()*(reduce ? 1 : side*side))
          throw std::runtime_error("invalid spatial phasor output or timing");
        for (float v : result)
          if (!std::isfinite(v)) throw std::runtime_error("nonfinite spatial phasor");
        if (trial) {
          wall.push_back(std::chrono::duration<double,std::milli>(stop-start).count());
          gpu.push_back(seconds*1.e3);
        }
      }
      std::sort(wall.begin(),wall.end());
      std::sort(gpu.begin(),gpu.end());
      std::cout << "side=" << side << " waves=" << waves << " bytes=" << 4*result.size()
                << " wall_ms=" << wall[4] << " event_ms=" << gpu[4] << std::endl;
    }
  }
}

int main(int argc, char** argv) {
  if (argc==2 && (std::string(argv[1])=="--spatial" || std::string(argv[1])=="--average")) {
    spatial_benchmark(std::string(argv[1])=="--average");
    return 0;
  }
  const bool deep = argc==2 && std::string(argv[1])=="--deep";
  const bool continuous = argc==2 && std::string(argv[1])=="--continuous";
  const bool window = argc==2 && std::string(argv[1])=="--window";
  if (argc!=1 && !deep && !continuous && !window) return 2;
  PhasorOptions settings;
  if (window) settings.recording.emplace().interval = 4;
  constexpr int steps = 128;
  for (int side : {40,80,160}) {
    if (deep && side==160) continue;
    GridShape shape{side,side,deep ? 27*side/4 : 17};
    StepperOptions baseline;
    baseline.share_spectrum_samples = false;
    CudaStepper direct(fixture(shape),baseline), shared(fixture(shape));
    DetectorSpec spec{shape,steps,shape.nz/2-1};
    const float dt = .99*400e-9/side/(299792458.*std::sqrt(3.));
    std::string error;
    auto check = [&](bool ok) { if (!ok) throw std::runtime_error(error); };
    SourceData src;
    check(generate_source({shape,steps,shape.nz/2+1},src,&error));
    for (int count : {1,5,32,64,128,351}) {
      if ((deep || window) && count!=351) continue;
      std::vector<float> omega(count), results[2];
      for (int i=0; i<count; ++i) {
        const double nm = 615.+35.*i/std::max(1,count-1);
        omega[i] = 6.283185307179586f*float(299792458./(nm*1.e-9));
      }
      std::vector<double> wall[2], gpu[2];
      for (int trial=0; trial<=9; ++trial) {
        for (int pass=0; pass<2; ++pass) {
          const int mode = (trial+pass)%2;
          auto& solver = mode ? shared : direct;
          auto& output = results[mode];
          if (continuous || window)
            check(solver.initialize_phasor(&src,spec,dt,omega,settings,&error));
          else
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
            wall[mode].push_back(std::chrono::duration<double,std::milli>(stop-start).count());
            gpu[mode].push_back(elapsed*1.e3);
          }
        }
        if (std::memcmp(results[0].data(),results[1].data(),4*omega.size()*sizeof(float)))
          throw std::runtime_error("shared samples changed phasors");
      }
      for (auto& t : wall) std::sort(t.begin(),t.end());
      for (auto& t : gpu) std::sort(t.begin(),t.end());
      std::cout << "continuous=" << (continuous || window) << " interval=" << (window ? 4 : 1) << " side=" << side << " nz=" << shape.nz << " waves=" << count << " direct_ms=" << wall[0][4]
                << " shared_ms=" << wall[1][4] << " event_ms=" << gpu[0][4] << "/" << gpu[1][4]
                << " speedup=" << wall[0][4]/wall[1][4] << " byte_equal=1" << std::endl;
    }
  }
}
