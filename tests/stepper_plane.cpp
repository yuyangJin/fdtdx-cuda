#include "fdtdx_cuda/cuda_stepper.hpp"
#include <fstream>
#include <iostream>
#include <utility>

using namespace fdtdx_cuda;

int main(int argc, char** argv) {
  if (argc < 10) return 2;
  CaseData data;
  SourceData src;
  std::string error;
  if (!read_case_file(argv[1],data,&error) || !read_source_file(argv[2],src,&error)) {
    std::cerr << error << '\n';
    return 1;
  }
  const auto shape = data.shape;
  const int z = std::stoi(argv[4]);
  const double dt = std::stod(argv[5]);
  const float omega = std::stof(argv[9]);
  PhasorOptions settings;
  if (std::string(argv[6])=="pulse") settings.scaling = PhasorScaling::Pulse;
  settings.inverse = std::stoi(argv[7])!=0;
  const std::string schedule = argv[8];
  if (schedule!="all") {
    auto& sw = settings.recording.emplace();
    if (schedule=="window") {
      sw.start_time = 2*dt;
      sw.end_time = 10*dt;
      sw.interval = 2;
    } else if (schedule=="period") {
      sw.period = 2*dt;
      sw.on_for_periods = 3;
      sw.end_after_periods = 5;
      sw.interval = 3;
    } else if (schedule=="fixed") {
      sw.fixed_on_time_steps = std::vector<int>{-1,2,2,0};
      sw.is_always_off = true;
    } else if (schedule=="off") {
      sw.is_always_off = true;
    } else return 2;
  }
  std::vector<float> frequencies;
  for (int i=9; i<argc; ++i) frequencies.push_back(std::stof(argv[i]));
  CudaStepper solver(std::move(data));
  DetectorSpec spec{shape,src.steps,z};
  if (solver.initialize_plane_detector(nullptr,spec,0,omega) ||
      solver.initialize_plane_detector(nullptr,spec,dt,-1) || solver.initialized()) return 1;
  if (solver.initialize_spectrum(nullptr,spec,dt,{}) ||
      solver.initialize_spectrum(nullptr,spec,dt,{omega,-1}) ||
      solver.initialize_spectrum(nullptr,spec,dt,std::vector<float>(65536,omega))) return 1;
  const bool custom = settings.scaling == PhasorScaling::Continuous || settings.inverse || settings.recording.has_value();
  const bool ok = custom ? solver.initialize_phasor(&src,spec,dt,frequencies,settings,&error)
      : frequencies.size()==1
      ? solver.initialize_plane_detector(&src,spec,dt,omega,&error)
      : solver.initialize_spectrum(&src,spec,dt,frequencies,&error);
  if (!ok) {
    std::cerr << error << '\n';
    return 1;
  }
  FieldProbe probe{0,0,z,{shape.nx,shape.ny,1},3};
  probe.reduce_volume = true;
  std::ofstream out(argv[3],std::ios::binary);
  std::vector<float> samples, phasor;
  for (int end : {1,3,src.steps}) {
    if (!solver.run_sampled(probe,{end},samples,&error) ||
        !solver.copy_detector_phasor(phasor,&error)) {
      std::cerr << error << '\n';
      return 1;
    }
    if (phasor.size()!=4*frequencies.size()) return 1;
    out.write(reinterpret_cast<const char*>(phasor.data()),phasor.size()*sizeof(float));
  }
  out.close();
  if (!out || solver.step(src.steps)) return 1;
  if (!solver.initialize_plane_detector(nullptr,spec,dt,omega,&error) ||
      !solver.copy_detector_phasor(phasor,&error) || phasor != std::vector<float>(4,0.f)) return 1;
  return 0;
}
