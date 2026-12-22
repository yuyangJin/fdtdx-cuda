#include "fdtdx_cuda/cuda_stepper.hpp"
#include <fstream>
#include <iostream>
#include <utility>

using namespace fdtdx_cuda;

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  CaseData data;
  std::string error;
  if (!read_case_file(argv[1],data,&error)) return 2;
  FieldProbe box;
  PhasorOptions settings;
  int steps, interval, waves, pulse;
  double dt;
  if (!(std::cin >> box.x >> box.y >> box.z >> box.extent.nx >> box.extent.ny >> box.extent.nz
        >> box.components >> box.exact_interpolation >> box.reduce_volume >> steps >> interval
        >> pulse >> settings.inverse >> dt >> waves)) return 2;
  if (pulse) settings.scaling = PhasorScaling::Pulse;
  settings.recording.emplace().interval = interval;
  std::vector<float> omega(waves);
  for (float& w : omega) if (!(std::cin >> w)) return 2;
  CudaStepper solver(std::move(data));
  for (auto bad : {FieldProbe{},FieldProbe{-1,0,0,box.extent},
                   FieldProbe{0,0,0,box.extent,FieldProbe::energy}})
    if (solver.initialize_field_phasor(nullptr,bad,steps,dt,omega,settings) ||
        solver.initialized()) return 1;
  if (!solver.initialize_field_phasor(nullptr,box,steps,dt,omega,settings,&error)) {
    std::cerr << error << '\n';
    return 1;
  }
  std::ofstream out(argv[2],std::ios::binary);
  std::vector<float> values;
  for (int end : {1,3,steps}) {
    // Interleave a synchronous field probe to check scratch-buffer isolation.
    if (!solver.run(solver.current_step(),end-solver.current_step(),&error) ||
        !solver.sample_fields(box,values,&error) ||
        !solver.copy_detector_phasor(values,&error)) {
      std::cerr << error << '\n';
      return 1;
    }
    out.write(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(float));
  }
  out.close();
  return !out || solver.step(steps);
}
