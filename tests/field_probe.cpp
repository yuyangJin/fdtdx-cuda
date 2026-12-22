#include "fdtdx_cuda/cuda_stepper.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <utility>

using namespace fdtdx_cuda;

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  CaseData data;
  std::string error;
  auto failed = [&]() { std::cerr << error << '\n'; return 1; };
  if (!read_case_file(argv[1],data,&error)) return failed();
  const GridShape shape = data.shape;
  StepperOptions options;
  options.enable_cuda_graph = std::string(argv[3]) == "graph";
  CudaStepper solver(std::move(data),options);
  std::vector<float> values;
  FieldProbe full{0,0,0,shape};
  if (solver.sample_fields(full,values)) return 1;
  if (!solver.initialize(nullptr,nullptr,&error)) return failed();
  if (solver.sample_fields(full,values)) return 1;
  std::ofstream out(argv[2],std::ios::binary);
  FieldProbe top{0,0,shape.nz-1,{shape.nx,shape.ny,1},0x23};
  FieldProbe point{shape.nx-1,shape.ny-1,0,{1,1,1},0x1c};
  auto metrics = full;
  metrics.components = FieldProbe::energy|FieldProbe::flux_x|FieldProbe::flux_y|FieldProbe::flux_z;
  auto eager = metrics;
  eager.components = FieldProbe::energy;
  auto reverse = top;
  reverse.components = FieldProbe::flux_z;
  reverse.reverse_flux = true;
  auto mixed = point;
  mixed.components = 1|FieldProbe::energy|FieldProbe::flux_y;
  mixed.exact_interpolation = false;
  auto raw = full;
  raw.exact_interpolation = false;
  auto reduced = full;
  reduced.components = 1023;
  reduced.reduce_volume = true;
  auto surface_sum = reverse;
  surface_sum.reduce_volume = true;
  for (int end : {2,3,5}) {
    if (!solver.run(solver.current_step(),end-solver.current_step(),&error)) return failed();
    for (auto region : {top,full,point,raw,metrics,reverse,mixed,eager,reduced,surface_sum}) {
      if (!solver.sample_fields(region,values,&error)) return failed();
      out.write(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(float));
    }
    if (solver.current_step() != end) return 1;
  }
  for (auto bad : {FieldProbe{},FieldProbe{-1,0,0,shape},FieldProbe{0,0,1,shape},
                   FieldProbe{0,0,0,shape,0},FieldProbe{0,0,0,shape,1024}})
    if (solver.sample_fields(bad,values)) return 1;
  using Clock = std::chrono::steady_clock;
  auto surface = metrics;
  surface.extent = top.extent;
  surface.z = top.z;
  const auto start = Clock::now();
  for (int i=0; i<100; ++i) if (!solver.sample_fields(surface,values,&error)) return failed();
  std::cout << argv[3] << " surface_metrics_us="
            << std::chrono::duration<double,std::micro>(Clock::now()-start).count()/100 << '\n';
  surface.reduce_volume = true;
  const auto begin = Clock::now();
  for (int i=0; i<100; ++i) if (!solver.sample_fields(surface,values,&error)) return failed();
  std::cout << argv[3] << " reduced_surface_us="
            << std::chrono::duration<double,std::micro>(Clock::now()-begin).count()/100 << '\n';
  out.close();
  return !out;
}
