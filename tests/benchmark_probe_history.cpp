#include "fdtdx_cuda/cuda_stepper.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace fdtdx_cuda;
using Clock = std::chrono::steady_clock;

static void benchmark(GridShape shape, bool graph, bool driven, bool pulse = false) {
  constexpr int steps = 64;
  CaseData data;
  data.shape = shape;
  const size_t n = cell_count(shape);
  std::mt19937 rng(83);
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

  StepperOptions options;
  options.enable_cuda_graph = graph;
  CudaStepper solver(std::move(data),options);
  SourceData src;
  DetectorData det;
  std::string error;
  auto check = [&](bool ok) { if (!ok) throw std::runtime_error(error); };
  if (driven) {
    check(generate_source({shape,steps,shape.nz/2},src,&error));
    check(generate_detector({shape,steps,shape.nz/2+1},det,&error));
  }
  FieldProbe surface{0,0,shape.nz-1,{shape.nx,shape.ny,1},0x3c0};
  surface.reduce_volume = true;
  std::vector<int> ends;
  for (int end=1; end<=steps; ++end) ends.push_back(end);
  std::vector<float> history[2], phasor[2], frame;
  std::vector<double> times[2];
  for (int trial=0; trial<=9; ++trial) {
    for (int pass=0; pass<2; ++pass) {
      const int batch = (pass+trial)%2;
      if (pulse) {
        // One period over 64 steps, like generate_detector. A power-of-two
        // time unit keeps the argument of sin/cos identical in float32.
        const float dt = std::ldexp(1.f,-56);
        const float omega = (2.f*3.14159265358979323846f/steps)/dt;
        check(solver.initialize_plane_detector(&src,{shape,steps,det.monitor_z},dt,omega,&error));
      } else {
        check(solver.initialize(driven ? &src : nullptr,driven ? &det : nullptr,&error));
      }
      auto& output = history[batch];
      if (driven && (solver.run_sampled(surface,{1,steps+1},output) || solver.current_step()!=0))
        throw std::runtime_error("invalid schedule advanced solver");
      output.clear();
      const auto start = Clock::now();
      if (batch) {
        check(solver.run_sampled(surface,ends,output,&error));
      } else {
        for (int end : ends) {
          check(solver.run(end-1,1,&error));
          check(solver.sample_fields(surface,frame,&error));
          output.insert(output.end(),frame.begin(),frame.end());
        }
      }
      const double us = std::chrono::duration<double,std::micro>(Clock::now()-start).count();
      if (trial) times[batch].push_back(us);
      if (output.size()!=4*steps || solver.current_step()!=steps) throw std::runtime_error("bad size");
      for (float v : output) if (!std::isfinite(v)) throw std::runtime_error("nonfinite");
      if (driven) check(solver.copy_detector_phasor(phasor[batch],&error));
    }
    if (std::memcmp(history[0].data(),history[1].data(),4*steps*sizeof(float)) ||
        (driven && std::memcmp(phasor[0].data(),phasor[1].data(),4*sizeof(float))))
      throw std::runtime_error("history or phasor changed");
  }
  for (auto& t : times) std::sort(t.begin(),t.end());
  std::cout << shape.nx << 'x' << shape.ny << 'x' << shape.nz << " graph=" << graph
            << " driven=" << driven << " pulse=" << pulse << " steps=" << steps << " single_us=" << times[0][4]
            << " batch_us=" << times[1][4] << " speedup=" << times[0][4]/times[1][4]
            << " byte_equal=1\n";
}

int main() {
  for (auto shape : {GridShape{40,40,300},GridShape{80,80,17}}) {
    benchmark(shape,false,false);
    benchmark(shape,true,false);
    benchmark(shape,false,true);
    benchmark(shape,false,true,true);
  }
}
