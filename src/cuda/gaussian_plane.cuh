#pragma once
#include <cuda_runtime.h>
#include <cmath>

namespace fdtdx_cuda {
// Normal incidence, vacuum, propagation along -z. Time offsets in Yee steps.
struct GaussianPlane {
  float dt, center, decay, phase_step, amplitude, h_offset;
  int polarization;
};

inline GaussianPlane gaussian_plane(double dx, double wavelength, double bandwidth,
                                    double courant, int area, float h_offset, int pol) {
  constexpr double speed = 299792458.;
  const double dt = courant * dx / speed;
  const double omega = 2 * std::acos(-1.) * speed / wavelength;
  const double sigma = 1. / (omega * bandwidth);
  return {float(dt), float(6 * sigma), 1.f / float(2 * sigma * sigma),
          float(dt) * float(omega), float(courant) * (1.f / std::sqrt(float(area))),
          h_offset, pol};
}

__device__ inline float pulse(GaussianPlane g, float t) {
  float delta = t * g.dt - g.center;
  return (expf(-(delta * delta) * g.decay) * cosf(t * g.phase_step)) * g.amplitude;
}

__global__ void generate_plane(GaussianPlane g, float* e, float* h, int steps) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= steps) return;
  float ex = pulse(g, t + g.h_offset);
  float hy = pulse(g, t + 0.5f);
  for (int d = 0; d < 3; ++d) {
    e[3*t+d] = d == g.polarization ? ex : 0.f;
    h[3*t+d] = d == 1-g.polarization ? (g.polarization ? hy : -hy) : 0.f;
  }
}
} // namespace fdtdx_cuda
