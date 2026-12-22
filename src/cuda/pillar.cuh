#pragma once
#include <cuda_runtime.h>
#include <cmath>

namespace pillar {
// HOLO M: one 400 nm period, centered 200 x 120 x 600 nm rectangular
// pillar. All interfaces coincide with cell edges at 5 nm resolution.
constexpr int nx = 80, ny = 80, nz = 600, thickness = 100;
constexpr int steps = 16784, source_z = 437, monitor_z = 191;
constexpr double dx = 5e-9, wavelength = 633e-9, speed = 299792458.;
constexpr double pi = 3.14159265358979323846;
constexpr double eta = 4e-7 * pi * speed, eps = 1. / (eta * speed);

__global__ void material(unsigned char* ids) {
  int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= nx*ny*nz) return;
  int x = q/(ny*nz), y = q/nz%ny, z = q%nz;
  bool inside = x >= 20 && x < 60 && y >= 28 && y < 52 && z < 360;
  // Substrate extends through the lower absorbing boundary.
  ids[q] = z < 240 ? 1 : (inside ? 2 : 0);
}

__global__ void cpml(float* a, float* b) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= nz) return;
  for (int axis = 2; axis <= 5; axis += 3) {
    bool lower = k < thickness;
    float d = lower ? thickness - 1 - k : k - (nz - thickness);
    if ((axis == 5) == lower) d -= 0.5f;
    float r = fmaxf(d, 0.f) * (1.f / thickness);
    float alpha0 = float(.01 * 2 * pi * speed / 1.55e-6 * eps);
    float alpha = alpha0 - alpha0 * r;
    if (!lower && k < nz - thickness) alpha = 0;
    float sigma0 = -4.f * logf(1.e-6f) * (1.f / float(2 * eta * thickness * dx));
    float sigma = sigma0 * powf(r, 3.f);
    float delta = expm1f(float(-.99 / sqrt(3.) * dx * eta) * (sigma + alpha));
    // Preserve expm1 before adding one. Match the compiled division only here.
    a[axis*nz+k] = sigma == 0 ? 0 : __fdividef(delta*sigma, sigma+alpha);
    b[axis*nz+k] = 1 + delta;
  }
}
} // namespace pillar
