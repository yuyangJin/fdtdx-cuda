#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include "fdtdx_cuda/pillar_geometry.hpp"

namespace pillar {
// All grids align with the vertical interfaces of the 400 nm cell.
// The source and monitor positions use nearest-even rounding at half cells.
struct Grid {
  int nx, ny, nz, thickness, steps, source_z, monitor_z;
  double dx;
};
constexpr Grid small{40,40,300,50,8392,218,96,10e-9};
constexpr Grid medium{80,80,600,100,16784,437,191,5e-9};
constexpr Grid large{160,160,1200,200,33568,874,382,2.5e-9};
constexpr double wavelength = 633e-9, speed = 299792458.;
constexpr double pi = 3.14159265358979323846;
constexpr double eta = 4e-7 * pi * speed, eps = 1. / (eta * speed);

using Rectangle = fdtdx_cuda::PillarRectangle;
using Coverage = Rectangle::Coverage<large.nx>;
__global__ void material(unsigned char* ids, Grid grid, Coverage coverage, bool planes = false) {
  int nx = grid.nx, ny = grid.ny, nz = grid.nz;
  int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= nx*ny*nz) return;
  int x = q/(ny*nz), y = q/nz%ny, z = q%nz;
  // Use the occupied sample count directly as the material table index.
  // The substrate extends through the lower absorbing boundary.
  ids[planes ? z*nx*ny + q/nz : q] = z < 2*nz/5 ? Rectangle::substrate :
           z < 3*nz/5 ? coverage.x[x]*coverage.y[y] : 0;
}

__global__ void cpml(float* a, float* b, Grid grid) {
  int nz = grid.nz, thickness = grid.thickness;
  double dx = grid.dx;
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
