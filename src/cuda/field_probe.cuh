#pragma once
#include "fdtdx_cuda/cuda_stepper.hpp"
#include <cuda_runtime.h>

namespace fdtdx_cuda {
namespace probe {
struct Fields {
  float e[3], h[3];
};

// Wrap x and y against the entire simulation, not the requested subvolume.
// Outside the high z face the padded values are zero.
template<bool Exact>
__device__ inline Fields read(const float* e, const float* h, const float* previous,
                              GridShape shape, size_t n, size_t q) {
  if (!Exact) return {{e[q], e[n+q], e[2*n+q]}, {h[q], h[n+q], h[2*n+q]}};
  const int k = q%shape.nz;
  const size_t row = shape.nz, plane = size_t(shape.ny)*row;
  const size_t xm = q < plane ? q+n-plane : q-plane;
  const size_t ym = q%plane < row ? q+plane-row : q-row;
  const size_t xy = ym < plane ? ym+n-plane : ym-plane;
  const bool inside = k+1 < shape.nz;
  auto transverse = [&](const float* v, size_t prev) {
    return (v[q]+v[prev]+(inside ? v[q+1] : 0.f)+(inside ? v[prev+1] : 0.f))*.25f;
  };
  auto avg = [&](size_t i) { return (previous[i]+h[i])*.5f; };
  auto hz = [&](size_t i) { return avg(2*n+i); };
  const float low = hz(q)+hz(xm)+hz(ym)+hz(xy);
  const float z = low+(inside ? hz(q+1) : 0.f)+(inside ? hz(xm+1) : 0.f)
                     +(inside ? hz(ym+1) : 0.f)+(inside ? hz(xy+1) : 0.f);
  return {{transverse(e,xm), transverse(e+n,ym), e[2*n+q]},
          {(avg(q)+avg(ym))*.5f, (avg(n+q)+avg(n+xm))*.5f, z*.125f}};
}

template<bool Exact>
__global__ void gather(const float* e, const float* h, const float* previous,
                       GridShape shape, size_t n, FieldProbe region, float* output, size_t count) {
  const size_t p = blockIdx.x*blockDim.x+threadIdx.x;
  if (p >= count) return;
  const size_t ij = p/region.extent.nz;
  const size_t x = region.x+ij/region.extent.ny;
  const size_t y = region.y+ij%region.extent.ny;
  const size_t z = region.z+p%region.extent.nz;
  const size_t q = (x*shape.ny+y)*shape.nz+z;
  const Fields f = read<Exact>(e,h,previous,shape,n,q);
  int component = 0;
  #pragma unroll
  for (int i=0; i<6; ++i) {
    if (region.components & (1u<<i)) output[count*(component++)+p] = i<3 ? f.e[i] : f.h[i-3];
  }
}
} // namespace probe
} // namespace fdtdx_cuda
