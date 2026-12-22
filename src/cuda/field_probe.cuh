#pragma once
#include "fdtdx_cuda/cuda_stepper.hpp"
#include <cuda_runtime.h>
#include <cmath>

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

struct Materials {
  const float* inv_eps;
  const float* inv_mu;
  const unsigned char* ids;
};

// Match the instruction emitted for 1 / inv_material in the compiled
// upstream metric. Do not change the division mode of the field solver.
__device__ inline float reciprocal(float x) {
  float result;
  asm("rcp.approx.f32 %0, %1;" : "=f"(result) : "f"(x));
  return result;
}

__device__ inline float energy(const Fields& f, Materials m, size_t n, size_t q) {
  float electric = 0, magnetic = 0;
  #pragma unroll
  for (int i=0; i<3; ++i) {
    const float ie = m.ids ? m.inv_eps[m.ids[q]] : m.inv_eps[i*n+q];
    const float im = m.ids ? 1.f : m.inv_mu[i*n+q];
    electric += (.5f*reciprocal(ie))*(f.e[i]*f.e[i]);
    magnetic += (.5f*reciprocal(im))*(f.h[i]*f.h[i]);
  }
  return electric+magnetic;
}

template<bool Exact>
__global__ void gather(const float* e, const float* h, const float* previous,
                       GridShape shape, size_t n, FieldProbe region, float* output, size_t count,
                       Materials materials) {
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
  if (region.components & FieldProbe::energy)
    output[count*(component++)+p] = energy(f,materials,n,q);
  #pragma unroll
  for (int i=0; i<3; ++i) {
    if (region.components & (FieldProbe::flux_x<<i)) {
      const int j = (i+1)%3, k = (i+2)%3;
      const float value = f.e[j]*f.h[k]-f.e[k]*f.h[j];
      output[count*(component++)+p] = region.reverse_flux ? -value : value;
    }
  }
}

// One thread owns both parts of one complex sample. All waves observe
// the same aligned fields. Accumulation stays in chronological order.
__global__ void accumulate_phasor(const float* samples, size_t count, float2* state,
                                  const float* phase, const float* omega, int step,
                                  float weight, bool inverse) {
  const size_t p = size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if (p >= count) return;
  const unsigned wave = blockIdx.y;
  float c, s;
  if (omega) sincosf(phase[step]*omega[wave], &s, &c);
  else {
    c = phase[2*step];
    s = phase[2*step+1];
  }
  const float v = samples[p];
  const float real = (v*c)*weight, imag = (v*s)*weight;
  float2& dst = state[wave*count+p];
  dst.x = inverse ? dst.x-real : dst.x+real;
  dst.y = inverse ? dst.y-imag : dst.y+imag;
}

// Reproduce the row partition used by XLA GPU tree reductions on A100.
// Large rows are padded at the end. Prefer a power of two on equal padding.
inline unsigned row_width(size_t n) {
  constexpr unsigned limit = 16384;
  if (n <= limit) return unsigned(n);
  const unsigned start = n >= size_t(limit)*limit ? limit : unsigned(std::sqrt(double(n)));
  unsigned small = start;
  size_t best = start;
  for (unsigned i=start; i>start/2; --i) {
    const size_t pad = (i-n%i)%i;
    if (pad < best || (pad == best && !(i & (i-1)))) {
      best = pad;
      small = i;
    }
  }
  const size_t large = (n+best)/small;
  if (large > limit) return small;
  // Keep adjacent pairs together unless the wider row substantially
  // decreases the number of partial sums.
  if (!(n%2) && !(small%2))
    return large%2 && large <= 2*small ? small : unsigned(large);
  return n%2 && !(large%2) ? small : unsigned(large);
}

__device__ inline float warp_sum(float v) {
  #pragma unroll
  for (int offset=16; offset; offset/=2)
    v += __shfl_down_sync(0xffffffff,v,offset);
  return v;
}

__global__ void reduce_rows(const float* in, float* out, size_t n, unsigned width,
                            unsigned means, float scale) {
  const size_t first = size_t(blockIdx.x)*width;
  const unsigned length = n-first < width ? unsigned(n-first) : width;
  const float* row = in + blockIdx.y*n + first;
  const unsigned t = threadIdx.x;
  float v = 0;
  if (width < 32 && (width & (width-1))) {
    // Short non-power-of-two rows use a sequential loop.
    if (t) return;
    for (unsigned i=0; i<length; ++i) v += row[i];
  } else {
    const unsigned lanes = width >= 64 && !(width%2) ? 2 : 1;
    for (unsigned i=t*lanes; i<length; i+=blockDim.x*lanes) {
      v += row[i];
      if (lanes == 2 && i+1 < length) v += row[i+1];
    }
    v = warp_sum(v);
    if (blockDim.x > 32) {
      __shared__ float sums[32];
      if (!(t%32)) sums[t/32] = v;
      __syncthreads();
      if (t >= 32) return;
      v = warp_sum(t < blockDim.x/32 ? sums[t] : 0.f);
    }
  }
  if (!t) out[size_t(blockIdx.y)*gridDim.x + blockIdx.x] = blockIdx.y < means ? v*scale : v;
}
// Complex64 reductions on A100 use one point per lane per iteration.
// Apply the phase and continuous-wave normalization before the first sum.
// Subsequent passes only sum partials. Division occurs once at the root.
template<bool First>
__global__ void phasor_rows(const float* samples, const float2* partial, float2* output,
                            size_t count, unsigned width, float scale, const float* phase,
                            const float* omega, int step, float weight, bool inverse) {
  const unsigned lane = threadIdx.x;
  const unsigned wave = blockIdx.y, channel = blockIdx.z;
  const size_t row = size_t(wave)*gridDim.z+channel;
  const size_t first = size_t(blockIdx.x)*width;
  const unsigned length = count-first < width ? unsigned(count-first) : width;
  const bool serial = width < 32 && (width & (width-1));
  if (serial && lane) return;
  float c = 0, s = 0;
  if (First) {
    if (omega) sincosf(phase[step]*omega[wave], &s, &c);
    else {
      c = phase[2*step];
      s = phase[2*step+1];
    }
  }
  float2 sum = {0,0};
  for (unsigned i=lane; i<length; i+=serial ? 1 : blockDim.x) {
    if (First) {
      const float value = samples[channel*count+first+i];
      sum.x += (value*c)*weight;
      sum.y += (value*s)*weight;
    } else {
      const float2 v = partial[row*count+first+i];
      sum.x += v.x;
      sum.y += v.y;
    }
  }
  if (!serial) {
    sum = sum_complex_warp(sum);
    if (blockDim.x > 32) {
      __shared__ float2 sums[32];
      if (!(lane%32)) sums[lane/32] = sum;
      __syncthreads();
      if (lane >= 32) return;
      sum = sum_complex_warp(lane < blockDim.x/32 ? sums[lane] : make_float2(0,0));
    }
  }
  if (lane) return;
  if (gridDim.x > 1) output[row*gridDim.x+blockIdx.x] = sum;
  else {
    const float factor = inverse ? -scale : scale;
    output[row].x += sum.x*factor;
    output[row].y += sum.y*factor;
  }
}
} // namespace probe
} // namespace fdtdx_cuda
