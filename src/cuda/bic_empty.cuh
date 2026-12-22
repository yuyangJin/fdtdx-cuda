#pragma once
#include "bic.cuh"
#include "bic_detector.cuh"

namespace bic {
// The normally incident wave and the bare substrate are translation
// invariant in both periodic directions. Only Ex,Hy or Ey,Hx can be driven.
// One thread per z position, one block for the entire trajectory.
template<bool Y, bool Spectrum = true>
__global__ void advance_empty(pillar::Grid g, int steps, float c,
                              const float* a, const float* b,
                              const float* source_e, const float* source_h,
                              float* trace, float* line) {
  constexpr int pol = Y ? 1 : 0;
  constexpr int capacity = Spectrum ? medium.nz : pillar::medium.nz;
  __shared__ float electric[capacity+1], magnetic[capacity+1];
  const int k = threadIdx.x, nz = g.nz;
  if (k == 0) {
    electric[nz] = 0;
    magnetic[0] = 0;
  }
  float e=0, h=0, pe=0, ph=0;
  magnetic[k+1] = 0;
  const int interface_z = Spectrum ? 3*g.nx : 2*nz/5;
  const float scale = c*c_inv_eps_values[k < interface_z ? pillar::Rectangle::substrate : 0];
  const float ae=a[2*nz+k], be=b[2*nz+k], ah=a[5*nz+k], bh=b[5*nz+k];
  __syncthreads();
  for (int t=0; t<steps; ++t) {
    const float dh = h - magnetic[k];
    if (ae != 0) pe = be*pe + ae*dh;
    e += scale*(Y ? dh+pe : 0.f-(dh+pe));
    if (k == g.source_z) e += source_e[3*t+pol];
    electric[k] = e;
    __syncthreads();
    const float next = electric[k+1];
    const float de = next-e;
    if (ah != 0) ph = bh*ph + ah*de;
    h -= c*(Y ? 0.f-(de+ph) : de+ph);
    if (k == g.source_z) h += source_h[3*t+1-pol];
    magnetic[k+1] = h;
    if (k == g.monitor_z) trace[t] = (e+e+next+next)*.25f;
    __syncthreads();
  }
  line[k] = e;
  line[nz+k] = h;
  line[2*nz+k] = pe;
  line[3*nz+k] = ph;
}

__global__ void expand_empty(const float* line, int n, int nz, int pol,
                             float* e, float* h, float* pe, float* ph) {
  const int q = blockIdx.x*blockDim.x+threadIdx.x;
  if (q >= n) return;
  const int k = q%nz;
  e[pol*n+q] = line[k];
  h[(1-pol)*n+q] = line[nz+k];
  pe[(1+pol)*n+q] = line[2*nz+k];
  ph[(2-pol)*n+q] = line[3*nz+k];
}

// Preserve the upstream spatial reduction tree, including the repeated
// rounded additions in each lane. S uses 2 warps of 13 and 2 of 12 samples.
// M uses 5 warps of 16 and 8 of 15. Every lane in one warp is identical.
template<bool Small>
__device__ inline float uniform_mean(float v) {
  float sum = 0;
  #pragma unroll
  for (int i=0; i<(Small ? 12 : 15); ++i) sum += v;
  float lo = sum, hi = sum+v;
  #pragma unroll
  for (int i=0; i<5; ++i) {
    lo += lo;
    hi += hi;
  }
  const float pair = hi+lo;
  if (Small) return (pair+pair)*(1.f/1600);
  // After shuffle offsets 16 and 8, lanes 0..7 hold five pairs and
  // three low sums. Apply offsets 4, 2 and 1 without reassociation.
  const float mixed = pair+lo;
  return (((pair+pair)+mixed)+(mixed+mixed))*(1.f/6400);
}

template<bool Small>
__global__ void empty_phases(const float* trace, const float* times, const float* omega,
                             float2* samples, int count) {
  const int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= count*waves) return;
  int t = i/waves;
  float pc,ps;
  sincosf(times[t]*omega[i%waves],&ps,&pc);
  samples[i] = make_float2(uniform_mean<Small>(trace[t]*pc),
                           uniform_mean<Small>(trace[t]*ps));
}

__global__ void accumulate_empty(const float2* samples, float* output, int count, int pol) {
  const int w = blockIdx.x*blockDim.x+threadIdx.x;
  if (w >= waves) return;
  const int q = 4*w + 2*pol;
  float re=output[q], im=output[q+1];
  for (int t=0; t<count; ++t) {
    const float2 v = samples[t*waves+w];
    re += v.x;
    im += v.y;
  }
  output[q] = re;
  output[q+1] = im;
}

// Single wavelength. Preserve spatial rounding before the chronological sum.
template<bool Small>
__global__ void empty_pillar_phasor(const float* trace, const float* phase,
                                     float* output, int steps, int pol) {
  const int i = threadIdx.x;
  float acc = 0;
  for (int t=0; t<steps; ++t)
    acc += uniform_mean<Small>(trace[t]*phase[2*t+i]);
  output[2*pol+i] = acc;
}
} // namespace bic
