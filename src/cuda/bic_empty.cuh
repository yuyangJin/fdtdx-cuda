#pragma once
#include "bic.cuh"
#include "bic_detector.cuh"

namespace bic {
// The normally incident wave and the bare substrate are translation
// invariant in both periodic directions. Only Ex,Hy or Ey,Hx can be driven.
// One block spans the trajectory. L assigns two depths per thread.
template<bool Y, bool Spectrum = true, int Positions = 1>
__global__ void advance_empty(pillar::Grid g, int steps, float c,
                              const float* a, const float* b,
                              const float* source_e, const float* source_h,
                              float* trace, float* line) {
  constexpr int pol = Y ? 1 : 0;
  constexpr int capacity = Spectrum ? medium.nz : pillar::medium.nz*Positions;
  __shared__ float electric[capacity+1], magnetic[capacity+1];
  const int nz = g.nz;
  if (threadIdx.x == 0) {
    electric[nz] = 0;
    magnetic[0] = 0;
  }
  const int interface_z = Spectrum ? 3*g.nx : 2*nz/5;
  struct Cell {
    float e,h,pe,ph,scale,ae,be,ah,bh;
  };
  Cell cells[Positions]{};
  #pragma unroll
  for (int i=0; i<Positions; ++i) {
    const int k = threadIdx.x + i*blockDim.x;
    magnetic[k+1] = 0;
    Cell& v = cells[i];
    v.scale = c*c_inv_eps_values[k < interface_z ? pillar::Rectangle::substrate : 0];
    v.ae=a[2*nz+k]; v.be=b[2*nz+k]; v.ah=a[5*nz+k]; v.bh=b[5*nz+k];
  }
  __syncthreads();
  for (int t=0; t<steps; ++t) {
    #pragma unroll
    for (int i=0; i<Positions; ++i) {
      const int k = threadIdx.x + i*blockDim.x;
      Cell& v = cells[i];
      const float dh = v.h - magnetic[k];
      if (v.ae != 0) v.pe = v.be*v.pe + v.ae*dh;
      v.e += v.scale*(Y ? dh+v.pe : 0.f-(dh+v.pe));
      if (k == g.source_z) v.e += source_e[3*t+pol];
      electric[k] = v.e;
    }
    // Finish both halves before the magnetic stencil crosses 599/600.
    __syncthreads();
    #pragma unroll
    for (int i=0; i<Positions; ++i) {
      const int k = threadIdx.x + i*blockDim.x;
      Cell& v = cells[i];
      const float next = electric[k+1];
      const float de = next-v.e;
      if (v.ah != 0) v.ph = v.bh*v.ph + v.ah*de;
      v.h -= c*(Y ? 0.f-(de+v.ph) : de+v.ph);
      if (k == g.source_z) v.h += source_h[3*t+1-pol];
      magnetic[k+1] = v.h;
      if (k == g.monitor_z) trace[t] = (v.e+v.e+next+next)*.25f;
    }
    __syncthreads();
  }
  #pragma unroll
  for (int i=0; i<Positions; ++i) {
    const int k = threadIdx.x + i*blockDim.x;
    line[k] = cells[i].e;
    line[nz+k] = cells[i].h;
    line[2*nz+k] = cells[i].pe;
    line[3*nz+k] = cells[i].ph;
  }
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

// Each L warp covers 200 samples, each XL warp 400. Lanes 0..7
// (XL 0..15) have one extra input. Reproduce the same rounded sums
// as the spatial detector even though every transverse value is equal.
template<bool XL>
__device__ inline float large_uniform_mean(float value) {
  float low = 0;
  #pragma unroll
  for (int i=0; i<(XL ? 12 : 6); ++i) low += value;
  float group = (low+value)+low;  // shuffle distance 16
  if (!XL) group += low+low;      // L distance 8
  #pragma unroll
  for (int i=0; i<(XL ? 4 : 3); ++i) group += group;
  float total = 0;
  #pragma unroll
  for (int i=0; i<(XL ? 8 : 4); ++i) total += group;
  #pragma unroll
  for (int i=0; i<5; ++i) total += total;
  return total*(1.f/(XL ? 102400 : 25600));
}

// Single wavelength. Preserve spatial rounding before the chronological sum.
template<bool Small, bool LargePlane = false>
__global__ void empty_pillar_phasor(const float* trace, const float* phase,
                                     float* output, int steps, int pol) {
  const int i = threadIdx.x;
  float acc = 0;
  for (int t=0; t<steps; ++t) {
    const float value = trace[t]*phase[2*t+i];
    acc += LargePlane ? large_uniform_mean<Small>(value) : uniform_mean<Small>(value);
  }
  output[2*pol+i] = acc;
}
} // namespace bic
