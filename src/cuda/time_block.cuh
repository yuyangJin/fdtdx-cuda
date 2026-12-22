#pragma once
#include "fdtd_kernels.cuh"
#include "pillar.cuh"

namespace time_block {
// A slab spans the entire periodic xy
// plane, so it needs no halo exchanges along x and y.
template<bool Electric, int PlaneSide = 0, bool Sample = false, bool MaterialFirst = true,
         bool HasSource = true>
__global__ void update(float* __restrict__ field, const float* __restrict__ opposite,
                       float* __restrict__ psi, const unsigned char* __restrict__ material,
                       const float* __restrict__ a, const float* __restrict__ b,
                       const float* __restrict__ source, int step, pillar::Grid g,
                       int begin, int end, float c, float* __restrict__ samples = nullptr,
                       const int* __restrict__ step_base = nullptr) {
  constexpr bool Planes = PlaneSide != 0;
  constexpr int row = Planes ? PlaneSide : 1;
  // Plane blocks exactly divide the transverse area, so all lanes share
  // a depth even after a slab shift.
  const int k = begin + (Planes ? blockIdx.z : blockIdx.z * blockDim.x + threadIdx.x);
  if (k >= end) return;
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = Planes ? p / row : blockIdx.y;
  const int j = Planes ? p % row : blockIdx.x * blockDim.y + threadIdx.y;
  const int plane = g.nx*g.ny, n = plane*g.nz;
  const int q = Planes ? k*plane+p : (i*g.ny+j)*g.nz+k;
  const int x = Electric ? prev_periodic(i,g.nx) : next_periodic(i,g.nx);
  const int y = Electric ? prev_periodic(j,g.ny) : next_periodic(j,g.ny);
  const int qx = Planes ? q+(x-i)*g.ny : (x*g.ny+j)*g.nz+k;
  const int qy = Planes ? q+y-j : (i*g.ny+y)*g.nz+k;
  const int stride = Planes ? plane : 1;
  const int qz = Electric ? q-stride : q+stride;
  const bool ghost = Electric ? k == 0 : k == g.nz-1;
  auto diff = [](float center, float neighbor) {
    return Electric ? center-neighbor : neighbor-center;
  };
  const float u=opposite[q], v=opposite[n+q], w=opposite[2*n+q];
  const float dzv=diff(v,ghost ? 0.f : opposite[n+qz]);
  const float dzu=diff(u,ghost ? 0.f : opposite[qz]);
  // During the H half-step the neighboring E planes are both read-only.
  // Use the backward transverse neighbors for the detector, not the
  // forward differences used by the magnetic curl.
  if (Sample && k == g.monitor_z) {
    static_assert(!Sample || (!Electric && Planes));
    samples[p] = detector_sample(opposite,q,i ? q-row : q+plane-row,k,g.nz,plane);
    samples[p+plane] = detector_sample(opposite+n,q,j ? q-1 : q+row-1,k,g.nz,plane);
  }
  const int idx = (Electric ? 2 : 5)*g.nz+k;
  float p1=0.f, p2=0.f;
  if (a[idx] != 0.f) {
    p1 = b[idx]*psi[n+q] + a[idx]*dzv;
    p2 = b[idx]*psi[2*n+q] + a[idx]*dzu;
    psi[n+q]=p1;
    psi[2*n+q]=p2;
  }
  const float cx=(diff(w,opposite[2*n+qy])+0.f)-(dzv+p1);
  const float cy=(dzu+p2)-(diff(w,opposite[2*n+qx])+0.f);
  const float cz=(diff(v,opposite[n+qx])+0.f)-(diff(u,opposite[qy])+0.f);
  const float eps_inv = Electric ? c_inv_eps_values[material[q]] : 1.0f;
  auto advance = [&](float old, float curl, int component) {
    float value = Electric
        ? (MaterialFirst ? old + (c*eps_inv)*curl : old + (c*curl)*eps_inv)
        : old - c*curl;
    if constexpr (HasSource) {
      if (k == g.source_z && source != nullptr) {
        const int source_step = step_base == nullptr ? step : *step_base + step;
        value += source[3*source_step+component];
      }
    }
    return value;
  };
  field[q]=advance(field[q],cx,0);
  field[n+q]=advance(field[n+q],cy,1);
  field[2*n+q]=advance(field[2*n+q],cz,2);
}
// Restore the external [component,x,y,z] order once at output.
__global__ void restore(float* out, const float* in, int plane, int nz) {
  int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q < plane*nz) out[q] = in[(q%nz)*plane + q/nz];
}
} // namespace time_block
