#pragma once
#include "fdtd_kernels.cuh"
#include "pillar.cuh"

namespace time_block {
// One warp covers consecutive depths. A slab spans the entire periodic xy
// plane, so it needs no halo exchanges along x and y.
template<bool Electric>
__global__ void update(float* field, const float* opposite, float* psi,
                       const unsigned char* material, const float* a, const float* b,
                       const float* source, int step, pillar::Grid g,
                       int begin, int end, float c) {
  const int k = begin + blockIdx.z * blockDim.x + threadIdx.x;
  if (k >= end) return;
  const int i = blockIdx.y, j = blockIdx.x * blockDim.y + threadIdx.y;
  const int n = g.nx*g.ny*g.nz;
  const int q = (i*g.ny+j)*g.nz+k;
  const int x = Electric ? prev_periodic(i,g.nx) : next_periodic(i,g.nx);
  const int y = Electric ? prev_periodic(j,g.ny) : next_periodic(j,g.ny);
  const int qx = (x*g.ny+j)*g.nz+k, qy = (i*g.ny+y)*g.nz+k;
  const int qz = Electric ? q-1 : q+1;
  const bool ghost = Electric ? k == 0 : k == g.nz-1;
  auto diff = [](float center, float neighbor) {
    return Electric ? center-neighbor : neighbor-center;
  };
  const float u=opposite[q], v=opposite[n+q], w=opposite[2*n+q];
  const float dzv=diff(v,ghost ? 0.f : opposite[n+qz]);
  const float dzu=diff(u,ghost ? 0.f : opposite[qz]);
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
  const float scale = Electric ? c*c_inv_eps_values[material[q]] : c;
  auto advance = [&](float old, float curl, int component) {
    float value = Electric ? old + scale*curl : old - scale*curl;
    if (k == g.source_z) value += source[3*step+component];
    return value;
  };
  field[q]=advance(field[q],cx,0);
  field[n+q]=advance(field[n+q],cy,1);
  field[2*n+q]=advance(field[2*n+q],cz,2);
}
} // namespace time_block
