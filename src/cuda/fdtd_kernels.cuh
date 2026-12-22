#pragma once
#include <cuda_runtime.h>
#include "fdtdx_cuda/case_io.hpp"
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>
#include <iomanip>
#include <sstream>

using Header = fdtdx_cuda::GridShape;
#define CUDA_OK(x) do { auto e=(x); if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); return 2;} } while(0)

// The z-profile path is enabled only for cases proven to be separable in x/y.
// 2 * 6 * 1024 float32 values fit within the device constant-memory limit.
constexpr int MAX_PROFILE_Z = 1024;
__constant__ float c_a_profile[6 * MAX_PROFILE_Z];
__constant__ float c_b_profile[6 * MAX_PROFILE_Z];
__constant__ float c_inv_eps_values[256];

__device__ __forceinline__ int idx3(int i, int j, int k, int nx, int ny, int nz) {
  return (i * ny + j) * nz + k;
}

__device__ __forceinline__ int prev_periodic(int x, int n) { return x == 0 ? n - 1 : x - 1; }
__device__ __forceinline__ int next_periodic(int x, int n) { return x + 1 == n ? 0 : x + 1; }

// A CLI run can share constants. Library objects can coexist on one GPU,
// including while their captured graphs are replayed.
enum class ProfileStorage { Constant, GlobalCPML, PerInstance };

template <bool UseZProfile, ProfileStorage Storage>
__device__ __forceinline__ float read_a_profile(const float* a, int component, int q, int k, int n, int nz) {
  if constexpr (UseZProfile) {
    if (component == 0 || component == 1 || component == 3 || component == 4) return 0.0f;
    if constexpr (Storage != ProfileStorage::Constant) return a[component * nz + k];
    return c_a_profile[component * nz + k];
  }
  return a[component * n + q];
}

template <bool UseZProfile, ProfileStorage Storage>
__device__ __forceinline__ float read_b_profile(const float* b, int component, int q, int k, int n, int nz) {
  if constexpr (UseZProfile) {
    if (component == 0 || component == 1 || component == 3 || component == 4) return 1.0f;
    if constexpr (Storage != ProfileStorage::Constant) return b[component * nz + k];
    return c_b_profile[component * nz + k];
  }
  return b[component * n + q];
}

template <bool UseZProfile>
__device__ __forceinline__ float read_ik_profile(const float* ik, int component, int q, int k, int n, int nz) {
  if constexpr (UseZProfile) return 1.0f;
  return ik[component * n + q];
}

template <bool UseZProfile>
__device__ __forceinline__ float read_sigma_e_profile(const float* sigma_e, int q) {
  if constexpr (UseZProfile) return 0.0f;
  return sigma_e[q];
}

template <bool UseZProfile>
__device__ __forceinline__ float read_sigma_h_profile(const float* sigma_h, int q) {
  if constexpr (UseZProfile) return 0.0f;
  return sigma_h[q];
}

template <bool UseZProfile>
__device__ __forceinline__ float read_inv_mu_profile(const float* inv_mu, int q) {
  if constexpr (UseZProfile) return 1.0f;
  return inv_mu[q];
}

template <bool UseZProfile, ProfileStorage Storage>
__device__ __forceinline__ float read_inv_eps_profile(const float* inv_eps, const unsigned char* material_id,
                                                      int component, int q, int n) {
  if constexpr (UseZProfile && Storage == ProfileStorage::PerInstance) return inv_eps[material_id[q]];
  if constexpr (UseZProfile) return c_inv_eps_values[material_id[q]];
  return inv_eps[component * n + q];
}

template <bool UseZProfile, ProfileStorage Storage>
__device__ __forceinline__ float read_cached_inv_eps(const float* inv_eps,
                                                      const unsigned char* material_id,
                                                      int component, int q, int n,
                                                      float cached) {
  if constexpr (UseZProfile && Storage == ProfileStorage::PerInstance) return cached;
  return read_inv_eps_profile<UseZProfile, Storage>(inv_eps, material_id, component, q, n);
}

template <bool UseZProfile, bool SparsePsi = false, bool InPlace = false,
          ProfileStorage Storage = ProfileStorage::Constant, bool WarpZNeighbors = false>
__global__ void update_e_kernel(const float* __restrict__ H, const float* __restrict__ psi_in, const float* __restrict__ b,
                                const float* __restrict__ a, const float* __restrict__ invk, const float* __restrict__ E_in,
                                const float* __restrict__ inv_eps, const unsigned char* __restrict__ material_id,
                                const float* __restrict__ sigma_e,
                                float* __restrict__ E_out, float* __restrict__ psi_out,
                                const float* __restrict__ src, int src_z, int plane, int time_step,
                                int nx, int ny, int nz, float c, float eta0, bool material_first = false) {
  // Neighbor reads use the opposite field. Each thread owns its local field and psi.
  const float* E = InPlace ? E_out : E_in;
  const float* psi = InPlace ? psi_out : psi_in;
  int q = blockIdx.x * blockDim.x + threadIdx.x;
  int n = nx * ny * nz;
  int lane = threadIdx.x, stride = blockDim.x;
  float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
  if (q < n) { h0 = H[q]; h1 = H[n + q]; h2 = H[2*n + q]; }
  extern __shared__ float tile[];
  if constexpr (!WarpZNeighbors) {
    if (q < n) { tile[lane] = h0; tile[stride + lane] = h1; tile[2*stride + lane] = h2; }
    __syncthreads();
  }
  if (q >= n) return;
  int k = q % nz, t = q / nz, j = t % ny, i = t / ny;
  int im = prev_periodic(i, nx), jm = prev_periodic(j, ny);
  int qm_i = idx3(im, j, k, nx, ny, nz), qm_j = idx3(i, jm, k, nx, ny, nz);
  int qm_k = k == 0 ? -1 : q - 1;
  int N = n;
  float prev0, prev1;
  if constexpr (WarpZNeighbors) {
    const unsigned mask = __activemask();
    // Every active lane must execute the shuffle with the same mask.  The
    // result is selected only for z-neighbors that stay inside this warp.
    const float shuffled0 = __shfl_up_sync(mask, h0, 1);
    const float shuffled1 = __shfl_up_sync(mask, h1, 1);
    const bool local = qm_k >= 0 && (lane & 31) != 0;
    prev0 = qm_k < 0 ? 0.0f : (local ? shuffled0 : H[qm_k]);
    prev1 = qm_k < 0 ? 0.0f : (local ? shuffled1 : H[N + qm_k]);
  } else {
    prev0 = qm_k < 0 ? 0.0f : (lane > 0 ? tile[lane-1] : H[qm_k]);
    prev1 = qm_k < 0 ? 0.0f : (lane > 0 ? tile[stride + lane-1] : H[N + qm_k]);
  }
  float dyHz = h2 - H[2*N + qm_j];
  float dzHy = h1 - prev1;
  float dzHx = h0 - prev0;
  float dxHz = h2 - H[2*N + qm_i];
  float dxHy = h1 - H[N + qm_i];
  float dyHx = h0 - H[qm_j];
  float p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0;
  if constexpr (SparsePsi) {
    // With zero initial memory, only the two z differences can drive psi.
    // Both ping-pong buffers are cleared before the first launch.
    const float az = Storage != ProfileStorage::Constant ? a[2 * nz + k] : c_a_profile[2 * nz + k];
    if (az != 0.0f) {
      const float bz = Storage != ProfileStorage::Constant ? b[2 * nz + k] : c_b_profile[2 * nz + k];
      p1 = bz * psi[N + q] + az * dzHy;
      p2 = bz * psi[2*N + q] + az * dzHx;
      psi_out[N + q] = p1;
      psi_out[2*N + q] = p2;
    }
  } else {
    p0 = read_b_profile<UseZProfile, Storage>(b, 1, q, k, n, nz) * psi[q] + read_a_profile<UseZProfile, Storage>(a, 1, q, k, n, nz) * dyHz;
    p1 = read_b_profile<UseZProfile, Storage>(b, 2, q, k, n, nz) * psi[N + q] + read_a_profile<UseZProfile, Storage>(a, 2, q, k, n, nz) * dzHy;
    p2 = read_b_profile<UseZProfile, Storage>(b, 2, q, k, n, nz) * psi[2*N + q] + read_a_profile<UseZProfile, Storage>(a, 2, q, k, n, nz) * dzHx;
    p3 = read_b_profile<UseZProfile, Storage>(b, 0, q, k, n, nz) * psi[3*N + q] + read_a_profile<UseZProfile, Storage>(a, 0, q, k, n, nz) * dxHz;
    p4 = read_b_profile<UseZProfile, Storage>(b, 0, q, k, n, nz) * psi[4*N + q] + read_a_profile<UseZProfile, Storage>(a, 0, q, k, n, nz) * dxHy;
    p5 = read_b_profile<UseZProfile, Storage>(b, 1, q, k, n, nz) * psi[5*N + q] + read_a_profile<UseZProfile, Storage>(a, 1, q, k, n, nz) * dyHx;
    psi_out[q]=p0; psi_out[N+q]=p1; psi_out[2*N+q]=p2;
    psi_out[3*N+q]=p3; psi_out[4*N+q]=p4; psi_out[5*N+q]=p5;
  }
  float cx = (read_ik_profile<UseZProfile>(invk, 1, q, k, n, nz)*dyHz + p0) - (read_ik_profile<UseZProfile>(invk, 2, q, k, n, nz)*dzHy + p1);
  float cy = (read_ik_profile<UseZProfile>(invk, 2, q, k, n, nz)*dzHx + p2) - (read_ik_profile<UseZProfile>(invk, 0, q, k, n, nz)*dxHz + p3);
  float cz = (read_ik_profile<UseZProfile>(invk, 0, q, k, n, nz)*dxHy + p4) - (read_ik_profile<UseZProfile>(invk, 1, q, k, n, nz)*dyHx + p5);
  // The compiled upstream M update rounds c*inv_eps before applying curl.
  // Keep the eager product order for existing inputs unless explicitly selected.
  auto increment = [=](float curl, float eps_inv) {
    return material_first ? (c * eps_inv) * curl : (c * curl) * eps_inv;
  };
  float cached_ie = 0.0f;
  if constexpr (UseZProfile && Storage == ProfileStorage::PerInstance) {
    // configure_profile() has proved that all three E directions share this
    // isotropic material value at q. Read the compact material table once.
    cached_ie = inv_eps[material_id[q]];
  }
  float se = read_sigma_e_profile<UseZProfile>(sigma_e, q),
        ie = read_cached_inv_eps<UseZProfile, Storage>(inv_eps, material_id, 0, q, n, cached_ie);
  float f0 = 1.0f - c * se * eta0 * ie / 2.0f;
  float ev = f0 * E[q] + increment(cx, ie); if (se != 0.0f) ev = ev / (1.0f + c * se * eta0 * ie / 2.0f);
  E_out[q] = ev; if (src != nullptr && k == src_z) E_out[q] += src[(time_step*3+0)*plane + (plane == 1 ? 0 : i*ny+j)];
  se = read_sigma_e_profile<UseZProfile>(sigma_e, N+q); ie = read_cached_inv_eps<UseZProfile, Storage>(inv_eps, material_id, 1, q, n, cached_ie);
  f0 = 1.0f - c * se * eta0 * ie / 2.0f;
  ev = f0 * E[N+q] + increment(cy, ie); if (se != 0.0f) ev = ev / (1.0f + c * se * eta0 * ie / 2.0f);
  E_out[N+q] = ev; if (src != nullptr && k == src_z) E_out[N+q] += src[(time_step*3+1)*plane + (plane == 1 ? 0 : i*ny+j)];
  se = read_sigma_e_profile<UseZProfile>(sigma_e, 2*N+q); ie = read_cached_inv_eps<UseZProfile, Storage>(inv_eps, material_id, 2, q, n, cached_ie);
  f0 = 1.0f - c * se * eta0 * ie / 2.0f;
  ev = f0 * E[2*N+q] + increment(cz, ie); if (se != 0.0f) ev = ev / (1.0f + c * se * eta0 * ie / 2.0f);
  E_out[2*N+q] = ev; if (src != nullptr && k == src_z) E_out[2*N+q] += src[(time_step*3+2)*plane + (plane == 1 ? 0 : i*ny+j)];
}

template <bool UseZProfile, bool SparsePsi = false, bool InPlace = false,
          ProfileStorage Storage = ProfileStorage::Constant, bool WarpZNeighbors = false>
__global__ void update_h_kernel(const float* __restrict__ E, const float* __restrict__ psi_in, const float* __restrict__ b,
                                const float* __restrict__ a, const float* __restrict__ invk, const float* __restrict__ H_in,
                                const float* __restrict__ inv_mu, const float* __restrict__ sigma_h,
                                float* __restrict__ H_out, float* __restrict__ psi_out,
                                const float* __restrict__ src, int src_z, int plane, int time_step,
                                int nx, int ny, int nz, float c, float eta0) {
  // Neighbor reads use the opposite field. Each thread owns its local field and psi.
  const float* H = InPlace ? H_out : H_in;
  const float* psi = InPlace ? psi_out : psi_in;
  int q = blockIdx.x * blockDim.x + threadIdx.x;
  int n = nx * ny * nz;
  int lane = threadIdx.x, stride = blockDim.x;
  float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f;
  if (q < n) { e0 = E[q]; e1 = E[n + q]; e2 = E[2*n + q]; }
  extern __shared__ float tile[];
  if constexpr (!WarpZNeighbors) {
    if (q < n) { tile[lane] = e0; tile[stride + lane] = e1; tile[2*stride + lane] = e2; }
    __syncthreads();
  }
  if (q >= n) return;
  int k = q % nz, t = q / nz, j = t % ny, i = t / ny;
  int ip = next_periodic(i, nx), jp = next_periodic(j, ny);
  int qp_i = idx3(ip, j, k, nx, ny, nz), qp_j = idx3(i, jp, k, nx, ny, nz);
  int qp_k = k + 1 == nz ? -1 : q + 1;
  int N = n;
  int Ex = q, Ey = N + q, Ez = 2 * N + q;
  float next0, next1;
  if constexpr (WarpZNeighbors) {
    const unsigned mask = __activemask();
    // See the E update above.  Keep the shuffle converged and select its
    // value only where q+1 is the next lane in the same warp.
    const float shuffled0 = __shfl_down_sync(mask, e0, 1);
    const float shuffled1 = __shfl_down_sync(mask, e1, 1);
    const bool local = qp_k >= 0 && (lane & 31) != 31 && lane + 1 < stride && q + 1 < n;
    next0 = qp_k < 0 ? 0.0f : (local ? shuffled0 : E[qp_k]);
    next1 = qp_k < 0 ? 0.0f : (local ? shuffled1 : E[N + qp_k]);
  } else {
    next0 = qp_k < 0 ? 0.0f : (lane + 1 < stride ? tile[lane+1] : E[qp_k]);
    next1 = qp_k < 0 ? 0.0f : (lane + 1 < stride ? tile[stride + lane+1] : E[N + qp_k]);
  }
  float dyEz = E[Ez + (qp_j-q)] - e2;
  float dzEy = next1 - e1;
  float dzEx = next0 - e0;
  float dxEz = E[Ez + (qp_i-q)] - e2;
  float dxEy = E[Ey + (qp_i-q)] - e1;
  float dyEx = E[Ex + (qp_j-q)] - e0;
  float p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0;
  if constexpr (SparsePsi) {
    // With zero initial memory, only the two z differences can drive psi.
    // Both ping-pong buffers are cleared before the first launch.
    const float az = Storage != ProfileStorage::Constant ? a[5 * nz + k] : c_a_profile[5 * nz + k];
    if (az != 0.0f) {
      const float bz = Storage != ProfileStorage::Constant ? b[5 * nz + k] : c_b_profile[5 * nz + k];
      p1 = bz * psi[N + q] + az * dzEy;
      p2 = bz * psi[2*N + q] + az * dzEx;
      psi_out[N + q] = p1;
      psi_out[2*N + q] = p2;
    }
  } else {
    p0 = read_b_profile<UseZProfile, Storage>(b, 4, q, k, n, nz) * psi[q] + read_a_profile<UseZProfile, Storage>(a, 4, q, k, n, nz) * dyEz;
    p1 = read_b_profile<UseZProfile, Storage>(b, 5, q, k, n, nz) * psi[N+q] + read_a_profile<UseZProfile, Storage>(a, 5, q, k, n, nz) * dzEy;
    p2 = read_b_profile<UseZProfile, Storage>(b, 5, q, k, n, nz) * psi[2*N+q] + read_a_profile<UseZProfile, Storage>(a, 5, q, k, n, nz) * dzEx;
    p3 = read_b_profile<UseZProfile, Storage>(b, 3, q, k, n, nz) * psi[3*N+q] + read_a_profile<UseZProfile, Storage>(a, 3, q, k, n, nz) * dxEz;
    p4 = read_b_profile<UseZProfile, Storage>(b, 3, q, k, n, nz) * psi[4*N+q] + read_a_profile<UseZProfile, Storage>(a, 3, q, k, n, nz) * dxEy;
    p5 = read_b_profile<UseZProfile, Storage>(b, 4, q, k, n, nz) * psi[5*N+q] + read_a_profile<UseZProfile, Storage>(a, 4, q, k, n, nz) * dyEx;
    psi_out[q]=p0; psi_out[N+q]=p1; psi_out[2*N+q]=p2;
    psi_out[3*N+q]=p3; psi_out[4*N+q]=p4; psi_out[5*N+q]=p5;
  }
  float cx = (read_ik_profile<UseZProfile>(invk, 1, q, k, n, nz)*dyEz + p0) - (read_ik_profile<UseZProfile>(invk, 2, q, k, n, nz)*dzEy + p1);
  float cy = (read_ik_profile<UseZProfile>(invk, 2, q, k, n, nz)*dzEx + p2) - (read_ik_profile<UseZProfile>(invk, 0, q, k, n, nz)*dxEz + p3);
  float cz = (read_ik_profile<UseZProfile>(invk, 0, q, k, n, nz)*dxEy + p4) - (read_ik_profile<UseZProfile>(invk, 1, q, k, n, nz)*dyEx + p5);
  float sh = read_sigma_h_profile<UseZProfile>(sigma_h, q), im = read_inv_mu_profile<UseZProfile>(inv_mu, q);
  float f0 = 1.0f - c * sh / eta0 * im / 2.0f;
  float hv = f0 * H[q] - c * cx * im; if (sh != 0.0f) hv = hv / (1.0f + c * sh / eta0 * im / 2.0f);
  H_out[q] = hv; if (src != nullptr && k == src_z) H_out[q] += src[(time_step*3+0)*plane + (plane == 1 ? 0 : i*ny+j)];
  sh = read_sigma_h_profile<UseZProfile>(sigma_h, N+q); im = read_inv_mu_profile<UseZProfile>(inv_mu, N+q);
  f0 = 1.0f - c * sh / eta0 * im / 2.0f;
  hv = f0 * H[N+q] - c * cy * im; if (sh != 0.0f) hv = hv / (1.0f + c * sh / eta0 * im / 2.0f);
  H_out[N+q] = hv; if (src != nullptr && k == src_z) H_out[N+q] += src[(time_step*3+1)*plane + (plane == 1 ? 0 : i*ny+j)];
  sh = read_sigma_h_profile<UseZProfile>(sigma_h, 2*N+q); im = read_inv_mu_profile<UseZProfile>(inv_mu, 2*N+q);
  f0 = 1.0f - c * sh / eta0 * im / 2.0f;
  hv = f0 * H[2*N+q] - c * cz * im; if (sh != 0.0f) hv = hv / (1.0f + c * sh / eta0 * im / 2.0f);
  H_out[2*N+q] = hv; if (src != nullptr && k == src_z) H_out[2*N+q] += src[(time_step*3+2)*plane + (plane == 1 ? 0 : i*ny+j)];
}

// Lossless specialization used by the report benchmark. It keeps exactly the
// same curl and CPML expressions while removing sigma and inv_mu traffic.
__global__ void update_e_lossless_kernel(const float* H, const float* psi, const float* b,
                                         const float* a, const float* invk, const float* E,
                                         const float* inv_eps, float* E_out, float* psi_out,
                                         const float* src, int src_z, int plane, int time_step,
                                         int nx, int ny, int nz, int pml, int zero_interior_psi, float c) {
  int q = blockIdx.x * blockDim.x + threadIdx.x, n = nx * ny * nz;
  if (q >= n) return;
  int k=q%nz, t=q/nz, j=t%ny, i=t/ny, im=prev_periodic(i,nx), jm=prev_periodic(j,ny);
  int qi=idx3(im,j,k,nx,ny,nz), qj=idx3(i,jm,k,nx,ny,nz), qk=k==0?-1:q-1, N=n;
  float dy=H[2*N+q]-H[2*N+qj], dzy=H[N+q];
  float dzx=H[q], dxz=H[2*N+q]-H[2*N+qi];
  if (qk >= 0) { dzy -= H[N+qk]; dzx -= H[qk]; }
  float dxy=H[N+q]-H[N+qi], dyx=H[q]-H[qj];
  bool interior = pml >= 0 && k >= pml && k < nz-pml;
  float p0=interior?(zero_interior_psi?0.0f:psi[q]):b[N+q]*psi[q]+a[N+q]*dy, p1=interior?(zero_interior_psi?0.0f:psi[N+q]):b[2*N+q]*psi[N+q]+a[2*N+q]*dzy;
  float p2=interior?(zero_interior_psi?0.0f:psi[2*N+q]):b[2*N+q]*psi[2*N+q]+a[2*N+q]*dzx, p3=interior?(zero_interior_psi?0.0f:psi[3*N+q]):b[q]*psi[3*N+q]+a[q]*dxz;
  float p4=interior?(zero_interior_psi?0.0f:psi[4*N+q]):b[q]*psi[4*N+q]+a[q]*dxy, p5=interior?(zero_interior_psi?0.0f:psi[5*N+q]):b[N+q]*psi[5*N+q]+a[N+q]*dyx;
  psi_out[q]=p0; psi_out[N+q]=p1; psi_out[2*N+q]=p2; psi_out[3*N+q]=p3; psi_out[4*N+q]=p4; psi_out[5*N+q]=p5;
  float cx=interior?(dy+p0)-(dzy+p1):(invk[N+q]*dy+p0)-(invk[2*N+q]*dzy+p1);
  float cy=interior?(dzx+p2)-(dxz+p3):(invk[2*N+q]*dzx+p2)-(invk[q]*dxz+p3);
  float cz=interior?(dxy+p4)-(dyx+p5):(invk[q]*dxy+p4)-(invk[N+q]*dyx+p5), ie=inv_eps[q];
  E_out[q]=E[q]+c*cx*ie; E_out[N+q]=E[N+q]+c*cy*ie; E_out[2*N+q]=E[2*N+q]+c*cz*ie;
  if (src != nullptr && k == src_z) {
    E_out[q]+=src[(time_step*3+0)*plane+(plane == 1 ? 0 : i*ny+j)]; E_out[N+q]+=src[(time_step*3+1)*plane+(plane == 1 ? 0 : i*ny+j)]; E_out[2*N+q]+=src[(time_step*3+2)*plane+(plane == 1 ? 0 : i*ny+j)];
  }
}

__global__ void update_h_lossless_kernel(const float* E, const float* psi, const float* b,
                                         const float* a, const float* invk, const float* H,
                                         float* H_out, float* psi_out, const float* src,
                                         int src_z, int plane, int time_step,
                                         int nx, int ny, int nz, int pml, int zero_interior_psi, float c) {
  int q=blockIdx.x*blockDim.x+threadIdx.x,n=nx*ny*nz;
  if(q>=n)return;
  int k=q%nz,t=q/nz,j=t%ny,i=t/ny,ip=next_periodic(i,nx),jp=next_periodic(j,ny);
  int qi=idx3(ip,j,k,nx,ny,nz),qj=idx3(i,jp,k,nx,ny,nz),qk=k+1==nz?-1:q+1,N=n;
  float dy=E[2*N+q+(qj-q)]-E[2*N+q], dzy=(qk<0?0.0f:E[N+q+(qk-q)])-E[N+q];
  float dzx=(qk<0?0.0f:E[q+(qk-q)])-E[q], dxz=E[2*N+q+(qi-q)]-E[2*N+q];
  float dxy=E[N+q+(qi-q)]-E[N+q], dyx=E[q+(qj-q)]-E[q];
  bool interior = pml >= 0 && k >= pml && k < nz-pml;
  float p0=interior?(zero_interior_psi?0.0f:psi[q]):b[4*N+q]*psi[q]+a[4*N+q]*dy,p1=interior?(zero_interior_psi?0.0f:psi[N+q]):b[5*N+q]*psi[N+q]+a[5*N+q]*dzy;
  float p2=interior?(zero_interior_psi?0.0f:psi[2*N+q]):b[5*N+q]*psi[2*N+q]+a[5*N+q]*dzx,p3=interior?(zero_interior_psi?0.0f:psi[3*N+q]):b[3*N+q]*psi[3*N+q]+a[3*N+q]*dxz;
  float p4=interior?(zero_interior_psi?0.0f:psi[4*N+q]):b[3*N+q]*psi[4*N+q]+a[3*N+q]*dxy,p5=interior?(zero_interior_psi?0.0f:psi[5*N+q]):b[4*N+q]*psi[5*N+q]+a[4*N+q]*dyx;
  psi_out[q]=p0;psi_out[N+q]=p1;psi_out[2*N+q]=p2;psi_out[3*N+q]=p3;psi_out[4*N+q]=p4;psi_out[5*N+q]=p5;
  float cx=interior?(dy+p0)-(dzy+p1):(invk[N+q]*dy+p0)-(invk[2*N+q]*dzy+p1);
  float cy=interior?(dzx+p2)-(dxz+p3):(invk[2*N+q]*dzx+p2)-(invk[q]*dxz+p3);
  float cz=interior?(dxy+p4)-(dyx+p5):(invk[q]*dxy+p4)-(invk[N+q]*dyx+p5);
  H_out[q]=H[q]-c*cx;H_out[N+q]=H[N+q]-c*cy;H_out[2*N+q]=H[2*N+q]-c*cz;
  if(src!=nullptr&&k==src_z){H_out[q]+=src[(time_step*3+0)*plane+(plane == 1 ? 0 : i*ny+j)];H_out[N+q]+=src[(time_step*3+1)*plane+(plane == 1 ? 0 : i*ny+j)];H_out[2*N+q]+=src[(time_step*3+2)*plane+(plane == 1 ? 0 : i*ny+j)];}
}

// Yee interpolation onto Ez. x/y wrap, while z has a zero ghost plane.
__device__ __forceinline__ float detector_sample(const float* field, int q, int prev,
                                                  int k, int nz, int stride = 1) {
  const bool inside = k + 1 < nz;
  return (field[q] + field[prev] + (inside ? field[q+stride] : 0.0f)
          + (inside ? field[prev+stride] : 0.0f)) * 0.25f;
}

// Read-only cache variant for the strided detector plane. It preserves the
// same expression and operand order as detector_sample.
__device__ __forceinline__ float detector_sample_cached(const float* field, int q, int prev,
                                                        int k, int nz, int stride = 1) {
  const bool inside = k + 1 < nz;
  return (__ldg(field + q) + __ldg(field + prev) +
          (inside ? __ldg(field + q + stride) : 0.0f) +
          (inside ? __ldg(field + prev + stride) : 0.0f)) * 0.25f;
}

__global__ void phasor_kernel(const float* E, float* phasor, const float* phase,
                              int monitor_z, int nx, int ny, int nz, int time_step) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  float sx = 0.0f, sy = 0.0f;
  for (int i=0; i<nx; ++i) for (int j=0; j<ny; ++j) {
    int q = (i*ny+j)*nz + monitor_z;
    int im = i == 0 ? nx-1 : i-1, jm = j == 0 ? ny-1 : j-1;
    int qim = (im*ny+j)*nz + monitor_z;
    int qjm = (i*ny+jm)*nz + monitor_z;
    sx += detector_sample(E, q, qim, monitor_z, nz);
    sy += detector_sample(E + nx*ny*nz, q, qjm, monitor_z, nz);
  }
  float scale = 1.0f / (float)(nx*ny);
  float c = phase[2*time_step], s = phase[2*time_step+1];
  phasor[0] += (sx*scale)*c; phasor[1] += (sx*scale)*s;
  phasor[2] += (sy*scale)*c; phasor[3] += (sy*scale)*s;
}

__global__ void phasor_partial_kernel(const float* E, float* partial, const float* phase,
                                      int monitor_z, int nx, int ny, int nz, int time_step) {
  extern __shared__ double sm[];
  int q0 = blockIdx.x * blockDim.x + threadIdx.x;
  int plane = nx * ny;
  double x = 0.0, y = 0.0;
  if (q0 < plane) {
    int i = q0 / ny, j = q0 % ny;
    int im = i == 0 ? nx - 1 : i - 1, jm = j == 0 ? ny - 1 : j - 1;
    int q = (i * ny + j) * nz + monitor_z;
    int qim = (im * ny + j) * nz + monitor_z;
    int qjm = (i * ny + jm) * nz + monitor_z;
    x = detector_sample(E, q, qim, monitor_z, nz);
    y = detector_sample(E + nx*ny*nz, q, qjm, monitor_z, nz);
  }
  sm[threadIdx.x] = x; sm[blockDim.x + threadIdx.x] = y;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride; stride >>= 1) {
    if (threadIdx.x < stride) {
      sm[threadIdx.x] += sm[threadIdx.x + stride];
      sm[blockDim.x + threadIdx.x] += sm[blockDim.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    float scale = 1.0f / (float)plane;
    float c = phase[2 * time_step], s = phase[2 * time_step + 1];
    partial[4 * blockIdx.x + 0] = sm[0] * scale * c;
    partial[4 * blockIdx.x + 1] = sm[0] * scale * s;
    partial[4 * blockIdx.x + 2] = sm[blockDim.x] * scale * c;
    partial[4 * blockIdx.x + 3] = sm[blockDim.x] * scale * s;
  }
}

__global__ void phasor_finalize_kernel(const float* partial, float* phasor, int blocks) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  float v[4] = {0, 0, 0, 0};
  for (int b = 0; b < blocks; ++b)
    for (int c = 0; c < 4; ++c) v[c] += partial[4 * b + c];
  for (int c = 0; c < 4; ++c) phasor[c] += v[c];
}

// Record the same per-cell interpolation term used by phasor_kernel.  The
// reduction is performed on the host in the original (i,j,time) order after
// the field update, preserving the serial detector's float32 result while
// removing its one-thread-per-step GPU bottleneck.
__global__ void phasor_record_kernel(const float* E, float* records,
                                     int monitor_z, int nx, int ny, int nz,
                                     int time_step) {
  int q0 = blockIdx.x * blockDim.x + threadIdx.x;
  int plane = nx * ny;
  if (q0 >= plane) return;
  int i = q0 / ny, j = q0 % ny;
  int q = (i * ny + j) * nz + monitor_z;
  int im = i == 0 ? nx - 1 : i - 1, jm = j == 0 ? ny - 1 : j - 1;
  int qim = (im * ny + j) * nz + monitor_z;
  int qjm = (i * ny + jm) * nz + monitor_z;
  size_t base = ((size_t)time_step * plane + q0) * 2;
  records[base] = detector_sample_cached(E, q, qim, monitor_z, nz);
  records[base + 1] = detector_sample_cached(E + nx*ny*nz, q, qjm, monitor_z, nz);

}

// Sum the recorded interpolation values in the original q0 order. The
// interpolation is parallel, while the final float32 accumulation remains
// serial and therefore preserves the reference detector rounding.
__global__ void phasor_finalize_records_kernel(const float* records, float* phasor,
                                                const float* phase, int time_step,
                                                int plane) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  float sx = 0.0f, sy = 0.0f;
  for (int q = 0; q < plane; ++q) {
    sx += records[2 * q];
    sy += records[2 * q + 1];
  }
  const float scale = 1.0f / static_cast<float>(plane);
  const float c = phase[2 * time_step];
  const float s = phase[2 * time_step + 1];
  phasor[0] += (sx * scale) * c;
  phasor[1] += (sx * scale) * s;
  phasor[2] += (sy * scale) * c;
  phasor[3] += (sy * scale) * s;
}

// Optional precision diagnostic.  One thread copies the state of one cell
// after each complete E/H update into a compact time-major trace.  The normal
// runtime does not allocate or launch this kernel unless --trace-cell is set.
__global__ void trace_cell_kernel(const float* E, const float* H,
                                  const float* psi_E, const float* psi_H,
                                  float* trace, int q, int step, int n) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  float* out = trace + static_cast<size_t>(step) * 18;
  for (int c = 0; c < 3; ++c) out[c] = E[c * n + q];
  for (int c = 0; c < 3; ++c) out[3 + c] = H[c * n + q];
  for (int c = 0; c < 6; ++c) out[6 + c] = psi_E[c * n + q];
  for (int c = 0; c < 6; ++c) out[12 + c] = psi_H[c * n + q];
}


// Match the upstream float32 clock: round t*dt before multiplying by omega.
__global__ void detector_clock(float* phase, int steps, float dt, float omega) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < steps) {
    float angle = (float(t) * dt) * omega;
    sincosf(angle, &phase[2*t+1], &phase[2*t]);
  }
}

__device__ inline float2 sum_complex_warp(float2 x) {
  for (int d = 16; d; d >>= 1) {
    x.x += __shfl_down_sync(0xffffffff, x.x, d);
    x.y += __shfl_down_sync(0xffffffff, x.y, d);
  }
  return x;
}

// 160 x 160 plane: upstream reduces 128 consecutive groups of 200 points.
// Each warp handles four groups spaced 32 apart, in the second-stage order.
template<bool Planes, bool Spectrum = false, bool Sampled = false, bool Continuous = false>
__global__ void large_plane_phasor(const float* E, float* ph, const float* phase,
                                   int z, int nz, int t, const float* omega = nullptr,
                                    float weight = 1.f, bool inverse = false) {
  float pc, ps;
  if (Spectrum) {
    sincosf(phase[t]*omega[blockIdx.y], &ps, &pc);
    ph += 4*blockIdx.y;
  } else {
    pc = phase[2*t];
    ps = phase[2*t+1];
  }
  constexpr int side = 160, area = side * side;
  const int component = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const float* field = E + component * area * (Sampled ? 1 : nz);
  __shared__ float2 sums[32];
  float2 total = {0, 0};
  for (int group = warp; group < 128; group += 32) {
    float2 acc = {0, 0};
    for (int k = lane; k < 200; k += 32) {
      const int p = group * 200 + k, i = p / side, j = p % side;
      int prev = component ? i*side + prev_periodic(j, side) : prev_periodic(i, side)*side + j;
      float v = Sampled ? field[p] : Planes ? detector_sample(field, z*area+p, z*area+prev, z, nz, area)
                       : detector_sample(field, p*nz+z, prev*nz+z, z, nz);
      acc.x += Continuous ? (v * pc) * weight : v * pc;
      acc.y += Continuous ? (v * ps) * weight : v * ps;
    }
    acc = sum_complex_warp(acc);
    total.x += acc.x;
    total.y += acc.y;
  }
  if (lane == 0) sums[warp] = total;
  __syncthreads();
  if (warp == 0) {
    total = sum_complex_warp(sums[lane]);
    if (lane == 0) {
      const float scale = (inverse ? -1.f : 1.f) / area;
      ph[2*component] += total.x * scale;
      ph[2*component+1] += total.y * scale;
    }
  }
}

// One block per polarization. For 6400 samples the upstream A100 reduction
// uses 13 warps, strided local sums, then two rounds of warp shuffles.
template<bool Planes = false, bool Spectrum = false, bool Sampled = false, bool Continuous = false>
__global__ void plane_phasor_kernel(const float* E, float* ph, const float* phase,
                                    int z, int nx, int ny, int nz, int t, const float* omega = nullptr,
                                    float weight = 1.f, bool inverse = false) {
  __shared__ float2 sums[13];
  const int tid = threadIdx.x, component = blockIdx.x;
  const int wave = Spectrum ? blockIdx.y : 0;
  const int output = 2*wave + component;
  float pc, ps;
  if (Spectrum) {
    sincosf(phase[t]*omega[wave], &ps, &pc);
  } else {
    pc = phase[2*t];
    ps = phase[2*t+1];
  }
  const float* field = E + component * nx * ny * (Sampled ? 1 : nz);
  float2 acc = {0, 0};
  for (int p = tid; p < nx*ny; p += blockDim.x) {
    int i = p / ny, j = p % ny;
    int prev = component ? i*ny + prev_periodic(j, ny) : prev_periodic(i, nx)*ny + j;
    float v = Sampled ? field[p] : Planes ? detector_sample(field, z*nx*ny+p, z*nx*ny+prev, z, nz, nx*ny)
                     : detector_sample(field, p*nz+z, prev*nz+z, z, nz);
    acc.x += Continuous ? (v * pc) * weight : v * pc;
    acc.y += Continuous ? (v * ps) * weight : v * ps;
  }
  acc = sum_complex_warp(acc);
  if (tid % 32 == 0) sums[tid / 32] = acc;
  __syncthreads();
  if (tid < 32) {
    acc = sum_complex_warp(tid < blockDim.x / 32 ? sums[tid] : make_float2(0, 0));
    if (tid == 0) {
      const float scale = (inverse ? -1.f : 1.f) / (nx*ny);
      ph[2*output] += acc.x * scale;
      ph[2*output+1] += acc.y * scale;
    }
  }
}
