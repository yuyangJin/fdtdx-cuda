#include <cuda_runtime.h>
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

struct Header { int32_t nx, ny, nz; };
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

template <bool UseZProfile>
__device__ __forceinline__ float read_a_profile(const float* a, int component, int q, int k, int n, int nz) {
  if constexpr (UseZProfile) {
    if (component == 0 || component == 1 || component == 3 || component == 4) return 0.0f;
    return c_a_profile[component * nz + k];
  }
  return a[component * n + q];
}

template <bool UseZProfile>
__device__ __forceinline__ float read_b_profile(const float* b, int component, int q, int k, int n, int nz) {
  if constexpr (UseZProfile) {
    if (component == 0 || component == 1 || component == 3 || component == 4) return 1.0f;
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

template <bool UseZProfile>
__device__ __forceinline__ float read_inv_eps_profile(const float* inv_eps, const unsigned char* material_id,
                                                      int component, int q, int n) {
  if constexpr (UseZProfile) return c_inv_eps_values[material_id[q]];
  return inv_eps[component * n + q];
}

template <bool UseZProfile>
__global__ void update_e_kernel(const float* __restrict__ H, const float* __restrict__ psi, const float* __restrict__ b,
                                const float* __restrict__ a, const float* __restrict__ invk, const float* __restrict__ E,
                                const float* __restrict__ inv_eps, const unsigned char* __restrict__ material_id,
                                const float* __restrict__ sigma_e,
                                float* __restrict__ E_out, float* __restrict__ psi_out,
                                const float* __restrict__ src, int src_z, int plane, int time_step,
                                int nx, int ny, int nz, float c, float eta0) {
  extern __shared__ float tile[];
  int q = blockIdx.x * blockDim.x + threadIdx.x;
  int n = nx * ny * nz;
  int lane = threadIdx.x, stride = blockDim.x;
  if (q < n) { tile[lane] = H[q]; tile[stride + lane] = H[n + q]; tile[2*stride + lane] = H[2*n + q]; }
  __syncthreads();
  if (q >= n) return;
  int k = q % nz, t = q / nz, j = t % ny, i = t / ny;
  int im = prev_periodic(i, nx), jm = prev_periodic(j, ny);
  int qm_i = idx3(im, j, k, nx, ny, nz), qm_j = idx3(i, jm, k, nx, ny, nz);
  int qm_k = k == 0 ? -1 : q - 1;
  int N = n;
  float h0 = tile[lane], h1 = tile[stride + lane], h2 = tile[2*stride + lane];
  float prev0 = qm_k < 0 ? 0.0f : (lane > 0 ? tile[lane-1] : H[qm_k]);
  float prev1 = qm_k < 0 ? 0.0f : (lane > 0 ? tile[stride + lane-1] : H[N + qm_k]);
  float dyHz = h2 - H[2*N + qm_j];
  float dzHy = h1 - prev1;
  float dzHx = h0 - prev0;
  float dxHz = h2 - H[2*N + qm_i];
  float dxHy = h1 - H[N + qm_i];
  float dyHx = h0 - H[qm_j];
  float p0 = read_b_profile<UseZProfile>(b, 1, q, k, n, nz) * psi[q] + read_a_profile<UseZProfile>(a, 1, q, k, n, nz) * dyHz;
  float p1 = read_b_profile<UseZProfile>(b, 2, q, k, n, nz) * psi[N + q] + read_a_profile<UseZProfile>(a, 2, q, k, n, nz) * dzHy;
  float p2 = read_b_profile<UseZProfile>(b, 2, q, k, n, nz) * psi[2*N + q] + read_a_profile<UseZProfile>(a, 2, q, k, n, nz) * dzHx;
  float p3 = read_b_profile<UseZProfile>(b, 0, q, k, n, nz) * psi[3*N + q] + read_a_profile<UseZProfile>(a, 0, q, k, n, nz) * dxHz;
  float p4 = read_b_profile<UseZProfile>(b, 0, q, k, n, nz) * psi[4*N + q] + read_a_profile<UseZProfile>(a, 0, q, k, n, nz) * dxHy;
  float p5 = read_b_profile<UseZProfile>(b, 1, q, k, n, nz) * psi[5*N + q] + read_a_profile<UseZProfile>(a, 1, q, k, n, nz) * dyHx;
  psi_out[q]=p0; psi_out[N+q]=p1; psi_out[2*N+q]=p2;
  psi_out[3*N+q]=p3; psi_out[4*N+q]=p4; psi_out[5*N+q]=p5;
  float cx = (read_ik_profile<UseZProfile>(invk, 1, q, k, n, nz)*dyHz + p0) - (read_ik_profile<UseZProfile>(invk, 2, q, k, n, nz)*dzHy + p1);
  float cy = (read_ik_profile<UseZProfile>(invk, 2, q, k, n, nz)*dzHx + p2) - (read_ik_profile<UseZProfile>(invk, 0, q, k, n, nz)*dxHz + p3);
  float cz = (read_ik_profile<UseZProfile>(invk, 0, q, k, n, nz)*dxHy + p4) - (read_ik_profile<UseZProfile>(invk, 1, q, k, n, nz)*dyHx + p5);
  float se = read_sigma_e_profile<UseZProfile>(sigma_e, q), ie = read_inv_eps_profile<UseZProfile>(inv_eps, material_id, 0, q, n);
  float f0 = 1.0f - c * se * eta0 * ie / 2.0f;
  float ev = f0 * E[q] + c * cx * ie; if (se != 0.0f) ev = ev / (1.0f + c * se * eta0 * ie / 2.0f);
  E_out[q] = ev; if (src != nullptr && k == src_z) E_out[q] += src[(time_step*3+0)*plane + i*ny+j];
  se = read_sigma_e_profile<UseZProfile>(sigma_e, N+q); ie = read_inv_eps_profile<UseZProfile>(inv_eps, material_id, 1, q, n);
  f0 = 1.0f - c * se * eta0 * ie / 2.0f;
  ev = f0 * E[N+q] + c * cy * ie; if (se != 0.0f) ev = ev / (1.0f + c * se * eta0 * ie / 2.0f);
  E_out[N+q] = ev; if (src != nullptr && k == src_z) E_out[N+q] += src[(time_step*3+1)*plane + i*ny+j];
  se = read_sigma_e_profile<UseZProfile>(sigma_e, 2*N+q); ie = read_inv_eps_profile<UseZProfile>(inv_eps, material_id, 2, q, n);
  f0 = 1.0f - c * se * eta0 * ie / 2.0f;
  ev = f0 * E[2*N+q] + c * cz * ie; if (se != 0.0f) ev = ev / (1.0f + c * se * eta0 * ie / 2.0f);
  E_out[2*N+q] = ev; if (src != nullptr && k == src_z) E_out[2*N+q] += src[(time_step*3+2)*plane + i*ny+j];
}

template <bool UseZProfile>
__global__ void update_h_kernel(const float* __restrict__ E, const float* __restrict__ psi, const float* __restrict__ b,
                                const float* __restrict__ a, const float* __restrict__ invk, const float* __restrict__ H,
                                const float* __restrict__ inv_mu, const float* __restrict__ sigma_h,
                                float* __restrict__ H_out, float* __restrict__ psi_out,
                                const float* __restrict__ src, int src_z, int plane, int time_step,
                                int nx, int ny, int nz, float c, float eta0) {
  extern __shared__ float tile[];
  int q = blockIdx.x * blockDim.x + threadIdx.x;
  int n = nx * ny * nz;
  int lane = threadIdx.x, stride = blockDim.x;
  if (q < n) { tile[lane] = E[q]; tile[stride + lane] = E[n + q]; tile[2*stride + lane] = E[2*n + q]; }
  __syncthreads();
  if (q >= n) return;
  int k = q % nz, t = q / nz, j = t % ny, i = t / ny;
  int ip = next_periodic(i, nx), jp = next_periodic(j, ny);
  int qp_i = idx3(ip, j, k, nx, ny, nz), qp_j = idx3(i, jp, k, nx, ny, nz);
  int qp_k = k + 1 == nz ? -1 : q + 1;
  int N = n;
  int Ex = q, Ey = N + q, Ez = 2 * N + q;
  float e0 = tile[lane], e1 = tile[stride + lane], e2 = tile[2*stride + lane];
  float next0 = qp_k < 0 ? 0.0f : (lane + 1 < stride ? tile[lane+1] : E[qp_k]);
  float next1 = qp_k < 0 ? 0.0f : (lane + 1 < stride ? tile[stride + lane+1] : E[N + qp_k]);
  float dyEz = E[Ez + (qp_j-q)] - e2;
  float dzEy = next1 - e1;
  float dzEx = next0 - e0;
  float dxEz = E[Ez + (qp_i-q)] - e2;
  float dxEy = E[Ey + (qp_i-q)] - e1;
  float dyEx = E[Ex + (qp_j-q)] - e0;
  float p0 = read_b_profile<UseZProfile>(b, 4, q, k, n, nz) * psi[q] + read_a_profile<UseZProfile>(a, 4, q, k, n, nz) * dyEz;
  float p1 = read_b_profile<UseZProfile>(b, 5, q, k, n, nz) * psi[N+q] + read_a_profile<UseZProfile>(a, 5, q, k, n, nz) * dzEy;
  float p2 = read_b_profile<UseZProfile>(b, 5, q, k, n, nz) * psi[2*N+q] + read_a_profile<UseZProfile>(a, 5, q, k, n, nz) * dzEx;
  float p3 = read_b_profile<UseZProfile>(b, 3, q, k, n, nz) * psi[3*N+q] + read_a_profile<UseZProfile>(a, 3, q, k, n, nz) * dxEz;
  float p4 = read_b_profile<UseZProfile>(b, 3, q, k, n, nz) * psi[4*N+q] + read_a_profile<UseZProfile>(a, 3, q, k, n, nz) * dxEy;
  float p5 = read_b_profile<UseZProfile>(b, 4, q, k, n, nz) * psi[5*N+q] + read_a_profile<UseZProfile>(a, 4, q, k, n, nz) * dyEx;
  psi_out[q]=p0; psi_out[N+q]=p1; psi_out[2*N+q]=p2;
  psi_out[3*N+q]=p3; psi_out[4*N+q]=p4; psi_out[5*N+q]=p5;
  float cx = (read_ik_profile<UseZProfile>(invk, 1, q, k, n, nz)*dyEz + p0) - (read_ik_profile<UseZProfile>(invk, 2, q, k, n, nz)*dzEy + p1);
  float cy = (read_ik_profile<UseZProfile>(invk, 2, q, k, n, nz)*dzEx + p2) - (read_ik_profile<UseZProfile>(invk, 0, q, k, n, nz)*dxEz + p3);
  float cz = (read_ik_profile<UseZProfile>(invk, 0, q, k, n, nz)*dxEy + p4) - (read_ik_profile<UseZProfile>(invk, 1, q, k, n, nz)*dyEx + p5);
  float sh = read_sigma_h_profile<UseZProfile>(sigma_h, q), im = read_inv_mu_profile<UseZProfile>(inv_mu, q);
  float f0 = 1.0f - c * sh / eta0 * im / 2.0f;
  float hv = f0 * H[q] - c * cx * im; if (sh != 0.0f) hv = hv / (1.0f + c * sh / eta0 * im / 2.0f);
  H_out[q] = hv; if (src != nullptr && k == src_z) H_out[q] += src[(time_step*3+0)*plane + i*ny+j];
  sh = read_sigma_h_profile<UseZProfile>(sigma_h, N+q); im = read_inv_mu_profile<UseZProfile>(inv_mu, N+q);
  f0 = 1.0f - c * sh / eta0 * im / 2.0f;
  hv = f0 * H[N+q] - c * cy * im; if (sh != 0.0f) hv = hv / (1.0f + c * sh / eta0 * im / 2.0f);
  H_out[N+q] = hv; if (src != nullptr && k == src_z) H_out[N+q] += src[(time_step*3+1)*plane + i*ny+j];
  sh = read_sigma_h_profile<UseZProfile>(sigma_h, 2*N+q); im = read_inv_mu_profile<UseZProfile>(inv_mu, 2*N+q);
  f0 = 1.0f - c * sh / eta0 * im / 2.0f;
  hv = f0 * H[2*N+q] - c * cz * im; if (sh != 0.0f) hv = hv / (1.0f + c * sh / eta0 * im / 2.0f);
  H_out[2*N+q] = hv; if (src != nullptr && k == src_z) H_out[2*N+q] += src[(time_step*3+2)*plane + i*ny+j];
}

// One block owns one (i,j) line and walks through z in 128-cell chunks. This
// removes the per-cell i/j division while retaining the reference-order
// arithmetic and the existing z-neighbor shared-memory staging.
template <bool UseZProfile>
__global__ void update_e_zline_kernel(const float* __restrict__ H, const float* __restrict__ psi, const float* __restrict__ b,
                                      const float* __restrict__ a, const float* __restrict__ invk, const float* __restrict__ E,
                                      const float* __restrict__ inv_eps, const unsigned char* __restrict__ material_id,
                                      const float* __restrict__ sigma_e, float* __restrict__ E_out, float* __restrict__ psi_out,
                                      const float* __restrict__ src, int src_z, int plane, int time_step,
                                      int nx, int ny, int nz, float c, float eta0) {
  extern __shared__ float tile[];
  int lane = threadIdx.x, stride = blockDim.x, n = nx * ny * nz;
  int i = blockIdx.x, j = blockIdx.y, im = prev_periodic(i, nx), jm = prev_periodic(j, ny);
  for (int base = 0; base < nz; base += stride) {
    int k = base + lane;
    bool valid = k < nz;
    int q = (i * ny + j) * nz + k, N = n;
    if (valid) { tile[lane] = H[q]; tile[stride + lane] = H[N + q]; tile[2*stride + lane] = H[2*N + q]; }
    else { tile[lane] = 0.0f; tile[stride + lane] = 0.0f; tile[2*stride + lane] = 0.0f; }
    __syncthreads();
    if (valid) {
      int qm_i = (im * ny + j) * nz + k, qm_j = (i * ny + jm) * nz + k;
      int qm_k = k == 0 ? -1 : q - 1;
      float h0 = tile[lane], h1 = tile[stride + lane], h2 = tile[2*stride + lane];
      float prev0 = qm_k < 0 ? 0.0f : (lane > 0 ? tile[lane-1] : H[qm_k]);
      float prev1 = qm_k < 0 ? 0.0f : (lane > 0 ? tile[stride + lane-1] : H[N + qm_k]);
      float dyHz = h2 - H[2*N + qm_j], dzHy = h1 - prev1, dzHx = h0 - prev0;
      float dxHz = h2 - H[2*N + qm_i], dxHy = h1 - H[N + qm_i], dyHx = h0 - H[qm_j];
      float p0 = read_b_profile<UseZProfile>(b, 1, q, k, n, nz) * psi[q] + read_a_profile<UseZProfile>(a, 1, q, k, n, nz) * dyHz;
      float p1 = read_b_profile<UseZProfile>(b, 2, q, k, n, nz) * psi[N+q] + read_a_profile<UseZProfile>(a, 2, q, k, n, nz) * dzHy;
      float p2 = read_b_profile<UseZProfile>(b, 2, q, k, n, nz) * psi[2*N+q] + read_a_profile<UseZProfile>(a, 2, q, k, n, nz) * dzHx;
      float p3 = read_b_profile<UseZProfile>(b, 0, q, k, n, nz) * psi[3*N+q] + read_a_profile<UseZProfile>(a, 0, q, k, n, nz) * dxHz;
      float p4 = read_b_profile<UseZProfile>(b, 0, q, k, n, nz) * psi[4*N+q] + read_a_profile<UseZProfile>(a, 0, q, k, n, nz) * dxHy;
      float p5 = read_b_profile<UseZProfile>(b, 1, q, k, n, nz) * psi[5*N+q] + read_a_profile<UseZProfile>(a, 1, q, k, n, nz) * dyHx;
      psi_out[q]=p0; psi_out[N+q]=p1; psi_out[2*N+q]=p2; psi_out[3*N+q]=p3; psi_out[4*N+q]=p4; psi_out[5*N+q]=p5;
      float cx = (read_ik_profile<UseZProfile>(invk,1,q,k,n,nz)*dyHz+p0) - (read_ik_profile<UseZProfile>(invk,2,q,k,n,nz)*dzHy+p1);
      float cy = (read_ik_profile<UseZProfile>(invk,2,q,k,n,nz)*dzHx+p2) - (read_ik_profile<UseZProfile>(invk,0,q,k,n,nz)*dxHz+p3);
      float cz = (read_ik_profile<UseZProfile>(invk,0,q,k,n,nz)*dxHy+p4) - (read_ik_profile<UseZProfile>(invk,1,q,k,n,nz)*dyHx+p5);
      float se = read_sigma_e_profile<UseZProfile>(sigma_e,q), ie = read_inv_eps_profile<UseZProfile>(inv_eps,material_id,0,q,n);
      float f0 = 1.0f - c*se*eta0*ie/2.0f; float ev = f0*E[q] + c*cx*ie; if (se != 0.0f) ev = ev/(1.0f+c*se*eta0*ie/2.0f);
      E_out[q]=ev; if (src != nullptr && k == src_z) E_out[q] += src[(time_step*3+0)*plane+i*ny+j];
      se = read_sigma_e_profile<UseZProfile>(sigma_e,N+q); ie = read_inv_eps_profile<UseZProfile>(inv_eps,material_id,1,q,n);
      f0 = 1.0f - c*se*eta0*ie/2.0f; ev = f0*E[N+q] + c*cy*ie; if (se != 0.0f) ev = ev/(1.0f+c*se*eta0*ie/2.0f);
      E_out[N+q]=ev; if (src != nullptr && k == src_z) E_out[N+q] += src[(time_step*3+1)*plane+i*ny+j];
      se = read_sigma_e_profile<UseZProfile>(sigma_e,2*N+q); ie = read_inv_eps_profile<UseZProfile>(inv_eps,material_id,2,q,n);
      f0 = 1.0f - c*se*eta0*ie/2.0f; ev = f0*E[2*N+q] + c*cz*ie; if (se != 0.0f) ev = ev/(1.0f+c*se*eta0*ie/2.0f);
      E_out[2*N+q]=ev; if (src != nullptr && k == src_z) E_out[2*N+q] += src[(time_step*3+2)*plane+i*ny+j];
    }
    __syncthreads();
  }
}

template <bool UseZProfile>
__global__ void update_h_zline_kernel(const float* __restrict__ E, const float* __restrict__ psi, const float* __restrict__ b,
                                      const float* __restrict__ a, const float* __restrict__ invk, const float* __restrict__ H,
                                      const float* __restrict__ inv_mu, const float* __restrict__ sigma_h,
                                      float* __restrict__ H_out, float* __restrict__ psi_out, const float* __restrict__ src,
                                      int src_z, int plane, int time_step, int nx, int ny, int nz, float c, float eta0) {
  extern __shared__ float tile[];
  int lane = threadIdx.x, stride = blockDim.x, n = nx * ny * nz;
  int i = blockIdx.x, j = blockIdx.y, ip = next_periodic(i,nx), jp = next_periodic(j,ny);
  for (int base = 0; base < nz; base += stride) {
    int k = base + lane; bool valid = k < nz; int q = (i*ny+j)*nz+k, N=n;
    if (valid) { tile[lane]=E[q]; tile[stride+lane]=E[N+q]; tile[2*stride+lane]=E[2*N+q]; }
    else { tile[lane]=0.0f; tile[stride+lane]=0.0f; tile[2*stride+lane]=0.0f; }
    __syncthreads();
    if (valid) {
      int qp_i=(ip*ny+j)*nz+k, qp_j=(i*ny+jp)*nz+k;
      int qp_k=k+1==nz?-1:q+1, Ex=q, Ey=N+q, Ez=2*N+q;
      float e0=tile[lane], e1=tile[stride+lane], e2=tile[2*stride+lane];
      float next0=qp_k<0?0.0f:(lane+1<stride?tile[lane+1]:E[qp_k]);
      float next1=qp_k<0?0.0f:(lane+1<stride?tile[stride+lane+1]:E[N+qp_k]);
      float dyEz=E[Ez+(qp_j-q)]-e2, dzEy=next1-e1, dzEx=next0-e0;
      float dxEz=E[Ez+(qp_i-q)]-e2, dxEy=E[Ey+(qp_i-q)]-e1, dyEx=E[Ex+(qp_j-q)]-e0;
      float p0=read_b_profile<UseZProfile>(b,4,q,k,n,nz)*psi[q]+read_a_profile<UseZProfile>(a,4,q,k,n,nz)*dyEz;
      float p1=read_b_profile<UseZProfile>(b,5,q,k,n,nz)*psi[N+q]+read_a_profile<UseZProfile>(a,5,q,k,n,nz)*dzEy;
      float p2=read_b_profile<UseZProfile>(b,5,q,k,n,nz)*psi[2*N+q]+read_a_profile<UseZProfile>(a,5,q,k,n,nz)*dzEx;
      float p3=read_b_profile<UseZProfile>(b,3,q,k,n,nz)*psi[3*N+q]+read_a_profile<UseZProfile>(a,3,q,k,n,nz)*dxEz;
      float p4=read_b_profile<UseZProfile>(b,3,q,k,n,nz)*psi[4*N+q]+read_a_profile<UseZProfile>(a,3,q,k,n,nz)*dxEy;
      float p5=read_b_profile<UseZProfile>(b,4,q,k,n,nz)*psi[5*N+q]+read_a_profile<UseZProfile>(a,4,q,k,n,nz)*dyEx;
      psi_out[q]=p0; psi_out[N+q]=p1; psi_out[2*N+q]=p2; psi_out[3*N+q]=p3; psi_out[4*N+q]=p4; psi_out[5*N+q]=p5;
      float cx=(read_ik_profile<UseZProfile>(invk,1,q,k,n,nz)*dyEz+p0)-(read_ik_profile<UseZProfile>(invk,2,q,k,n,nz)*dzEy+p1);
      float cy=(read_ik_profile<UseZProfile>(invk,2,q,k,n,nz)*dzEx+p2)-(read_ik_profile<UseZProfile>(invk,0,q,k,n,nz)*dxEz+p3);
      float cz=(read_ik_profile<UseZProfile>(invk,0,q,k,n,nz)*dxEy+p4)-(read_ik_profile<UseZProfile>(invk,1,q,k,n,nz)*dyEx+p5);
      float sh=read_sigma_h_profile<UseZProfile>(sigma_h,q), im=read_inv_mu_profile<UseZProfile>(inv_mu,q);
      float f0=1.0f-c*sh/eta0*im/2.0f; float hv=f0*H[q]-c*cx*im; if(sh!=0.0f) hv=hv/(1.0f+c*sh/eta0*im/2.0f);
      H_out[q]=hv; if(src!=nullptr&&k==src_z) H_out[q]+=src[(time_step*3+0)*plane+i*ny+j];
      sh=read_sigma_h_profile<UseZProfile>(sigma_h,N+q); im=read_inv_mu_profile<UseZProfile>(inv_mu,N+q);
      f0=1.0f-c*sh/eta0*im/2.0f; hv=f0*H[N+q]-c*cy*im; if(sh!=0.0f) hv=hv/(1.0f+c*sh/eta0*im/2.0f);
      H_out[N+q]=hv; if(src!=nullptr&&k==src_z) H_out[N+q]+=src[(time_step*3+1)*plane+i*ny+j];
      sh=read_sigma_h_profile<UseZProfile>(sigma_h,2*N+q); im=read_inv_mu_profile<UseZProfile>(inv_mu,2*N+q);
      f0=1.0f-c*sh/eta0*im/2.0f; hv=f0*H[2*N+q]-c*cz*im; if(sh!=0.0f) hv=hv/(1.0f+c*sh/eta0*im/2.0f);
      H_out[2*N+q]=hv; if(src!=nullptr&&k==src_z) H_out[2*N+q]+=src[(time_step*3+2)*plane+i*ny+j];
    }
    __syncthreads();
  }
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
    E_out[q]+=src[(time_step*3+0)*plane+i*ny+j]; E_out[N+q]+=src[(time_step*3+1)*plane+i*ny+j]; E_out[2*N+q]+=src[(time_step*3+2)*plane+i*ny+j];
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
  if(src!=nullptr&&k==src_z){H_out[q]+=src[(time_step*3+0)*plane+i*ny+j];H_out[N+q]+=src[(time_step*3+1)*plane+i*ny+j];H_out[2*N+q]+=src[(time_step*3+2)*plane+i*ny+j];}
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
    int qz = monitor_z+1 < nz ? q+nz : q;
    sx += (E[q] + E[qim] + E[qz] + E[qim+nz]) * 0.25f;
    sy += (E[nx*ny*nz+q] + E[nx*ny*nz+qjm] + E[nx*ny*nz+qz] + E[nx*ny*nz+qjm+nz]) * 0.25f;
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
    // Match the serial detector's bilinear interpolation.  q+nz is the
    // neighboring x cell in the component-major, z-contiguous layout.
    int qz = monitor_z + 1 < nz ? q + nz : q;
    x = (double)((E[q] + E[qim] + E[qz] + E[qim + nz]) * 0.25f);
    y = (double)((E[plane * nz + q] + E[plane * nz + qjm] + E[plane * nz + qz] + E[plane * nz + qjm + nz]) * 0.25f);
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
  int qx = monitor_z + 1 < nz ? q + nz : q;
  size_t base = ((size_t)time_step * plane + q0) * 2;
  records[base + 0] = (E[q] + E[qim] + E[qx] + E[qim + nz]) * 0.25f;
  records[base + 1] = (E[nx * ny * nz + q] + E[nx * ny * nz + qjm] +
                       E[nx * ny * nz + qx] + E[nx * ny * nz + qjm + nz]) * 0.25f;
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

int main(int argc, char** argv) {
  bool lossless = false, fast_detector = false, record_detector = false, z_profile = true, z_profile_explicit = false, zline = false;
  std::string checkpoint_prefix;
  std::string trace_output;
  int trace_i = -1, trace_j = -1, trace_k = -1;
  std::vector<const char*> positional;
  for (int ai = 1; ai < argc; ++ai) {
    if (std::strcmp(argv[ai], "--lossless") == 0) lossless = true;
    else if (std::strcmp(argv[ai], "--fast-detector") == 0) fast_detector = true;
    else if (std::strcmp(argv[ai], "--record-detector") == 0) record_detector = true;
    else if (std::strcmp(argv[ai], "--z-profile") == 0) { z_profile = true; z_profile_explicit = true; }
    else if (std::strcmp(argv[ai], "--no-z-profile") == 0) z_profile = false;
    else if (std::strcmp(argv[ai], "--zline") == 0) zline = true;
    else if (std::strcmp(argv[ai], "--checkpoint-prefix") == 0) {
      if (ai + 1 >= argc) {
        std::fprintf(stderr, "--checkpoint-prefix requires a path prefix\n");
        return 1;
      }
      checkpoint_prefix = argv[++ai];
    } else if (std::strcmp(argv[ai], "--trace-cell") == 0) {
      if (ai + 3 >= argc) {
        std::fprintf(stderr, "--trace-cell requires i j k\n");
        return 1;
      }
      trace_i = std::atoi(argv[++ai]);
      trace_j = std::atoi(argv[++ai]);
      trace_k = std::atoi(argv[++ai]);
    } else if (std::strcmp(argv[ai], "--trace-output") == 0) {
      if (ai + 1 >= argc) {
        std::fprintf(stderr, "--trace-output requires a path\n");
        return 1;
      }
      trace_output = argv[++ai];
    } else positional.push_back(argv[ai]);
  }
  bool trace_enabled = trace_i >= 0 || trace_j >= 0 || trace_k >= 0 || !trace_output.empty();
  if (trace_enabled && (trace_i < 0 || trace_j < 0 || trace_k < 0 || trace_output.empty())) {
    std::fprintf(stderr, "--trace-cell and --trace-output must be provided together\n");
    return 1;
  }
  if (positional.size() < 2 || positional.size() > 5 || (fast_detector && record_detector)) {
    std::fprintf(stderr, "usage: %s input.bin output.bin [steps] [source.bin] [detector.bin] [--lossless] [--fast-detector|--record-detector] [--z-profile|--no-z-profile] [--zline] [--checkpoint-prefix prefix] [--trace-cell i j k --trace-output path]\n", argv[0]);
    return 1;
  }
  int steps = positional.size() >= 3 ? std::atoi(positional[2]) : 1;
  if (steps < 0) { std::fprintf(stderr, "steps must be non-negative\n"); return 1; }
  std::ifstream f(positional[0], std::ios::binary); Header h{}; f.read((char*)&h, sizeof(h));
  int nx=h.nx, ny=h.ny, nz=h.nz;
  const long long cell_count = static_cast<long long>(nx) * ny * nz;
  if (nx <= 0 || ny <= 0 || nz <= 0 || cell_count > static_cast<long long>(INT32_MAX)) {
    std::fprintf(stderr, "invalid grid dimensions %d x %d x %d\n", nx, ny, nz);
    return 1;
  }
  if (trace_enabled && (trace_i >= nx || trace_j >= ny || trace_k >= nz)) {
    std::fprintf(stderr, "trace cell (%d,%d,%d) is outside %d x %d x %d\n",
                 trace_i, trace_j, trace_k, nx, ny, nz);
    return 1;
  }
  int n=static_cast<int>(cell_count); size_t nf=sizeof(float);
  std::vector<float> E(3*n), H(3*n), pE(6*n), pH(6*n), a(6*n), b(6*n), ik(6*n), ie(3*n), im(3*n), se(3*n), sh(3*n);
  for (auto* x : {E.data(),H.data(),pE.data(),pH.data(),a.data(),b.data(),ik.data(),ie.data(),im.data(),se.data(),sh.data()}) {
    size_t count = (x==pE.data() || x==pH.data() || x==a.data() || x==b.data() || x==ik.data()) ? 6*n : 3*n;
    f.read((char*)x, count*nf);
  }
  if (!f) { std::fprintf(stderr, "short input\n"); return 1; }
  std::vector<float> a_profile, b_profile;
  std::vector<unsigned char> material_ids;
  float material_values[256] = {};
  int material_count = 0;
  if (z_profile) {
    if (nz > MAX_PROFILE_Z) {
      if (z_profile_explicit) {
        std::fprintf(stderr, "--z-profile supports nz <= %d\n", MAX_PROFILE_Z);
        return 1;
      }
      z_profile = false;
      std::fprintf(stderr, "z_profile=fallback reason=nz_limit\n");
    }
    if (z_profile) {
      a_profile.resize(6 * nz); b_profile.resize(6 * nz);
    auto extract_profile = [&](const std::vector<float>& full, std::vector<float>& profile) {
      for (int comp = 0; comp < 6; ++comp) for (int k = 0; k < nz; ++k) {
        float value = full[(size_t)comp * n + k];
        profile[(size_t)comp * nz + k] = value;
        for (int i = 0; i < nx; ++i) for (int j = 0; j < ny; ++j) {
          size_t q0 = (size_t)(i * ny + j) * nz + k;
          if (full[(size_t)comp * n + q0] != value) return false;
        }
      }
      return true;
    };
    if (!extract_profile(a, a_profile) || !extract_profile(b, b_profile)) {
      if (z_profile_explicit) {
        std::fprintf(stderr, "--z-profile requested but a/b are not x/y separable\n");
        return 1;
      }
      z_profile = false;
      std::fprintf(stderr, "z_profile=fallback reason=nonseparable_a_or_b\n");
    }
    if (z_profile) {
      bool simple_profile = true;
      for (int k = 0; k < nz; ++k) {
        if (a_profile[k] != 0.0f || a_profile[nz + k] != 0.0f ||
            a_profile[3 * nz + k] != 0.0f || a_profile[4 * nz + k] != 0.0f ||
            b_profile[k] != 1.0f || b_profile[nz + k] != 1.0f ||
            b_profile[3 * nz + k] != 1.0f || b_profile[4 * nz + k] != 1.0f) simple_profile = false;
      }
      for (size_t q0 = 0; q0 < ik.size(); ++q0) if (ik[q0] != 1.0f) simple_profile = false;
      for (size_t q0 = 0; q0 < im.size(); ++q0) if (im[q0] != 1.0f) simple_profile = false;
      for (size_t q0 = 0; q0 < se.size(); ++q0) if (se[q0] != 0.0f) simple_profile = false;
      for (size_t q0 = 0; q0 < sh.size(); ++q0) if (sh[q0] != 0.0f) simple_profile = false;
      material_ids.resize(n);
      for (int q0 = 0; q0 < n; ++q0) {
        float value = ie[q0];
        int id = -1;
        for (int candidate = 0; candidate < material_count; ++candidate)
          if (material_values[candidate] == value) { id = candidate; break; }
        if (id < 0) {
          if (material_count >= 256) { simple_profile = false; break; }
          id = material_count;
          material_values[material_count++] = value;
        }
        material_ids[q0] = static_cast<unsigned char>(id);
        if (ie[n + q0] != value || ie[2 * n + q0] != value) simple_profile = false;
      }
      if (!simple_profile) {
        if (z_profile_explicit) {
          std::fprintf(stderr, "--z-profile requires zero/one transverse CPML coefficients, invk=1, and uniform lossless magnetic material\n");
          return 1;
        }
        z_profile = false;
        std::fprintf(stderr, "z_profile=fallback reason=nontrivial_transverse_coefficients\n");
      }
    }
    if (z_profile) {
      CUDA_OK(cudaMemcpyToSymbol(c_a_profile, a_profile.data(), a_profile.size() * nf));
      CUDA_OK(cudaMemcpyToSymbol(c_b_profile, b_profile.data(), b_profile.size() * nf));
      CUDA_OK(cudaMemcpyToSymbol(c_inv_eps_values, material_values, material_count * nf));
      std::fprintf(stderr, "z_profile=verified nz=%d\n", nz);
    }
    }
  }
  int pml = 0; bool any_active = false; int first_inactive = -1; bool active_after_gap = false;
  for (int k=0; k<nz/2; ++k) {
    bool active=false;
    for (int comp=0; comp<6; ++comp) if (b[comp*n+k] != 1.0f) active=true;
    if (active) { if (first_inactive >= 0) active_after_gap = true; any_active = true; }
    else if (first_inactive < 0) first_inactive = k;
  }
  if (any_active && first_inactive > 0 && !active_after_gap) pml = first_inactive;
  else if (any_active) pml = -1;
  else pml = 0;
  bool zero_interior_psi = pml >= 0;
  if (zero_interior_psi) {
    for (int comp = 0; comp < 6 && zero_interior_psi; ++comp)
      for (int i = 0; i < nx && zero_interior_psi; ++i)
        for (int j = 0; j < ny && zero_interior_psi; ++j) {
          for (int k = pml; k < nz - pml; ++k) {
            size_t q0 = (size_t)(i * ny + j) * nz + k;
            if (pE[(size_t)comp * n + q0] != 0.0f ||
                pH[(size_t)comp * n + q0] != 0.0f) {
              zero_interior_psi = false;
              break;
            }
          }
        }
  }
  int src_steps=0, src_z=-1, plane=nx*ny; std::vector<float> src_e, src_h; float *dsrc_e=nullptr,*dsrc_h=nullptr;
  if (positional.size() >= 4) {
    std::ifstream sf(positional[3], std::ios::binary); Header shdr{}; sf.read((char*)&shdr,sizeof(shdr));
    if (!sf || shdr.nx != nx || shdr.ny != ny || shdr.nz != nz) { std::fprintf(stderr, "invalid source file\n"); return 1; }
    sf.read((char*)&src_steps,sizeof(int)); sf.read((char*)&src_z,sizeof(int));
    if (!sf || src_steps < 0 || src_steps < steps) {
      std::fprintf(stderr, "invalid source step count\n");
      return 1;
    }
    src_e.resize((size_t)src_steps*3*plane); src_h.resize((size_t)src_steps*3*plane);
    sf.read((char*)src_e.data(),src_e.size()*nf); sf.read((char*)src_h.data(),src_h.size()*nf);
    if (!sf || src_steps < steps || src_z < 0 || src_z >= nz) {
      std::fprintf(stderr, "short source file, invalid source plane, or fewer source steps than requested\n");
      return 1;
    }
  }
  int monitor_z=-1; std::vector<float> phase; float *dphase=nullptr, *dphasor=nullptr; bool have_detector=false;
  if (positional.size() >= 5) {
    std::ifstream df(positional[4], std::ios::binary); Header dh{}; df.read((char*)&dh,sizeof(dh));
    if (!df || dh.nx != nx || dh.ny != ny || dh.nz != nz) { std::fprintf(stderr, "invalid detector file\n"); return 1; }
    int det_steps=0; df.read((char*)&det_steps,sizeof(int)); df.read((char*)&monitor_z,sizeof(int));
    if (!df || det_steps < 0 || det_steps < steps) {
      std::fprintf(stderr, "invalid detector step count\n");
      return 1;
    }
    phase.resize((size_t)det_steps*2); df.read((char*)phase.data(),phase.size()*nf);
    // The detector interpolation reads monitor_z + 1.  The original fdtdx
    // detector is defined on an interior z plane, so reject the last plane
    // instead of allowing an out-of-bounds read in every detector path.
    if (!df || det_steps < steps || monitor_z < 0 || monitor_z + 1 >= nz) {
      std::fprintf(stderr, "short detector file, invalid monitor plane, or fewer detector steps than requested\n");
      return 1;
    }
    have_detector=true;
  }
  float *dE,*dH,*dpE,*dpH,*da,*db,*dik,*die,*dim,*dse,*dsh, *dpartial=nullptr, *drecord=nullptr, *dtrace=nullptr;
  unsigned char* d_material_id = nullptr;
  float *dEo,*dHo,*dpEo,*dpHo;
  auto alloc = [&](float** p, size_t bytes){ return cudaMalloc((void**)p, bytes); };
  CUDA_OK(alloc(&dE, E.size()*nf)); CUDA_OK(alloc(&dH,H.size()*nf)); CUDA_OK(alloc(&dpE,pE.size()*nf)); CUDA_OK(alloc(&dpH,pH.size()*nf));
  CUDA_OK(alloc(&da,a.size()*nf)); CUDA_OK(alloc(&db,b.size()*nf)); CUDA_OK(alloc(&dik,ik.size()*nf)); CUDA_OK(alloc(&die,ie.size()*nf)); CUDA_OK(alloc(&dim,im.size()*nf)); CUDA_OK(alloc(&dse,se.size()*nf)); CUDA_OK(alloc(&dsh,sh.size()*nf));
  CUDA_OK(alloc(&dEo,E.size()*nf)); CUDA_OK(alloc(&dHo,H.size()*nf)); CUDA_OK(alloc(&dpEo,pE.size()*nf)); CUDA_OK(alloc(&dpHo,pH.size()*nf));
  auto copy = [&](float* d, const std::vector<float>& x){ return cudaMemcpy(d,x.data(),x.size()*nf,cudaMemcpyHostToDevice); };
  CUDA_OK(copy(dE,E)); CUDA_OK(copy(dH,H)); CUDA_OK(copy(dpE,pE)); CUDA_OK(copy(dpH,pH)); CUDA_OK(copy(da,a)); CUDA_OK(copy(db,b)); CUDA_OK(copy(dik,ik)); CUDA_OK(copy(die,ie)); CUDA_OK(copy(dim,im)); CUDA_OK(copy(dse,se)); CUDA_OK(copy(dsh,sh));
  if (z_profile) {
    CUDA_OK(cudaMalloc((void**)&d_material_id, material_ids.size() * sizeof(unsigned char)));
    CUDA_OK(cudaMemcpy(d_material_id, material_ids.data(), material_ids.size() * sizeof(unsigned char), cudaMemcpyHostToDevice));
  }
  if (!src_e.empty()) { CUDA_OK(alloc(&dsrc_e,src_e.size()*nf)); CUDA_OK(alloc(&dsrc_h,src_h.size()*nf)); CUDA_OK(cudaMemcpy(dsrc_e,src_e.data(),src_e.size()*nf,cudaMemcpyHostToDevice)); CUDA_OK(cudaMemcpy(dsrc_h,src_h.data(),src_h.size()*nf,cudaMemcpyHostToDevice)); }
  int detector_blocks = (plane + 255) / 256;
  if (have_detector) {
    CUDA_OK(alloc(&dphase,phase.size()*nf)); CUDA_OK(cudaMemcpy(dphase,phase.data(),phase.size()*nf,cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc((void**)&dphasor,4*nf)); CUDA_OK(cudaMemset(dphasor,0,4*nf));
    if (fast_detector) CUDA_OK(cudaMalloc((void**)&dpartial,detector_blocks*4*nf));
    if (record_detector) CUDA_OK(cudaMalloc((void**)&drecord,(size_t)steps*plane*2*nf));
  }
  const int trace_q = trace_enabled ? (trace_i * ny + trace_j) * nz + trace_k : -1;
  if (trace_enabled) CUDA_OK(cudaMalloc((void**)&dtrace, static_cast<size_t>(steps) * 18 * nf));
  bool material_lossless = lossless;
  if (material_lossless) {
    for (size_t q = 0; q < se.size() && material_lossless; ++q)
      if (se[q] != 0.0f || sh[q] != 0.0f) material_lossless = false;
    for (size_t q = 0; q < im.size() && material_lossless; ++q)
      if (im[q] != 1.0f) material_lossless = false;
  }
  // The specialized equations reorder floating-point operations.  That is
  // observably different from the original fdtdx reference for arbitrary
  // initial fields, even when sigma is zero.  Keep the implementation for
  // later work, but use the reference-order kernel until a bitwise proof is
  // available.
  bool use_lossless = false;
  constexpr float c = 0.99f / 1.7320508075688772f; constexpr float eta0 = 376.730313668f;
  // 128 threads gave the best stable time on the A100 PCIe node in the
  // block-size sweep (64/128/256/512).  Each thread owns one cell, so this
  // changes scheduling only and leaves all arithmetic unchanged.
  constexpr int threads = 128;
  int blocks=(n+threads-1)/threads;
  dim3 zline_grid(nx, ny, 1);
  auto write_checkpoint = [&](int step) -> bool {
    if (checkpoint_prefix.empty()) return true;
    std::ostringstream path;
    path << checkpoint_prefix << "_step_" << std::setw(6) << std::setfill('0') << step << ".bin";
    std::ofstream out(path.str(), std::ios::binary);
    if (!out) return false;
    out.write((char*)&h, sizeof(h));
    auto copy_back = [](float* host, float* device, size_t bytes) {
      return cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    };
    if (!copy_back(E.data(), dE, E.size()*nf) || !copy_back(H.data(), dH, H.size()*nf) ||
        !copy_back(pE.data(), dpE, pE.size()*nf) || !copy_back(pH.data(), dpH, pH.size()*nf)) return false;
    out.write((char*)E.data(), E.size()*nf); out.write((char*)H.data(), H.size()*nf);
    out.write((char*)pE.data(), pE.size()*nf); out.write((char*)pH.data(), pH.size()*nf);
    return static_cast<bool>(out);
  };
  cudaEvent_t ev0, ev1; CUDA_OK(cudaEventCreate(&ev0)); CUDA_OK(cudaEventCreate(&ev1)); CUDA_OK(cudaEventRecord(ev0));
  for (int it = 0; it < steps; ++it) {
    if (zline && z_profile) update_e_zline_kernel<true><<<zline_grid,threads,3*threads*sizeof(float)>>>(dH,dpE,db,da,dik,dE,die,d_material_id,dse,dEo,dpEo,dsrc_e,src_z,plane,it,nx,ny,nz,c,eta0);
    else if (zline) update_e_zline_kernel<false><<<zline_grid,threads,3*threads*sizeof(float)>>>(dH,dpE,db,da,dik,dE,die,nullptr,dse,dEo,dpEo,dsrc_e,src_z,plane,it,nx,ny,nz,c,eta0);
    else if (use_lossless) update_e_lossless_kernel<<<blocks,threads>>>(dH,dpE,db,da,dik,dE,die,dEo,dpEo,dsrc_e,src_z,plane,it,nx,ny,nz,pml,zero_interior_psi,c); 
    else if (z_profile) update_e_kernel<true><<<blocks,threads,3*threads*sizeof(float)>>>(dH,dpE,db,da,dik,dE,die,d_material_id,dse,dEo,dpEo,dsrc_e,src_z,plane,it,nx,ny,nz,c,eta0);
    else update_e_kernel<false><<<blocks,threads,3*threads*sizeof(float)>>>(dH,dpE,db,da,dik,dE,die,nullptr,dse,dEo,dpEo,dsrc_e,src_z,plane,it,nx,ny,nz,c,eta0);
    CUDA_OK(cudaGetLastError());
    std::swap(dE, dEo); std::swap(dpE, dpEo);
    if (zline && z_profile) update_h_zline_kernel<true><<<zline_grid,threads,3*threads*sizeof(float)>>>(dE,dpH,db,da,dik,dH,dim,dsh,dHo,dpHo,dsrc_h,src_z,plane,it,nx,ny,nz,c,eta0);
    else if (zline) update_h_zline_kernel<false><<<zline_grid,threads,3*threads*sizeof(float)>>>(dE,dpH,db,da,dik,dH,dim,dsh,dHo,dpHo,dsrc_h,src_z,plane,it,nx,ny,nz,c,eta0);
    else if (use_lossless) update_h_lossless_kernel<<<blocks,threads>>>(dE,dpH,db,da,dik,dH,dHo,dpHo,dsrc_h,src_z,plane,it,nx,ny,nz,pml,zero_interior_psi,c);
    else if (z_profile) update_h_kernel<true><<<blocks,threads,3*threads*sizeof(float)>>>(dE,dpH,db,da,dik,dH,dim,dsh,dHo,dpHo,dsrc_h,src_z,plane,it,nx,ny,nz,c,eta0);
    else update_h_kernel<false><<<blocks,threads,3*threads*sizeof(float)>>>(dE,dpH,db,da,dik,dH,dim,dsh,dHo,dpHo,dsrc_h,src_z,plane,it,nx,ny,nz,c,eta0);
    CUDA_OK(cudaGetLastError());
    std::swap(dH, dHo); std::swap(dpH, dpHo);
    if (trace_enabled) trace_cell_kernel<<<1,1>>>(dE,dH,dpE,dpH,dtrace,trace_q,it,n);
    if (trace_enabled) CUDA_OK(cudaGetLastError());
    if (!write_checkpoint(it + 1)) {
      std::fprintf(stderr, "failed to write checkpoint for step %d\n", it + 1);
      return 1;
    }
    if (have_detector) {
      if (fast_detector) {
        // Keep the detector's float32 accumulation order identical to the
        // reference detector. A parallel reduction changes rounding and
        // changes the reported phasor even when the FDTD state is unchanged.
        // The field update remains fully parallel, while this precision-
        // preserving detector path uses the same deterministic reduction as
        // the default detector.
        phasor_kernel<<<1,1>>>(dE,dphasor,dphase,monitor_z,nx,ny,nz,it);
      } else if (record_detector) {
        phasor_record_kernel<<<detector_blocks,256>>>(dE,drecord,monitor_z,nx,ny,nz,it);
      } else phasor_kernel<<<1,1>>>(dE,dphasor,dphase,monitor_z,nx,ny,nz,it);
      CUDA_OK(cudaGetLastError());
    }
  }
  if (zline) std::fprintf(stderr, "zline=enabled block=%d\n", threads);
  CUDA_OK(cudaEventRecord(ev1)); CUDA_OK(cudaEventSynchronize(ev1)); float elapsed_ms=0; CUDA_OK(cudaEventElapsedTime(&elapsed_ms,ev0,ev1));
  std::fprintf(stderr, "kernel_s %.9f steps %d cells %d\n", elapsed_ms/1000.0f, steps, n);
  CUDA_OK(cudaMemcpy(E.data(),dE,E.size()*nf,cudaMemcpyDeviceToHost)); CUDA_OK(cudaMemcpy(H.data(),dH,H.size()*nf,cudaMemcpyDeviceToHost)); CUDA_OK(cudaMemcpy(pE.data(),dpE,pE.size()*nf,cudaMemcpyDeviceToHost)); CUDA_OK(cudaMemcpy(pH.data(),dpH,pH.size()*nf,cudaMemcpyDeviceToHost));
  if (have_detector) {
    float ph[4] = {0, 0, 0, 0};
    if (record_detector) {
      std::vector<float> records((size_t)steps * plane * 2);
      CUDA_OK(cudaMemcpy(records.data(),drecord,records.size()*nf,cudaMemcpyDeviceToHost));
      auto reduce_start = std::chrono::steady_clock::now();
      for (int it = 0; it < steps; ++it) {
        volatile float sx = 0.0f, sy = 0.0f;
        size_t base = (size_t)it * plane * 2;
        for (int q0 = 0; q0 < plane; ++q0) { sx += records[base + 2*q0]; sy += records[base + 2*q0 + 1]; }
        float scale = 1.0f / (float)plane;
        float pc = phase[2*it], ps = phase[2*it+1];
        ph[0] += (sx * scale) * pc; ph[1] += (sx * scale) * ps;
        ph[2] += (sy * scale) * pc; ph[3] += (sy * scale) * ps;
      }
      auto reduce_end = std::chrono::steady_clock::now();
      std::fprintf(stderr, "detector_reduce_s %.9f\n", std::chrono::duration<float>(reduce_end-reduce_start).count());
    } else {
      CUDA_OK(cudaMemcpy(ph,dphasor,4*nf,cudaMemcpyDeviceToHost));
    }
    std::ofstream po(std::string(positional[1])+".phasor",std::ios::binary); po.write((char*)ph,4*nf);
  }
  if (trace_enabled) {
    std::vector<float> trace(static_cast<size_t>(steps) * 18);
    CUDA_OK(cudaMemcpy(trace.data(), dtrace, trace.size() * nf, cudaMemcpyDeviceToHost));
    std::ofstream to(trace_output, std::ios::binary);
    if (!to) {
      std::fprintf(stderr, "failed to open trace output %s\n", trace_output.c_str());
      return 1;
    }
    int metadata[7] = {nx, ny, nz, steps, trace_i, trace_j, trace_k};
    to.write((char*)metadata, sizeof(metadata));
    to.write((char*)trace.data(), trace.size() * nf);
  }
  CUDA_OK(cudaMemcpy(E.data(),dE,E.size()*nf,cudaMemcpyDeviceToHost)); CUDA_OK(cudaMemcpy(H.data(),dH,H.size()*nf,cudaMemcpyDeviceToHost)); CUDA_OK(cudaMemcpy(pE.data(),dpE,pE.size()*nf,cudaMemcpyDeviceToHost)); CUDA_OK(cudaMemcpy(pH.data(),dpH,pH.size()*nf,cudaMemcpyDeviceToHost));
  std::ofstream o(positional[1],std::ios::binary); o.write((char*)&h,sizeof(h)); for (auto* x : {E.data(),H.data(),pE.data(),pH.data()}) { size_t count=(x==pE.data()||x==pH.data())?6*n:3*n; o.write((char*)x,count*nf); }
  cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaFree(dE); cudaFree(dH); cudaFree(dpE); cudaFree(dpH); cudaFree(da); cudaFree(db); cudaFree(dik); cudaFree(die); cudaFree(dim); cudaFree(dse); cudaFree(dsh); cudaFree(dEo); cudaFree(dHo); cudaFree(dpEo); cudaFree(dpHo); cudaFree(dsrc_e); cudaFree(dsrc_h); cudaFree(dphase); cudaFree(dphasor); cudaFree(dpartial); cudaFree(drecord); cudaFree(dtrace); cudaFree(d_material_id); return 0;
}
