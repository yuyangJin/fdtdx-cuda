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

__device__ __forceinline__ int idx3(int i, int j, int k, int nx, int ny, int nz) {
  return (i * ny + j) * nz + k;
}

__device__ __forceinline__ int prev_periodic(int x, int n) { return x == 0 ? n - 1 : x - 1; }
__device__ __forceinline__ int next_periodic(int x, int n) { return x + 1 == n ? 0 : x + 1; }

__global__ void update_e_kernel(const float* __restrict__ H, const float* __restrict__ psi, const float* __restrict__ b,
                                const float* __restrict__ a, const float* __restrict__ invk, const float* __restrict__ E,
                                const float* __restrict__ inv_eps, const float* __restrict__ sigma_e,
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
  float p0 = b[N + q] * psi[q] + a[N + q] * dyHz;
  float p1 = b[2*N + q] * psi[N + q] + a[2*N + q] * dzHy;
  float p2 = b[2*N + q] * psi[2*N + q] + a[2*N + q] * dzHx;
  float p3 = b[q] * psi[3*N + q] + a[q] * dxHz;
  float p4 = b[q] * psi[4*N + q] + a[q] * dxHy;
  float p5 = b[N + q] * psi[5*N + q] + a[N + q] * dyHx;
  psi_out[q]=p0; psi_out[N+q]=p1; psi_out[2*N+q]=p2;
  psi_out[3*N+q]=p3; psi_out[4*N+q]=p4; psi_out[5*N+q]=p5;
  float cx = (invk[N+q]*dyHz + p0) - (invk[2*N+q]*dzHy + p1);
  float cy = (invk[2*N+q]*dzHx + p2) - (invk[q]*dxHz + p3);
  float cz = (invk[q]*dxHy + p4) - (invk[N+q]*dyHx + p5);
  float se = sigma_e[q], ie = inv_eps[q];
  float f0 = 1.0f - c * se * eta0 * ie / 2.0f;
  float ev = f0 * E[q] + c * cx * ie; if (se != 0.0f) ev = ev / (1.0f + c * se * eta0 * ie / 2.0f);
  E_out[q] = ev; if (src != nullptr && k == src_z) E_out[q] += src[(time_step*3+0)*plane + i*ny+j];
  se = sigma_e[N+q]; ie = inv_eps[N+q];
  f0 = 1.0f - c * se * eta0 * ie / 2.0f;
  ev = f0 * E[N+q] + c * cy * ie; if (se != 0.0f) ev = ev / (1.0f + c * se * eta0 * ie / 2.0f);
  E_out[N+q] = ev; if (src != nullptr && k == src_z) E_out[N+q] += src[(time_step*3+1)*plane + i*ny+j];
  se = sigma_e[2*N+q]; ie = inv_eps[2*N+q];
  f0 = 1.0f - c * se * eta0 * ie / 2.0f;
  ev = f0 * E[2*N+q] + c * cz * ie; if (se != 0.0f) ev = ev / (1.0f + c * se * eta0 * ie / 2.0f);
  E_out[2*N+q] = ev; if (src != nullptr && k == src_z) E_out[2*N+q] += src[(time_step*3+2)*plane + i*ny+j];
}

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
  float p0 = b[4*N+q] * psi[q] + a[4*N+q] * dyEz;
  float p1 = b[5*N+q] * psi[N+q] + a[5*N+q] * dzEy;
  float p2 = b[5*N+q] * psi[2*N+q] + a[5*N+q] * dzEx;
  float p3 = b[3*N+q] * psi[3*N+q] + a[3*N+q] * dxEz;
  float p4 = b[3*N+q] * psi[4*N+q] + a[3*N+q] * dxEy;
  float p5 = b[4*N+q] * psi[5*N+q] + a[4*N+q] * dyEx;
  psi_out[q]=p0; psi_out[N+q]=p1; psi_out[2*N+q]=p2;
  psi_out[3*N+q]=p3; psi_out[4*N+q]=p4; psi_out[5*N+q]=p5;
  float cx = (invk[N+q]*dyEz + p0) - (invk[2*N+q]*dzEy + p1);
  float cy = (invk[2*N+q]*dzEx + p2) - (invk[q]*dxEz + p3);
  float cz = (invk[q]*dxEy + p4) - (invk[N+q]*dyEx + p5);
  float sh = sigma_h[q], im = inv_mu[q];
  float f0 = 1.0f - c * sh / eta0 * im / 2.0f;
  float hv = f0 * H[q] - c * cx * im; if (sh != 0.0f) hv = hv / (1.0f + c * sh / eta0 * im / 2.0f);
  H_out[q] = hv; if (src != nullptr && k == src_z) H_out[q] += src[(time_step*3+0)*plane + i*ny+j];
  sh = sigma_h[N+q]; im = inv_mu[N+q];
  f0 = 1.0f - c * sh / eta0 * im / 2.0f;
  hv = f0 * H[N+q] - c * cy * im; if (sh != 0.0f) hv = hv / (1.0f + c * sh / eta0 * im / 2.0f);
  H_out[N+q] = hv; if (src != nullptr && k == src_z) H_out[N+q] += src[(time_step*3+1)*plane + i*ny+j];
  sh = sigma_h[2*N+q]; im = inv_mu[2*N+q];
  f0 = 1.0f - c * sh / eta0 * im / 2.0f;
  hv = f0 * H[2*N+q] - c * cz * im; if (sh != 0.0f) hv = hv / (1.0f + c * sh / eta0 * im / 2.0f);
  H_out[2*N+q] = hv; if (src != nullptr && k == src_z) H_out[2*N+q] += src[(time_step*3+2)*plane + i*ny+j];
}

// Three-dimensional tile prototype. A block covers 4 x 4 x 8 cells and
// stages the one-cell x/y/z halo needed by the curl in shared memory. The
// arithmetic below follows update_e_kernel/update_h_kernel in the same order.
__device__ __forceinline__ int tile_index(int i, int j, int k, int sy, int sz) {
  return (i * sy + j) * sz + k;
}

__device__ __forceinline__ int periodic_index(int x, int n) {
  while (x < 0) x += n;
  while (x >= n) x -= n;
  return x;
}

__global__ void update_e_tiled_kernel(const float* __restrict__ H, const float* __restrict__ psi, const float* __restrict__ b,
                                      const float* __restrict__ a, const float* __restrict__ invk, const float* __restrict__ E,
                                      const float* __restrict__ inv_eps, const float* __restrict__ sigma_e,
                                      float* __restrict__ E_out, float* __restrict__ psi_out,
                                      const float* __restrict__ src, int src_z, int plane, int time_step,
                                      int nx, int ny, int nz, float c, float eta0) {
  constexpr int TX = 4, TY = 4, TZ = 8;
  constexpr int SX = TX + 1, SY = TY + 1, SZ = TZ + 1;
  constexpr int TILE = SX * SY * SZ;
  extern __shared__ float tile[];
  int tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  int nt = blockDim.x * blockDim.y * blockDim.z;
  for (int l = tid; l < TILE; l += nt) {
    int lx = l / (SY * SZ), rem = l % (SY * SZ);
    int ly = rem / SZ, lz = rem % SZ;
    int gi = periodic_index((int)blockIdx.x * TX + lx - 1, nx);
    int gj = periodic_index((int)blockIdx.y * TY + ly - 1, ny);
    int gk = (int)blockIdx.z * TZ + lz - 1;
    bool valid_z = gk >= 0 && gk < nz;
    int qg = (gi * ny + gj) * nz + (valid_z ? gk : 0);
    tile[l] = valid_z ? H[qg] : 0.0f;
    tile[TILE + l] = valid_z ? H[nx * ny * nz + qg] : 0.0f;
    tile[2 * TILE + l] = valid_z ? H[2 * nx * ny * nz + qg] : 0.0f;
  }
  __syncthreads();
  int i = (int)blockIdx.x * TX + threadIdx.x;
  int j = (int)blockIdx.y * TY + threadIdx.y;
  int k = (int)blockIdx.z * TZ + threadIdx.z;
  if (i >= nx || j >= ny || k >= nz) return;
  int n = nx * ny * nz, q = (i * ny + j) * nz + k;
  int si = threadIdx.x + 1, sj = threadIdx.y + 1, sk = threadIdx.z + 1;
  int cur = tile_index(si, sj, sk, SY, SZ);
  int xm = tile_index(si - 1, sj, sk, SY, SZ);
  int ym = tile_index(si, sj - 1, sk, SY, SZ);
  int zm = tile_index(si, sj, sk - 1, SY, SZ);
  float h0 = tile[cur], h1 = tile[TILE + cur], h2 = tile[2 * TILE + cur];
  float dyHz = h2 - tile[2 * TILE + ym];
  float dzHy = h1 - tile[TILE + zm];
  float dzHx = h0 - tile[zm];
  float dxHz = h2 - tile[2 * TILE + xm];
  float dxHy = h1 - tile[TILE + xm];
  float dyHx = h0 - tile[ym];
  float p0 = b[n + q] * psi[q] + a[n + q] * dyHz;
  float p1 = b[2*n + q] * psi[n + q] + a[2*n + q] * dzHy;
  float p2 = b[2*n + q] * psi[2*n + q] + a[2*n + q] * dzHx;
  float p3 = b[q] * psi[3*n + q] + a[q] * dxHz;
  float p4 = b[q] * psi[4*n + q] + a[q] * dxHy;
  float p5 = b[n + q] * psi[5*n + q] + a[n + q] * dyHx;
  psi_out[q]=p0; psi_out[n+q]=p1; psi_out[2*n+q]=p2;
  psi_out[3*n+q]=p3; psi_out[4*n+q]=p4; psi_out[5*n+q]=p5;
  float cx = (invk[n+q]*dyHz + p0) - (invk[2*n+q]*dzHy + p1);
  float cy = (invk[2*n+q]*dzHx + p2) - (invk[q]*dxHz + p3);
  float cz = (invk[q]*dxHy + p4) - (invk[n+q]*dyHx + p5);
  float se = sigma_e[q], ie = inv_eps[q];
  float f0 = 1.0f - c * se * eta0 * ie / 2.0f;
  float ev = f0 * E[q] + c * cx * ie; if (se != 0.0f) ev = ev / (1.0f + c * se * eta0 * ie / 2.0f);
  E_out[q] = ev; if (src != nullptr && k == src_z) E_out[q] += src[(time_step*3+0)*plane + i*ny+j];
  se = sigma_e[n+q]; ie = inv_eps[n+q];
  f0 = 1.0f - c * se * eta0 * ie / 2.0f;
  ev = f0 * E[n+q] + c * cy * ie; if (se != 0.0f) ev = ev / (1.0f + c * se * eta0 * ie / 2.0f);
  E_out[n+q] = ev; if (src != nullptr && k == src_z) E_out[n+q] += src[(time_step*3+1)*plane + i*ny+j];
  se = sigma_e[2*n+q]; ie = inv_eps[2*n+q];
  f0 = 1.0f - c * se * eta0 * ie / 2.0f;
  ev = f0 * E[2*n+q] + c * cz * ie; if (se != 0.0f) ev = ev / (1.0f + c * se * eta0 * ie / 2.0f);
  E_out[2*n+q] = ev; if (src != nullptr && k == src_z) E_out[2*n+q] += src[(time_step*3+2)*plane + i*ny+j];
}

__global__ void update_h_tiled_kernel(const float* __restrict__ E, const float* __restrict__ psi, const float* __restrict__ b,
                                      const float* __restrict__ a, const float* __restrict__ invk, const float* __restrict__ H,
                                      const float* __restrict__ inv_mu, const float* __restrict__ sigma_h,
                                      float* __restrict__ H_out, float* __restrict__ psi_out,
                                      const float* __restrict__ src, int src_z, int plane, int time_step,
                                      int nx, int ny, int nz, float c, float eta0) {
  constexpr int TX = 4, TY = 4, TZ = 8;
  constexpr int SX = TX + 1, SY = TY + 1, SZ = TZ + 1;
  constexpr int TILE = SX * SY * SZ;
  extern __shared__ float tile[];
  int tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  int nt = blockDim.x * blockDim.y * blockDim.z;
  for (int l = tid; l < TILE; l += nt) {
    int lx = l / (SY * SZ), rem = l % (SY * SZ);
    int ly = rem / SZ, lz = rem % SZ;
    int gi = periodic_index((int)blockIdx.x * TX + lx, nx);
    int gj = periodic_index((int)blockIdx.y * TY + ly, ny);
    int gk = (int)blockIdx.z * TZ + lz;
    bool valid_z = gk < nz;
    int qg = (gi * ny + gj) * nz + (valid_z ? gk : 0);
    tile[l] = valid_z ? E[qg] : 0.0f;
    tile[TILE + l] = valid_z ? E[nx * ny * nz + qg] : 0.0f;
    tile[2 * TILE + l] = valid_z ? E[2 * nx * ny * nz + qg] : 0.0f;
  }
  __syncthreads();
  int i = (int)blockIdx.x * TX + threadIdx.x;
  int j = (int)blockIdx.y * TY + threadIdx.y;
  int k = (int)blockIdx.z * TZ + threadIdx.z;
  if (i >= nx || j >= ny || k >= nz) return;
  int n = nx * ny * nz, q = (i * ny + j) * nz + k;
  int si = threadIdx.x, sj = threadIdx.y, sk = threadIdx.z;
  int cur = tile_index(si, sj, sk, SY, SZ);
  int xp = tile_index(si + 1, sj, sk, SY, SZ);
  int yp = tile_index(si, sj + 1, sk, SY, SZ);
  int zp = tile_index(si, sj, sk + 1, SY, SZ);
  float e0 = tile[cur], e1 = tile[TILE + cur], e2 = tile[2 * TILE + cur];
  float dyEz = tile[2 * TILE + yp] - e2;
  float dzEy = tile[TILE + zp] - e1;
  float dzEx = tile[zp] - e0;
  float dxEz = tile[2 * TILE + xp] - e2;
  float dxEy = tile[TILE + xp] - e1;
  float dyEx = tile[yp] - e0;
  float p0 = b[4*n+q] * psi[q] + a[4*n+q] * dyEz;
  float p1 = b[5*n+q] * psi[n+q] + a[5*n+q] * dzEy;
  float p2 = b[5*n+q] * psi[2*n+q] + a[5*n+q] * dzEx;
  float p3 = b[3*n+q] * psi[3*n+q] + a[3*n+q] * dxEz;
  float p4 = b[3*n+q] * psi[4*n+q] + a[3*n+q] * dxEy;
  float p5 = b[4*n+q] * psi[5*n+q] + a[4*n+q] * dyEx;
  psi_out[q]=p0; psi_out[n+q]=p1; psi_out[2*n+q]=p2;
  psi_out[3*n+q]=p3; psi_out[4*n+q]=p4; psi_out[5*n+q]=p5;
  float cx = (invk[n+q]*dyEz + p0) - (invk[2*n+q]*dzEy + p1);
  float cy = (invk[2*n+q]*dzEx + p2) - (invk[q]*dxEz + p3);
  float cz = (invk[q]*dxEy + p4) - (invk[n+q]*dyEx + p5);
  float sh = sigma_h[q], im = inv_mu[q];
  float f0 = 1.0f - c * sh / eta0 * im / 2.0f;
  float hv = f0 * H[q] - c * cx * im; if (sh != 0.0f) hv = hv / (1.0f + c * sh / eta0 * im / 2.0f);
  H_out[q] = hv; if (src != nullptr && k == src_z) H_out[q] += src[(time_step*3+0)*plane + i*ny+j];
  sh = sigma_h[n+q]; im = inv_mu[n+q];
  f0 = 1.0f - c * sh / eta0 * im / 2.0f;
  hv = f0 * H[n+q] - c * cy * im; if (sh != 0.0f) hv = hv / (1.0f + c * sh / eta0 * im / 2.0f);
  H_out[n+q] = hv; if (src != nullptr && k == src_z) H_out[n+q] += src[(time_step*3+1)*plane + i*ny+j];
  sh = sigma_h[2*n+q]; im = inv_mu[2*n+q];
  f0 = 1.0f - c * sh / eta0 * im / 2.0f;
  hv = f0 * H[2*n+q] - c * cz * im; if (sh != 0.0f) hv = hv / (1.0f + c * sh / eta0 * im / 2.0f);
  H_out[2*n+q] = hv; if (src != nullptr && k == src_z) H_out[2*n+q] += src[(time_step*3+2)*plane + i*ny+j];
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
  bool lossless = false, fast_detector = false, record_detector = false, tile3d = false;
  std::string checkpoint_prefix;
  std::string trace_output;
  int trace_i = -1, trace_j = -1, trace_k = -1;
  std::vector<const char*> positional;
  for (int ai = 1; ai < argc; ++ai) {
    if (std::strcmp(argv[ai], "--lossless") == 0) lossless = true;
    else if (std::strcmp(argv[ai], "--fast-detector") == 0) fast_detector = true;
    else if (std::strcmp(argv[ai], "--record-detector") == 0) record_detector = true;
    else if (std::strcmp(argv[ai], "--tile3d") == 0) tile3d = true;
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
    std::fprintf(stderr, "usage: %s input.bin output.bin [steps] [source.bin] [detector.bin] [--lossless] [--fast-detector|--record-detector] [--tile3d] [--checkpoint-prefix prefix] [--trace-cell i j k --trace-output path]\n", argv[0]);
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
  float *dEo,*dHo,*dpEo,*dpHo;
  auto alloc = [&](float** p, size_t bytes){ return cudaMalloc((void**)p, bytes); };
  CUDA_OK(alloc(&dE, E.size()*nf)); CUDA_OK(alloc(&dH,H.size()*nf)); CUDA_OK(alloc(&dpE,pE.size()*nf)); CUDA_OK(alloc(&dpH,pH.size()*nf));
  CUDA_OK(alloc(&da,a.size()*nf)); CUDA_OK(alloc(&db,b.size()*nf)); CUDA_OK(alloc(&dik,ik.size()*nf)); CUDA_OK(alloc(&die,ie.size()*nf)); CUDA_OK(alloc(&dim,im.size()*nf)); CUDA_OK(alloc(&dse,se.size()*nf)); CUDA_OK(alloc(&dsh,sh.size()*nf));
  CUDA_OK(alloc(&dEo,E.size()*nf)); CUDA_OK(alloc(&dHo,H.size()*nf)); CUDA_OK(alloc(&dpEo,pE.size()*nf)); CUDA_OK(alloc(&dpHo,pH.size()*nf));
  auto copy = [&](float* d, const std::vector<float>& x){ return cudaMemcpy(d,x.data(),x.size()*nf,cudaMemcpyHostToDevice); };
  CUDA_OK(copy(dE,E)); CUDA_OK(copy(dH,H)); CUDA_OK(copy(dpE,pE)); CUDA_OK(copy(dpH,pH)); CUDA_OK(copy(da,a)); CUDA_OK(copy(db,b)); CUDA_OK(copy(dik,ik)); CUDA_OK(copy(die,ie)); CUDA_OK(copy(dim,im)); CUDA_OK(copy(dse,se)); CUDA_OK(copy(dsh,sh));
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
  dim3 tile_block(4, 4, 8);
  dim3 tile_grid((nx + 3) / 4, (ny + 3) / 4, (nz + 7) / 8);
  constexpr size_t tile_shared_bytes = 3 * (5 * 5 * 9) * sizeof(float);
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
    if (tile3d) update_e_tiled_kernel<<<tile_grid,tile_block,tile_shared_bytes>>>(dH,dpE,db,da,dik,dE,die,dse,dEo,dpEo,dsrc_e,src_z,plane,it,nx,ny,nz,c,eta0);
    else if (use_lossless) update_e_lossless_kernel<<<blocks,threads>>>(dH,dpE,db,da,dik,dE,die,dEo,dpEo,dsrc_e,src_z,plane,it,nx,ny,nz,pml,zero_interior_psi,c);
    else update_e_kernel<<<blocks,threads,3*threads*sizeof(float)>>>(dH,dpE,db,da,dik,dE,die,dse,dEo,dpEo,dsrc_e,src_z,plane,it,nx,ny,nz,c,eta0);
    CUDA_OK(cudaGetLastError());
    std::swap(dE, dEo); std::swap(dpE, dpEo);
    if (tile3d) update_h_tiled_kernel<<<tile_grid,tile_block,tile_shared_bytes>>>(dE,dpH,db,da,dik,dH,dim,dsh,dHo,dpHo,dsrc_h,src_z,plane,it,nx,ny,nz,c,eta0);
    else if (use_lossless) update_h_lossless_kernel<<<blocks,threads>>>(dE,dpH,db,da,dik,dH,dHo,dpHo,dsrc_h,src_z,plane,it,nx,ny,nz,pml,zero_interior_psi,c);
    else update_h_kernel<<<blocks,threads,3*threads*sizeof(float)>>>(dE,dpH,db,da,dik,dH,dim,dsh,dHo,dpHo,dsrc_h,src_z,plane,it,nx,ny,nz,c,eta0);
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
  if (tile3d) std::fprintf(stderr, "tile3d=enabled block=4x4x8\n");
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
  cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaFree(dE); cudaFree(dH); cudaFree(dpE); cudaFree(dpH); cudaFree(da); cudaFree(db); cudaFree(dik); cudaFree(die); cudaFree(dim); cudaFree(dse); cudaFree(dsh); cudaFree(dEo); cudaFree(dHo); cudaFree(dpEo); cudaFree(dpHo); cudaFree(dsrc_e); cudaFree(dsrc_h); cudaFree(dphase); cudaFree(dphasor); cudaFree(dpartial); cudaFree(drecord); cudaFree(dtrace); return 0;
}
