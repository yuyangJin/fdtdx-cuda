#pragma once

#include "fdtd_kernels.cuh"

// Kernel-level z-domain decomposition prototype. Each local allocation has
// one ghost plane at each end. The owned planes are local k=1..nz_owned and
// the caller exchanges the E/H ghost planes between half steps.
namespace domain_decomp {

// Component-major fields store one z line per (component, x, y), so a whole
// z plane is strided. Pack it into a contiguous buffer before peer transfer.
__global__ void pack_z_plane(const float* __restrict__ field,
                             float* __restrict__ packed, int plane, int nz_local,
                             int k) {
  const int q = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = 3 * plane;
  if (q >= count) return;
  const int component = q / plane;
  const int p = q - component * plane;
  packed[q] = field[(component * plane + p) * nz_local + k];
}

__global__ void unpack_z_plane(const float* __restrict__ packed,
                               float* __restrict__ field, int plane, int nz_local,
                               int k) {
  const int q = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = 3 * plane;
  if (q >= count) return;
  const int component = q / plane;
  const int p = q - component * plane;
  field[(component * plane + p) * nz_local + k] = packed[q];
}

// Plane-major local layout used by the communication prototype. Each cell is
// stored as [Ex,Ey,Ez] or [Hx,Hy,Hz], and cells in one z plane are contiguous.
// This makes one halo plane a contiguous 3*nx*ny float transfer.
template<bool Electric>
__global__ void update_interleaved_z_profile(
    const float* __restrict__ opposite, const float* __restrict__ psi_in,
    const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ E_in, const float* __restrict__ H_in,
    const unsigned char* __restrict__ material_id,
    float* __restrict__ field_out, float* __restrict__ psi_out,
    int nx, int ny, int nz_local, float c) {
  const int q = blockIdx.x * blockDim.x + threadIdx.x;
  const int plane = nx * ny;
  const int n = plane * nz_local;
  if (q >= n) return;
  const int k = q / plane;
  if (k == 0 || k == nz_local - 1) return;
  const int p = q - k * plane;
  const int i = p / ny;
  const int j = p - i * ny;
  const int im = prev_periodic(i, nx), jm = prev_periodic(j, ny);
  const int ip = next_periodic(i, nx), jp = next_periodic(j, ny);
  const int qm_i = k * plane + im * ny + j;
  const int qm_j = k * plane + i * ny + jm;
  const int qp_i = k * plane + ip * ny + j;
  const int qp_j = k * plane + i * ny + jp;
  const int qm_k = q - plane;
  const int qp_k = q + plane;
  if constexpr (Electric) {
    const float h0 = opposite[3 * q + 0], h1 = opposite[3 * q + 1], h2 = opposite[3 * q + 2];
    const float dyHz = h2 - opposite[3 * qm_j + 2];
    const float dzHy = h1 - opposite[3 * qm_k + 1];
    const float dzHx = h0 - opposite[3 * qm_k + 0];
    const float dxHz = h2 - opposite[3 * qm_i + 2];
    const float dxHy = h1 - opposite[3 * qm_i + 1];
    const float dyHx = h0 - opposite[3 * qm_j + 0];
    const int profile = 2 * nz_local + k;
    float p1 = 0.f, p2 = 0.f;
    if (a[profile] != 0.f) {
      p1 = b[profile] * psi_in[6 * q + 1] + a[profile] * dzHy;
      p2 = b[profile] * psi_in[6 * q + 2] + a[profile] * dzHx;
      psi_out[6 * q + 1] = p1;
      psi_out[6 * q + 2] = p2;
    }
    const float ie = c_inv_eps_values[material_id[q]];
    field_out[3 * q + 0] = E_in[3 * q + 0] + (c * ie) * (dyHz - (dzHy + p1));
    field_out[3 * q + 1] = E_in[3 * q + 1] + (c * ie) * ((dzHx + p2) - dxHz);
    field_out[3 * q + 2] = E_in[3 * q + 2] + (c * ie) * (dxHy - dyHx);
  } else {
    const float e0 = opposite[3 * q + 0], e1 = opposite[3 * q + 1], e2 = opposite[3 * q + 2];
    const float dyEz = opposite[3 * qp_j + 2] - e2;
    const float dzEy = opposite[3 * qp_k + 1] - e1;
    const float dzEx = opposite[3 * qp_k + 0] - e0;
    const float dxEz = opposite[3 * qp_i + 2] - e2;
    const float dxEy = opposite[3 * qp_i + 1] - e1;
    const float dyEx = opposite[3 * qp_j + 0] - e0;
    const int profile = 5 * nz_local + k;
    float p1 = 0.f, p2 = 0.f;
    if (a[profile] != 0.f) {
      p1 = b[profile] * psi_in[6 * q + 1] + a[profile] * dzEy;
      p2 = b[profile] * psi_in[6 * q + 2] + a[profile] * dzEx;
      psi_out[6 * q + 1] = p1;
      psi_out[6 * q + 2] = p2;
    }
    field_out[3 * q + 0] = H_in[3 * q + 0] - c * (dyEz - (dzEy + p1));
    field_out[3 * q + 1] = H_in[3 * q + 1] - c * ((dzEx + p2) - dxEz);
    field_out[3 * q + 2] = H_in[3 * q + 2] - c * (dxEy - dyEx);
  }
}

template<bool Electric>
__global__ void update_sparse_z_profile(
    const float* __restrict__ opposite, const float* __restrict__ psi_in,
    const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ E_in, const float* __restrict__ H_in,
    const unsigned char* __restrict__ material_id,
    float* __restrict__ field_out, float* __restrict__ psi_out,
    const float* __restrict__ source, int source_z_local, int source_step,
    int nx, int ny, int nz_local, float c, float eta0) {
  const int q = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = nx * ny * nz_local;
  if (q >= n) return;
  const int k = q % nz_local;
  // Ghost planes are read by the owned planes and are never updated here.
  if (k == 0 || k == nz_local - 1) return;
  const int t = q / nz_local;
  const int j = t % ny;
  const int i = t / ny;
  const int im = prev_periodic(i, nx), jm = prev_periodic(j, ny);
  const int ip = next_periodic(i, nx), jp = next_periodic(j, ny);
  const int qm_i = idx3(im, j, k, nx, ny, nz_local);
  const int qm_j = idx3(i, jm, k, nx, ny, nz_local);
  const int qp_i = idx3(ip, j, k, nx, ny, nz_local);
  const int qp_j = idx3(i, jp, k, nx, ny, nz_local);
  const int qm_k = q - 1;
  const int qp_k = q + 1;
  const int N = n;

  if constexpr (Electric) {
    const float h0 = opposite[q], h1 = opposite[N + q], h2 = opposite[2 * N + q];
    const float dyHz = h2 - opposite[2 * N + qm_j];
    const float dzHy = h1 - opposite[N + qm_k];
    const float dzHx = h0 - opposite[qm_k];
    const float dxHz = h2 - opposite[2 * N + qm_i];
    const float dxHy = h1 - opposite[N + qm_i];
    const float dyHx = h0 - opposite[qm_j];
    const int profile = 2 * nz_local + k;
    float p1 = 0.f, p2 = 0.f;
    if (a[profile] != 0.f) {
      p1 = b[profile] * psi_in[N + q] + a[profile] * dzHy;
      p2 = b[profile] * psi_in[2 * N + q] + a[profile] * dzHx;
      psi_out[N + q] = p1;
      psi_out[2 * N + q] = p2;
    }
    const float cx = dyHz - (dzHy + p1);
    const float cy = (dzHx + p2) - dxHz;
    const float cz = dxHy - dyHx;
    const float ie = c_inv_eps_values[material_id[q]];
    field_out[q] = E_in[q] + (c * ie) * cx;
    field_out[N + q] = E_in[N + q] + (c * ie) * cy;
    field_out[2 * N + q] = E_in[2 * N + q] + (c * ie) * cz;
    if (source != nullptr && k == source_z_local) {
      const int p = i * ny + j;
      field_out[q] += source[3 * source_step + 0 * nx * ny + p];
      field_out[N + q] += source[3 * source_step + 1 * nx * ny + p];
      field_out[2 * N + q] += source[3 * source_step + 2 * nx * ny + p];
    }
  } else {
    const float e0 = opposite[q], e1 = opposite[N + q], e2 = opposite[2 * N + q];
    const float dyEz = opposite[2 * N + qp_j] - e2;
    const float dzEy = opposite[N + qp_k] - e1;
    const float dzEx = opposite[qp_k] - e0;
    const float dxEz = opposite[2 * N + qp_i] - e2;
    const float dxEy = opposite[N + qp_i] - e1;
    const float dyEx = opposite[qp_j] - e0;
    const int profile = 5 * nz_local + k;
    float p1 = 0.f, p2 = 0.f;
    if (a[profile] != 0.f) {
      p1 = b[profile] * psi_in[N + q] + a[profile] * dzEy;
      p2 = b[profile] * psi_in[2 * N + q] + a[profile] * dzEx;
      psi_out[N + q] = p1;
      psi_out[2 * N + q] = p2;
    }
    const float cx = dyEz - (dzEy + p1);
    const float cy = (dzEx + p2) - dxEz;
    const float cz = dxEy - dyEx;
    field_out[q] = H_in[q] - c * cx;
    field_out[N + q] = H_in[N + q] - c * cy;
    field_out[2 * N + q] = H_in[2 * N + q] - c * cz;
    if (source != nullptr && k == source_z_local) {
      const int p = i * ny + j;
      field_out[q] += source[3 * source_step + 0 * nx * ny + p];
      field_out[N + q] += source[3 * source_step + 1 * nx * ny + p];
      field_out[2 * N + q] += source[3 * source_step + 2 * nx * ny + p];
    }
  }
}

}  // namespace domain_decomp
