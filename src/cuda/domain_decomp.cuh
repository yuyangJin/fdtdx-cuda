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

template<int Components>
__global__ void restore_interleaved_components(const float* __restrict__ in,
                                               float* __restrict__ out,
                                               int plane, int nz) {
  const int n = plane * nz;
  const int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= Components * n) return;
  const int component = q / n;
  const int r = q - component * n;
  const int p = r / nz;
  const int k = r - p * nz;
  out[q] = in[Components * (k * plane + p) + component];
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
    // Match update_e_kernel's material_first=false order exactly. The
    // mathematically equivalent (c*ie)*curl form changes float32 rounding for
    // nonzero arbitrary initial fields.
    field_out[3 * q + 0] = E_in[3 * q + 0] + (c * (dyHz - (dzHy + p1))) * ie;
    field_out[3 * q + 1] = E_in[3 * q + 1] + (c * ((dzHx + p2) - dxHz)) * ie;
    field_out[3 * q + 2] = E_in[3 * q + 2] + (c * (dxHy - dyHx)) * ie;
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
    // Keep the multiplication order used by update_e_kernel when
    // material_first is false.  This matters for bitwise source-domain
    // comparisons once very small source-generated fields propagate.
    field_out[q] = E_in[q] + (c * cx) * ie;
    field_out[N + q] = E_in[N + q] + (c * cy) * ie;
    field_out[2 * N + q] = E_in[2 * N + q] + (c * cz) * ie;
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

// Correctness-only variant. Each GPU launches the same global q sequence as
// the full-domain kernel and maps an owned global z plane into local storage.
// The arithmetic is intentionally written in the same form as update_e_kernel
// and update_h_kernel. This is useful for isolating floating-point ordering
// from the communication layout before attempting a faster sparse launch.
template<bool Electric>
__global__ void update_global_q_sparse_z_profile(
    const float* __restrict__ opposite, const float* __restrict__ psi_in,
    const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ field_in, const unsigned char* __restrict__ material_id,
    float* __restrict__ field_out, float* __restrict__ psi_out,
    const float* __restrict__ source, int source_z, int source_step,
    int source_plane, int nx, int ny, int nz_global, int domain_offset,
    int owned, int nz_local, float c, bool compact_blocks = false) {
  const int plane = nx * ny;
  const int n_global = plane * nz_global;
  int q_global, p;
  if (compact_blocks) {
    p = blockIdx.y;
    const int local_k = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= plane || local_k >= owned) return;
    q_global = p * nz_global + domain_offset + local_k;
  } else {
    q_global = blockIdx.x * blockDim.x + threadIdx.x;
    if (q_global >= n_global) return;
    p = q_global / nz_global;
  }
  const int k = q_global % nz_global;
  if (k < domain_offset || k >= domain_offset + owned) return;
  const int i = p / ny, j = p - i * ny;
  const int lk = k - domain_offset + 1;
  const int q = p * nz_local + lk;
  const int N = plane * nz_local;
  const int im = prev_periodic(i, nx), jm = prev_periodic(j, ny);
  const int ip = next_periodic(i, nx), jp = next_periodic(j, ny);
  const int qm_i = (im * ny + j) * nz_local + lk;
  const int qm_j = (i * ny + jm) * nz_local + lk;
  const int qp_i = (ip * ny + j) * nz_local + lk;
  const int qp_j = (i * ny + jp) * nz_local + lk;
  const int qm_k = q - 1, qp_k = q + 1;
  if constexpr (Electric) {
    const float h0 = opposite[q], h1 = opposite[N + q], h2 = opposite[2 * N + q];
    const float dyHz = h2 - opposite[2 * N + qm_j];
    const float dzHy = h1 - opposite[N + qm_k];
    const float dzHx = h0 - opposite[qm_k];
    const float dxHz = h2 - opposite[2 * N + qm_i];
    const float dxHy = h1 - opposite[N + qm_i];
    const float dyHx = h0 - opposite[qm_j];
    const int profile = 2 * nz_local + lk;
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f;
    if (a[profile] != 0.0f) {
      p1 = b[profile] * psi_in[N + q] + a[profile] * dzHy;
      p2 = b[profile] * psi_in[2 * N + q] + a[profile] * dzHx;
      psi_out[N + q] = p1;
      psi_out[2 * N + q] = p2;
    }
    const float cx = (dyHz + p0) - (dzHy + p1);
    const float cy = (dzHx + p2) - (dxHz + p0);
    const float cz = (dxHy + p0) - (dyHx + p0);
    const float ie = c_inv_eps_values[material_id[q]];
    field_out[q] = field_in[q] + (c * cx) * ie;
    field_out[N + q] = field_in[N + q] + (c * cy) * ie;
    field_out[2 * N + q] = field_in[2 * N + q] + (c * cz) * ie;
    if (source != nullptr && k == source_z) {
      field_out[q] += source[(source_step * 3 + 0) * source_plane + p];
      field_out[N + q] += source[(source_step * 3 + 1) * source_plane + p];
      field_out[2 * N + q] += source[(source_step * 3 + 2) * source_plane + p];
    }
  } else {
    const float e0 = opposite[q], e1 = opposite[N + q], e2 = opposite[2 * N + q];
    const float dyEz = opposite[2 * N + qp_j] - e2;
    const float dzEy = opposite[N + qp_k] - e1;
    const float dzEx = opposite[qp_k] - e0;
    const float dxEz = opposite[2 * N + qp_i] - e2;
    const float dxEy = opposite[N + qp_i] - e1;
    const float dyEx = opposite[qp_j] - e0;
    const int profile = 5 * nz_local + lk;
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f;
    if (a[profile] != 0.0f) {
      p1 = b[profile] * psi_in[N + q] + a[profile] * dzEy;
      p2 = b[profile] * psi_in[2 * N + q] + a[profile] * dzEx;
      psi_out[N + q] = p1;
      psi_out[2 * N + q] = p2;
    }
    const float cx = (dyEz + p0) - (dzEy + p1);
    const float cy = (dzEx + p2) - (dxEz + p0);
    const float cz = (dxEy + p0) - (dyEx + p0);
    field_out[q] = field_in[q] - c * cx;
    field_out[N + q] = field_in[N + q] - c * cy;
    field_out[2 * N + q] = field_in[2 * N + q] - c * cz;
    if (source != nullptr && k == source_z) {
      field_out[q] += source[(source_step * 3 + 0) * source_plane + p];
      field_out[N + q] += source[(source_step * 3 + 1) * source_plane + p];
      field_out[2 * N + q] += source[(source_step * 3 + 2) * source_plane + p];
    }
  }
}

// Plane-major counterpart of the global-q kernel. The local field layout is
// [z][x,y][component], so one halo plane is contiguous and can be transferred
// with one peer copy. The curl expressions intentionally match the component-
// major global-q kernel above.
template<bool Electric>
__global__ void update_global_q_interleaved_z_profile(
    const float* __restrict__ opposite, const float* __restrict__ psi_in,
    const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ field_in, const unsigned char* __restrict__ material_id,
    float* __restrict__ field_out, float* __restrict__ psi_out,
    const float* __restrict__ source, int source_z, int source_step,
    int source_plane, int nx, int ny, int nz_global, int domain_offset,
    int owned, int nz_local, float c) {
  const int plane = nx * ny;
  const int local_cell = blockIdx.x * blockDim.x + threadIdx.x;
  const int owned_cells = plane * owned;
  if (local_cell >= owned_cells) return;
  const int owned_k = local_cell / plane;
  const int p = local_cell - owned_k * plane;
  const int lk = owned_k + 1;
  const int gk = domain_offset + owned_k;
  const int q = lk * plane + p;
  const int im = prev_periodic(p / ny, nx), jm = prev_periodic(p % ny, ny);
  const int ip = next_periodic(p / ny, nx), jp = next_periodic(p % ny, ny);
  const int i = p / ny, j = p - i * ny;
  const int qm_i = lk * plane + im * ny + j;
  const int qm_j = lk * plane + i * ny + jm;
  const int qp_i = lk * plane + ip * ny + j;
  const int qp_j = lk * plane + i * ny + jp;
  const int qm_k = (lk - 1) * plane + p;
  const int qp_k = (lk + 1) * plane + p;
  if constexpr (Electric) {
    const float h0 = opposite[3 * q + 0], h1 = opposite[3 * q + 1], h2 = opposite[3 * q + 2];
    const float dyHz = h2 - opposite[3 * qm_j + 2];
    const float dzHy = h1 - opposite[3 * qm_k + 1];
    const float dzHx = h0 - opposite[3 * qm_k + 0];
    const float dxHz = h2 - opposite[3 * qm_i + 2];
    const float dxHy = h1 - opposite[3 * qm_i + 1];
    const float dyHx = h0 - opposite[3 * qm_j + 0];
    const int profile = 2 * nz_local + lk;
    // In the z-profile path the x/y CPML coefficients are zero, so their
    // recurrence is psi_out = psi_in. Preserve those four auxiliary values
    // for arbitrary nonzero initial states instead of relying on zero-init.
    const float p0 = psi_in[6 * q + 0];
    float p1 = b[profile] * psi_in[6 * q + 1] + a[profile] * dzHy;
    float p2 = b[profile] * psi_in[6 * q + 2] + a[profile] * dzHx;
    const float p3 = psi_in[6 * q + 3];
    const float p4 = psi_in[6 * q + 4];
    const float p5 = psi_in[6 * q + 5];
    psi_out[6 * q + 1] = p1;
    psi_out[6 * q + 2] = p2;
    psi_out[6 * q + 0] = p0;
    psi_out[6 * q + 3] = p3;
    psi_out[6 * q + 4] = p4;
    psi_out[6 * q + 5] = p5;
    const float cx = (dyHz + p0) - (dzHy + p1);
    const float cy = (dzHx + p2) - (dxHz + p3);
    const float cz = (dxHy + p4) - (dyHx + p5);
    const float ie = c_inv_eps_values[material_id[q]];
    field_out[3 * q + 0] = field_in[3 * q + 0] + (c * cx) * ie;
    field_out[3 * q + 1] = field_in[3 * q + 1] + (c * cy) * ie;
    field_out[3 * q + 2] = field_in[3 * q + 2] + (c * cz) * ie;
    if (source != nullptr && gk == source_z) {
      field_out[3 * q + 0] += source[(source_step * 3 + 0) * source_plane + p];
      field_out[3 * q + 1] += source[(source_step * 3 + 1) * source_plane + p];
      field_out[3 * q + 2] += source[(source_step * 3 + 2) * source_plane + p];
    }
  } else {
    const float e0 = opposite[3 * q + 0], e1 = opposite[3 * q + 1], e2 = opposite[3 * q + 2];
    const float dyEz = opposite[3 * qp_j + 2] - e2;
    const float dzEy = opposite[3 * qp_k + 1] - e1;
    const float dzEx = opposite[3 * qp_k + 0] - e0;
    const float dxEz = opposite[3 * qp_i + 2] - e2;
    const float dxEy = opposite[3 * qp_i + 1] - e1;
    const float dyEx = opposite[3 * qp_j + 0] - e0;
    const int profile = 5 * nz_local + lk;
    // See the electric update above. Components without a z-profile CPML
    // term still have b=1 and must carry arbitrary input memory forward.
    const float p0 = psi_in[6 * q + 0];
    float p1 = b[profile] * psi_in[6 * q + 1] + a[profile] * dzEy;
    float p2 = b[profile] * psi_in[6 * q + 2] + a[profile] * dzEx;
    const float p3 = psi_in[6 * q + 3];
    const float p4 = psi_in[6 * q + 4];
    const float p5 = psi_in[6 * q + 5];
    psi_out[6 * q + 1] = p1;
    psi_out[6 * q + 2] = p2;
    psi_out[6 * q + 0] = p0;
    psi_out[6 * q + 3] = p3;
    psi_out[6 * q + 4] = p4;
    psi_out[6 * q + 5] = p5;
    const float cx = (dyEz + p0) - (dzEy + p1);
    const float cy = (dzEx + p2) - (dxEz + p3);
    const float cz = (dxEy + p4) - (dyEx + p5);
    field_out[3 * q + 0] = field_in[3 * q + 0] - c * cx;
    field_out[3 * q + 1] = field_in[3 * q + 1] - c * cy;
    field_out[3 * q + 2] = field_in[3 * q + 2] - c * cz;
    if (source != nullptr && gk == source_z) {
      field_out[3 * q + 0] += source[(source_step * 3 + 0) * source_plane + p];
      field_out[3 * q + 1] += source[(source_step * 3 + 1) * source_plane + p];
      field_out[3 * q + 2] += source[(source_step * 3 + 2) * source_plane + p];
    }
  }
}

// x-y tiled variant of the plane-major domain kernel. A block covers an
// 8-by-16 tile in one z plane and stages the one-cell x/y halo in shared
// memory. The arithmetic below intentionally follows the global-q kernel in
// the same expression order. Only the location of the horizontal reads
// changes.
template<bool Electric>
__global__ void update_global_q_interleaved_xy_tile(
    const float* __restrict__ opposite, const float* __restrict__ psi_in,
    const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ field_in, const unsigned char* __restrict__ material_id,
    float* __restrict__ field_out, float* __restrict__ psi_out,
    const float* __restrict__ source, int source_z, int source_step,
    int source_plane, int nx, int ny, int nz_global, int domain_offset,
    int owned, int nz_local, float c) {
  constexpr int tile_x = 8;
  constexpr int tile_y = 16;
  constexpr int shared_y = tile_y + 2;
  constexpr int shared_cells = (tile_x + 2) * (tile_y + 2);
  __shared__ float tile[shared_cells * 3];

  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int threads = blockDim.x * blockDim.y;
  const int plane = nx * ny;
  for (int s = tid; s < shared_cells; s += threads) {
    const int si = s / shared_y;
    const int sj = s - si * shared_y;
    int gi = static_cast<int>(blockIdx.y) * tile_x + si - 1;
    int gj = static_cast<int>(blockIdx.x) * tile_y + sj - 1;
    gi %= nx;
    gj %= ny;
    if (gi < 0) gi += nx;
    if (gj < 0) gj += ny;
    const int q = (static_cast<int>(blockIdx.z) + 1) * plane + gi * ny + gj;
    const int shared_q = (si * shared_y + sj) * 3;
    tile[shared_q + 0] = opposite[3 * q + 0];
    tile[shared_q + 1] = opposite[3 * q + 1];
    tile[shared_q + 2] = opposite[3 * q + 2];
  }
  __syncthreads();

  const int i = static_cast<int>(blockIdx.y) * tile_x + threadIdx.y;
  const int j = static_cast<int>(blockIdx.x) * tile_y + threadIdx.x;
  if (i >= nx || j >= ny || blockIdx.z >= static_cast<unsigned int>(owned)) return;
  const int lk = static_cast<int>(blockIdx.z) + 1;
  const int p = i * ny + j;
  const int q = lk * plane + p;
  const int center = ((threadIdx.y + 1) * shared_y + threadIdx.x + 1) * 3;
  const int xm = (threadIdx.y * shared_y + threadIdx.x + 1) * 3;
  const int xp = ((threadIdx.y + 2) * shared_y + threadIdx.x + 1) * 3;
  const int ym = ((threadIdx.y + 1) * shared_y + threadIdx.x) * 3;
  const int yp = ((threadIdx.y + 1) * shared_y + threadIdx.x + 2) * 3;
  const int qm_k = q - plane;
  const int qp_k = q + plane;
  if constexpr (Electric) {
    const float h0 = tile[center + 0], h1 = tile[center + 1], h2 = tile[center + 2];
    const float dyHz = h2 - tile[ym + 2];
    const float dzHy = h1 - opposite[3 * qm_k + 1];
    const float dzHx = h0 - opposite[3 * qm_k + 0];
    const float dxHz = h2 - tile[xm + 2];
    const float dxHy = h1 - tile[xm + 1];
    const float dyHx = h0 - tile[ym + 0];
    const int profile = 2 * nz_local + lk;
    const float p0 = psi_in[6 * q + 0];
    const float p1 = b[profile] * psi_in[6 * q + 1] + a[profile] * dzHy;
    const float p2 = b[profile] * psi_in[6 * q + 2] + a[profile] * dzHx;
    const float p3 = psi_in[6 * q + 3];
    const float p4 = psi_in[6 * q + 4];
    const float p5 = psi_in[6 * q + 5];
    psi_out[6 * q + 0] = p0;
    psi_out[6 * q + 1] = p1;
    psi_out[6 * q + 2] = p2;
    psi_out[6 * q + 3] = p3;
    psi_out[6 * q + 4] = p4;
    psi_out[6 * q + 5] = p5;
    const float cx = (dyHz + p0) - (dzHy + p1);
    const float cy = (dzHx + p2) - (dxHz + p3);
    const float cz = (dxHy + p4) - (dyHx + p5);
    const float ie = c_inv_eps_values[material_id[q]];
    field_out[3 * q + 0] = field_in[3 * q + 0] + (c * cx) * ie;
    field_out[3 * q + 1] = field_in[3 * q + 1] + (c * cy) * ie;
    field_out[3 * q + 2] = field_in[3 * q + 2] + (c * cz) * ie;
    if (source != nullptr && domain_offset + static_cast<int>(blockIdx.z) == source_z) {
      field_out[3 * q + 0] += source[(source_step * 3 + 0) * source_plane + p];
      field_out[3 * q + 1] += source[(source_step * 3 + 1) * source_plane + p];
      field_out[3 * q + 2] += source[(source_step * 3 + 2) * source_plane + p];
    }
  } else {
    const float e0 = tile[center + 0], e1 = tile[center + 1], e2 = tile[center + 2];
    const float dyEz = tile[yp + 2] - e2;
    const float dzEy = opposite[3 * qp_k + 1] - e1;
    const float dzEx = opposite[3 * qp_k + 0] - e0;
    const float dxEz = tile[xp + 2] - e2;
    const float dxEy = tile[xp + 1] - e1;
    const float dyEx = tile[yp + 0] - e0;
    const int profile = 5 * nz_local + lk;
    const float p0 = psi_in[6 * q + 0];
    const float p1 = b[profile] * psi_in[6 * q + 1] + a[profile] * dzEy;
    const float p2 = b[profile] * psi_in[6 * q + 2] + a[profile] * dzEx;
    const float p3 = psi_in[6 * q + 3];
    const float p4 = psi_in[6 * q + 4];
    const float p5 = psi_in[6 * q + 5];
    psi_out[6 * q + 0] = p0;
    psi_out[6 * q + 1] = p1;
    psi_out[6 * q + 2] = p2;
    psi_out[6 * q + 3] = p3;
    psi_out[6 * q + 4] = p4;
    psi_out[6 * q + 5] = p5;
    const float cx = (dyEz + p0) - (dzEy + p1);
    const float cy = (dzEx + p2) - (dxEz + p3);
    const float cz = (dxEy + p4) - (dyEx + p5);
    field_out[3 * q + 0] = field_in[3 * q + 0] - c * cx;
    field_out[3 * q + 1] = field_in[3 * q + 1] - c * cy;
    field_out[3 * q + 2] = field_in[3 * q + 2] - c * cz;
    if (source != nullptr && domain_offset + static_cast<int>(blockIdx.z) == source_z) {
      field_out[3 * q + 0] += source[(source_step * 3 + 0) * source_plane + p];
      field_out[3 * q + 1] += source[(source_step * 3 + 1) * source_plane + p];
      field_out[3 * q + 2] += source[(source_step * 3 + 2) * source_plane + p];
    }
  }
}

}  // namespace domain_decomp
