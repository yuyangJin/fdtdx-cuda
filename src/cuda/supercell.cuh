#pragma once
#include "fdtd_kernels.cuh"
#include "pillar.cuh"

namespace supercell {
constexpr int repeats = 8;
constexpr int side = pillar::small.nx;
constexpr int nz = pillar::small.nz;
constexpr int width = side * repeats;
constexpr int samples = width * width;

// The full plane reduction forms 256 consecutive 400-point sums. Every
// 32 groups the x coordinate advances one period, so only 32 are distinct.
static_assert(32 * 400 == side * width && samples == 256 * 400);
__global__ void detector(const float* e, float* ph, const float* phase, int step) {
  __shared__ float2 partial[32];
  const int component = blockIdx.x;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const float* field = e + component * side * side * nz;
  float2 acc = {0, 0};
  for (int k = lane; k < 400; k += 32) {
    int p = warp * 400 + k;
    int x = p / width, y = p % side;
    int prev = component ? x*side + prev_periodic(y, side) : prev_periodic(x, side)*side + y;
    float v = detector_sample(field, (x*side+y)*nz + pillar::small.monitor_z,
                              prev*nz + pillar::small.monitor_z, pillar::small.monitor_z, nz);
    acc.x += v * phase[2*step];
    acc.y += v * phase[2*step+1];
  }
  acc = sum_complex_warp(acc);
  if (lane == 0) partial[warp] = acc;
  __syncthreads();
  if (warp == 0) {
    // Preserve the sequential additions of the eight equal contributions.
    float2 total = {0,0};
    for (int i = 0; i < repeats; ++i) {
      total.x += partial[lane].x;
      total.y += partial[lane].y;
    }
    total = sum_complex_warp(total);
    if (lane == 0) {
      ph[2*component] += total.x * (1.f / samples);
      ph[2*component+1] += total.y * (1.f / samples);
    }
  }
}

// Materialize all 18 components on device before stopping the simulation timer.
constexpr int volume = samples*nz;
constexpr int values = 18*volume;
__global__ void expand(float* output, const float* e, const float* h,
                       const float* pe, const float* ph) {
  int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= values) return;
  int c = q / volume;
  int i = (q / (nz*width)) % side;
  int j = (q / nz) % side;
  int offset = (i*side+j)*nz + q%nz;
  const float* data = c < 3 ? e : c < 6 ? h : c < 12 ? pe : ph;
  int local = c < 6 ? c%3 : c%6;
  output[q] = data[local*side*side*nz + offset];
}

inline bool write(const char* path, const float* expanded, std::string* error) {
  std::ofstream out(path, std::ios::binary);
  const Header shape{width, width, nz};
  out.write(reinterpret_cast<const char*>(&shape), sizeof(shape));
  std::vector<float> buffer(1<<22);
  for (size_t base = 0; base < values; base += buffer.size()) {
    size_t bytes = std::min(buffer.size(), values-base)*sizeof(float);
    auto rc = cudaMemcpy(buffer.data(), expanded+base, bytes, cudaMemcpyDeviceToHost);
    if (rc != cudaSuccess) {
      *error = cudaGetErrorString(rc);
      return false;
    }
    out.write(reinterpret_cast<const char*>(buffer.data()), bytes);
  }
  out.close();
  if (!out) *error = "failed to write XL state";
  return bool(out);
}
} // namespace supercell
