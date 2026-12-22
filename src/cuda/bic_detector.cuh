#pragma once
#include "fdtd_kernels.cuh"
#include "pillar.cuh"

namespace bic {
constexpr int waves = 351;
constexpr int output_floats = waves*2*2;

// HOLO uses evenly spaced wavelengths in nm. Round frequency to float
// before multiplying by 2*pi, as in the original detector.
inline std::array<float,waves> angular_frequencies() {
  std::array<float,waves> values{};
  for (int w=0; w<waves; ++w) {
    double wavelength = (615. + w*(35./(waves-1)))*1.e-9;
    values[w] = float(2*pillar::pi)*float(pillar::speed/wavelength);
  }
  return values;
}

__global__ void timestamps(float* times, float dt, int first, int steps) {
  int t = blockIdx.x*blockDim.x + threadIdx.x;
  if (t < steps) times[t] = float(t+first)*dt;
}

inline void sample(const float* field, float* out, const float* times, const float* omega,
                   int z, int side, int nz, int step, bool planes, cudaStream_t stream) {
  const dim3 grid(2,waves);
  int threads = side == 40 ? 128 : 416;
  if (planes)
    plane_phasor_kernel<true,true><<<grid,threads,0,stream>>>(field,out,times,z,side,side,nz,step,omega);
  else
    plane_phasor_kernel<false,true><<<grid,threads,0,stream>>>(field,out,times,z,side,side,nz,step,omega);
}
} // namespace bic
