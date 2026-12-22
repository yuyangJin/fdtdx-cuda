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

// One sample per transverse point and component, before either E plane changes.
template<int Side>
__global__ void snapshot(const float* field, float* samples, int z, int nz, int local) {
  constexpr int area = Side*Side;
  const int p = blockIdx.x*blockDim.x + threadIdx.x, component = blockIdx.y;
  if (p >= area) return;
  field += (component*nz+z)*area;
  const int prev = component ? (p%Side ? p-1 : p+Side-1)
                             : (p>=Side ? p-Side : p+area-Side);
  samples[(2*local+component)*area+p] = detector_sample(field,p,prev,z,nz,area);
}

__global__ void accumulate_steps(const float* partial, float* output, int count) {
  const int q = blockIdx.x*blockDim.x+threadIdx.x;
  if (q >= output_floats) return;
  float value = output[q];
  for (int t=0; t<count; ++t) value += partial[t*output_floats+q];
  output[q] = value;
}

// Each block shares one interpolation across adjacent wavelengths. Keep the
// original per-lane sequence of multiply/add operations and both shuffle trees.
template<int Side, int Group, bool Batch = false>
__global__ void grouped_plane(const float* field, float* out, const float* times,
                              const float* omega, int z, int nz, int step) {
  static_assert(waves % Group == 0);
  constexpr int area = Side*Side, threads = Side == 40 ? 128 : 416;
  __shared__ float2 sums[Group][threads/32];
  const int tid = threadIdx.x, component = blockIdx.x, first = blockIdx.y*Group;
  if (Batch) {
    step += blockIdx.z;
    field += (2*blockIdx.z+component)*area;
    out += blockIdx.z*output_floats;
  } else field += (component*nz + z)*area;
  float2 phase[Group], acc[Group] = {};
  #pragma unroll
  for (int w=0; w<Group; ++w)
    sincosf(times[step]*omega[first+w], &phase[w].y, &phase[w].x);
  #pragma unroll
  for (int base=0; base<area; base+=threads) {
    const int p = tid+base;
    if (p < area) {
      const int prev = component ? (p%Side ? p-1 : p+Side-1)
                                 : (p>=Side ? p-Side : p+area-Side);
      const float v = Batch ? field[p] : detector_sample(field,p,prev,z,nz,area);
      #pragma unroll
      for (int w=0; w<Group; ++w) {
        acc[w].x += v*phase[w].x;
        acc[w].y += v*phase[w].y;
      }
    }
  }
  #pragma unroll
  for (int w=0; w<Group; ++w) {
    const float2 sum = sum_complex_warp(acc[w]);
    if (tid%32 == 0) sums[w][tid/32] = sum;
  }
  __syncthreads();
  if (tid < 32) {
    #pragma unroll
    for (int w=0; w<Group; ++w) {
      float2 sum = sum_complex_warp(tid < threads/32 ? sums[w][tid] : make_float2(0,0));
      if (tid == 0) {
        const int q = 4*(first+w)+2*component;
        if (Batch) {
          out[q] = sum.x*(1.f/area);
          out[q+1] = sum.y*(1.f/area);
        } else {
          out[q] += sum.x*(1.f/area);
          out[q+1] += sum.y*(1.f/area);
        }
      }
    }
  }
}

template<int Side, int Group = 3>
inline cudaError_t finish_batch(const float* samples, float* partial, float* output,
                                const float* times, const float* omega, int base,
                                int count, cudaStream_t stream) {
  constexpr int threads = Side == 40 ? 128 : 416;
  grouped_plane<Side,Group,true><<<dim3(2,waves/Group,count),threads,0,stream>>>(
      samples,partial,times,omega,0,0,base);
  if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
  accumulate_steps<<<(output_floats+127)/128,128,0,stream>>>(partial,output,count);
  return cudaGetLastError();
}

template<int Group>
inline void grouped_sample(const float* field, float* out, const float* times, const float* omega,
                           int z, int side, int nz, int step, cudaStream_t stream) {
  const dim3 grid(2,waves/Group);
  if (side == 40)
    grouped_plane<40,Group><<<grid,128,0,stream>>>(field,out,times,omega,z,nz,step);
  else
    grouped_plane<80,Group><<<grid,416,0,stream>>>(field,out,times,omega,z,nz,step);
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
