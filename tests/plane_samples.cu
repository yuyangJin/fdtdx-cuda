#include "gaussian_plane.cuh"
#include <cstdio>
#include <vector>

int main() {
  constexpr int steps = 16784;
  auto spec = fdtdx_cuda::gaussian_plane(5e-9, 633e-9, .20, .99/std::sqrt(3.), 6400, .874773204f, 0);
  float* data = nullptr;
  std::vector<float> host(6*steps);
  if (cudaMalloc(&data, host.size()*sizeof(float))) return 1;
  fdtdx_cuda::generate_plane<<<(steps+255)/256,256>>>(spec,data,data+3*steps,steps);
  if (cudaMemcpy(host.data(), data, host.size()*sizeof(float), cudaMemcpyDeviceToHost)) return 1;
  cudaFree(data);
  return fwrite(host.data(),sizeof(float),host.size(),stdout) != host.size();
}
