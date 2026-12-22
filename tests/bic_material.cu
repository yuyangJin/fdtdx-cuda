#include "bic.cuh"
#include "fdtd_kernels.cuh"
#include <iostream>

int main() {
  constexpr int max_side = 80;
  unsigned char *mask, *ids;
  CUDA_OK(cudaMalloc(&mask,max_side*max_side));
  CUDA_OK(cudaMalloc(&ids,max_side*max_side*540));
  if (bic::build_material(ids,mask,41,bic::make_bars(),false,nullptr) != cudaErrorInvalidValue)
    return 1;
  try {
    bic::make_bars(0,-1,320);
    return 1;
  } catch (const std::invalid_argument&) {}
  cudaEvent_t start, stop;
  CUDA_OK(cudaEventCreate(&start));
  CUDA_OK(cudaEventCreate(&stop));
  const auto table = pillar::Rectangle::inverse_permittivities();
  int side;
  double tilt, width, length;
  while (std::cin >> side >> tilt >> width >> length) {
    if (side != 40 && side != 80) return 1;
    const auto bars = bic::make_bars(tilt,width,length);
    const int area = side*side, nz = 27*side/4, n = area*nz;
    std::vector<unsigned char> host(n);
    std::vector<float> inv(n);
    for (bool planes : {false,true}) {
      CUDA_OK(cudaEventRecord(start));
      CUDA_OK(bic::build_material(ids,mask,side,bars,planes,nullptr));
      CUDA_OK(cudaEventRecord(stop));
      CUDA_OK(cudaEventSynchronize(stop));
      float ms;
      CUDA_OK(cudaEventElapsedTime(&ms,start,stop));
      std::cerr << "side=" << side << " planes=" << planes << " material_ms=" << ms << '\n';
      CUDA_OK(cudaMemcpy(host.data(),ids,n,cudaMemcpyDeviceToHost));
      for (int q=0; q<n; ++q)
        inv[q] = table.at(host[planes ? (q%nz)*area+q/nz : q]);
      std::cout.write(reinterpret_cast<const char*>(inv.data()),n*sizeof(float));
    }
  }
  CUDA_OK(cudaEventDestroy(start));
  CUDA_OK(cudaEventDestroy(stop));
  CUDA_OK(cudaFree(mask));
  CUDA_OK(cudaFree(ids));
  return !std::cout;
}
