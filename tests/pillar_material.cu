#include "pillar.cuh"
#include <iostream>
#include <vector>

#define CHECK(call) do { auto e = (call); if (e != cudaSuccess) { \
  std::cerr << cudaGetErrorString(e) << '\n'; return 1; } } while (0)

// Read only the four slices straddling the two vertical interfaces.
int main() {
  const auto table = pillar::Rectangle::inverse_permittivities();
  unsigned char* device;
  CHECK(cudaMalloc(&device, pillar::large.nx*pillar::large.ny*pillar::large.nz));
  int side;
  pillar::Rectangle rect;
  while (std::cin >> side >> rect.width_x_nm >> rect.width_y_nm) {
    const auto grid = side == 40 ? pillar::small : side == 80 ? pillar::medium : pillar::large;
    if (grid.nx != side) return 2;
    const int nz = grid.nz, n = side*side*nz;
    pillar::material<<<(n+255)/256,256>>>(device, grid, rect.coverage<pillar::large.nx>(side,side));
    CHECK(cudaGetLastError());
    std::vector<unsigned char> ids(side*side*2);
    for (int z : {2*nz/5, 3*nz/5}) {
      CHECK(cudaMemcpy2D(ids.data(), 2, device+z-1, nz, 2, side*side, cudaMemcpyDeviceToHost));
      for (auto id : ids)
        std::cout.write(reinterpret_cast<const char*>(&table.at(id)), sizeof(float));
    }
  }
  CHECK(cudaFree(device));
  return !std::cout;
}
