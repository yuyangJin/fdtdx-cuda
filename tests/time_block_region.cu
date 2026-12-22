// Exercise partially filled warps with nonzero CPML history at a slab cut.
#include "time_block.cuh"
#include <algorithm>
#include <fstream>

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  constexpr pillar::Grid g{9,8,97,4,3,60,29,5e-9};
  constexpr int n = g.nx*g.ny*g.nz;
  constexpr float c = 0.99f / 1.7320508075688772f;
  std::ifstream in(argv[1], std::ios::binary);
  Header shape{};
  in.read(reinterpret_cast<char*>(&shape),sizeof(shape));
  if (!in || shape.nx!=g.nx || shape.ny!=g.ny || shape.nz!=g.nz) return 1;
  std::vector<float> state(48*n);
  in.read(reinterpret_cast<char*>(state.data()),state.size()*sizeof(float));
  if (!in) return 1;
  float* fields;
  float* params;
  unsigned char* ids;
  CUDA_OK(cudaMalloc(&fields,18*n*sizeof(float)));
  CUDA_OK(cudaMemcpy(fields,state.data(),18*n*sizeof(float),cudaMemcpyHostToDevice));
  CUDA_OK(cudaMalloc(&ids,n));
  CUDA_OK(cudaMemset(ids,0,n));
  const float one = 1;
  CUDA_OK(cudaMemcpyToSymbol(c_inv_eps_values,&one,sizeof(one)));
  std::vector<float> profiles(12*g.nz+3*g.steps);
  for (int axis=0; axis<12; ++axis)
    std::copy_n(&state[(18+axis)*n],g.nz,&profiles[axis*g.nz]);
  CUDA_OK(cudaMalloc(&params,profiles.size()*sizeof(float)));
  CUDA_OK(cudaMemcpy(params,profiles.data(),profiles.size()*sizeof(float),cudaMemcpyHostToDevice));
  dim3 grid(g.ny/4,g.nx), block(32,4);
  for (int start=0; start<g.nz; start+=32) {
    for (int t=0; t<g.steps; ++t) {
      for (int half=0; half<2; ++half) {
        int lo = std::max(0,start-t-half);
        int hi = start+32 >= g.nz ? g.nz : start+32-t-half;
        if (half==0) {
          time_block::update<true><<<grid,block>>>(fields,fields+3*n,fields+6*n,
              ids,params,params+6*g.nz,params+12*g.nz,t,g,lo,hi,c);
        } else {
          time_block::update<false><<<grid,block>>>(fields+3*n,fields,fields+12*n,
              ids,params,params+6*g.nz,params+12*g.nz,t,g,lo,hi,c);
        }
        CUDA_OK(cudaGetLastError());
      }
    }
  }
  CUDA_OK(cudaMemcpy(state.data(),fields,18*n*sizeof(float),cudaMemcpyDeviceToHost));
  CUDA_OK(cudaFree(fields));
  CUDA_OK(cudaFree(params));
  CUDA_OK(cudaFree(ids));
  std::ofstream out(argv[2],std::ios::binary);
  out.write(reinterpret_cast<const char*>(&shape),sizeof(shape));
  out.write(reinterpret_cast<const char*>(state.data()),18*n*sizeof(float));
  out.close();
  return out ? 0 : 1;
}
