// Exercise partially filled warps with nonzero CPML history at a slab cut.
#include "time_block.cuh"
#include <algorithm>
#include <fstream>

template<int Side>
int run(char** argv) {
  constexpr bool Planes = Side != 0;
  constexpr int width = Side == 40 ? 97 : Side == 160 ? 24 : 32;
  constexpr pillar::Grid g{Planes ? 8 : 9, Planes ? Side : 8,97,4,3,60,29,5e-9};
  constexpr int n = g.nx*g.ny*g.nz;
  constexpr float c = 0.99f / 1.7320508075688772f;
  std::ifstream in(argv[1], std::ios::binary);
  Header shape{};
  in.read(reinterpret_cast<char*>(&shape),sizeof(shape));
  if (!in || shape.nx!=g.nx || shape.ny!=g.ny || shape.nz!=g.nz) return 1;
  std::vector<float> state(48*n);
  in.read(reinterpret_cast<char*>(state.data()),state.size()*sizeof(float));
  if (!in) return 1;
  if (Planes) {
    const auto input = state;
    for (int c=0; c<18; ++c)
      for (int q=0; q<n; ++q)
        state[c*n+(q%g.nz)*g.nx*g.ny+q/g.nz] = input[c*n+q];
  }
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
  if (Planes) {
    constexpr int threads = Side == 40 ? 160 : Side == 80 ? 640 : 128;
    grid = dim3(g.nx*g.ny/threads);
    block = dim3(threads);
  }
  for (int start=0; start<g.nz; start+=width) {
    for (int t=0; t<g.steps; ++t) {
      for (int half=0; half<2; ++half) {
        int lo = std::max(0,start-t-half);
        int hi = start+width >= g.nz ? g.nz : start+width-t-half;
        if (Planes) grid.z = hi-lo;
        if (half==0) {
          time_block::update<true,Side><<<grid,block>>>(fields,fields+3*n,fields+6*n,
              ids,params,params+6*g.nz,params+12*g.nz,t,g,lo,hi,c);
        } else {
          time_block::update<false,Side><<<grid,block>>>(fields+3*n,fields,fields+12*n,
              ids,params,params+6*g.nz,params+12*g.nz,t,g,lo,hi,c);
        }
        CUDA_OK(cudaGetLastError());
      }
    }
  }
  if (Planes) {
    float* scratch;
    CUDA_OK(cudaMalloc(&scratch,n*sizeof(float)));
    for (int c=0; c<18; ++c) {
      time_block::restore<<<(n+255)/256,256>>>(scratch,fields+c*n,g.nx*g.ny,g.nz);
      CUDA_OK(cudaGetLastError());
      CUDA_OK(cudaMemcpy(state.data()+c*n,scratch,n*sizeof(float),cudaMemcpyDeviceToHost));
    }
    CUDA_OK(cudaFree(scratch));
  } else {
    CUDA_OK(cudaMemcpy(state.data(),fields,18*n*sizeof(float),cudaMemcpyDeviceToHost));
  }
  CUDA_OK(cudaFree(fields));
  CUDA_OK(cudaFree(params));
  CUDA_OK(cudaFree(ids));
  std::ofstream out(argv[2],std::ios::binary);
  out.write(reinterpret_cast<const char*>(&shape),sizeof(shape));
  out.write(reinterpret_cast<const char*>(state.data()),18*n*sizeof(float));
  out.close();
  return out ? 0 : 1;
}

int main(int argc, char** argv) {
  if (argc == 3) return run<0>(argv);
  if (argc == 4 && !std::strcmp(argv[3],"small")) return run<40>(argv);
  if (argc == 4 && !std::strcmp(argv[3],"planes")) return run<80>(argv);
  if (argc == 4 && !std::strcmp(argv[3],"large")) return run<160>(argv);
  return 2;
}
