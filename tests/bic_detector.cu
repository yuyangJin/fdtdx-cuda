#include "bic_empty.cuh"

int main(int argc, char** argv) {
  if (argc != 6) return 2;
  const int side = std::atoi(argv[1]), first = std::atoi(argv[2]), steps = std::atoi(argv[3]);
  const std::string prefix = argv[4];
  const bool planes = std::string(argv[5]) == "zxy";
  if ((side != 40 && side != 80) || steps <= 0 || first < 0) return 2;
  const int area = side*side;
  std::vector<float> data(6*area), field(data.size());
  std::ifstream in(prefix+".in",std::ios::binary);
  if (!in.read((char*)data.data(),data.size()*sizeof(float))) return 1;
  for (int q=0; q<6*area; ++q)
    field[planes ? q/(2*area)*2*area + q%2*area + q/2%area : q] = data[q];
  float *device_e, *out, *times, *omega;
  const auto freq = bic::angular_frequencies();
  std::array<float,bic::output_floats> result{};
  CUDA_OK(cudaMalloc(&device_e,field.size()*sizeof(float)));
  CUDA_OK(cudaMemcpy(device_e,field.data(),field.size()*sizeof(float),cudaMemcpyHostToDevice));
  CUDA_OK(cudaMalloc(&out,sizeof(result)));
  CUDA_OK(cudaMemset(out,0,sizeof(result)));
  CUDA_OK(cudaMalloc(&omega,sizeof(freq)));
  CUDA_OK(cudaMemcpy(omega,freq.data(),sizeof(freq),cudaMemcpyHostToDevice));
  CUDA_OK(cudaMalloc(&times,steps*sizeof(float)));
  const float dt = float(.99/std::sqrt(3.)*(400.e-9/side)/pillar::speed);
  bic::timestamps<<<(steps+127)/128,128>>>(times,dt,first,steps);
  CUDA_OK(cudaGetLastError());
  if (std::string(argv[5]) == "uniform") {
    float* trace;
    float2* tile;
    CUDA_OK(cudaMalloc(&trace,steps*sizeof(float)));
    CUDA_OK(cudaMalloc(&tile,steps*bic::waves*sizeof(float2)));
    for (int pol=0;pol<2;++pol) {
      float u=data[2*area*pol], v=data[2*area*pol+1];
      std::vector<float> samples(steps,(u+u+v+v)*.25f);
      CUDA_OK(cudaMemcpy(trace,samples.data(),steps*sizeof(float),cudaMemcpyHostToDevice));
      int blocks = (steps*bic::waves+127)/128;
      if (side == 40) bic::empty_phases<true><<<blocks,128>>>(trace,times,omega,tile,steps);
      else bic::empty_phases<false><<<blocks,128>>>(trace,times,omega,tile,steps);
      CUDA_OK(cudaGetLastError());
      bic::accumulate_empty<<<(bic::waves+31)/32,32>>>(tile,out,steps,pol);
      CUDA_OK(cudaGetLastError());
    }
    CUDA_OK(cudaFree(trace));
    CUDA_OK(cudaFree(tile));
  } else for (int t=0;t<steps;++t) {
    bic::sample(device_e,out,times,omega,0,side,2,t,planes,nullptr);
    CUDA_OK(cudaGetLastError());
  }
  CUDA_OK(cudaMemcpy(result.data(),out,sizeof(result),cudaMemcpyDeviceToHost));
  CUDA_OK(cudaFree(device_e)); CUDA_OK(cudaFree(out)); CUDA_OK(cudaFree(omega)); CUDA_OK(cudaFree(times));
  std::ofstream o(prefix+".out",std::ios::binary), w(prefix+".omega",std::ios::binary);
  o.write((char*)result.data(),sizeof(result));
  w.write((const char*)freq.data(),sizeof(freq));
  return !o || !w;
}
