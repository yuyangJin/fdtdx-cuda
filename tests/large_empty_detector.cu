#include "bic_empty.cuh"

// Two uniform adjacent planes per polarization, repeated at every time step.
int main(int argc, char** argv) {
  if (argc != 5) return 2;
  const int n = std::atoi(argv[1]), steps = std::atoi(argv[2]);
  if ((n != 160 && n != 320) || steps < 1) return 2;
  float planes[4], result[4];
  if (std::fread(planes,sizeof(float),4,stdin) != 4) return 1;
  float *trace, *phase, *out;
  CUDA_OK(cudaMalloc(&trace,steps*sizeof(float)));
  CUDA_OK(cudaMalloc(&phase,2*steps*sizeof(float)));
  CUDA_OK(cudaMalloc(&out,sizeof(result)));
  detector_clock<<<(steps+255)/256,256>>>(phase,steps,std::stof(argv[3]),std::stof(argv[4]));
  CUDA_OK(cudaGetLastError());
  for (int pol=0; pol<2; ++pol) {
    float a=planes[2*pol], b=planes[2*pol+1];
    std::vector<float> samples(steps,(a+a+b+b)*.25f);
    CUDA_OK(cudaMemcpy(trace,samples.data(),steps*sizeof(float),cudaMemcpyHostToDevice));
    if (n == 320) bic::empty_pillar_phasor<true,true><<<1,2>>>(trace,phase,out,steps,pol);
    else bic::empty_pillar_phasor<false,true><<<1,2>>>(trace,phase,out,steps,pol);
    CUDA_OK(cudaGetLastError());
  }
  CUDA_OK(cudaMemcpy(result,out,sizeof(result),cudaMemcpyDeviceToHost));
  CUDA_OK(cudaFree(out));
  CUDA_OK(cudaFree(phase));
  CUDA_OK(cudaFree(trace));
  return std::fwrite(result,sizeof(float),4,stdout) == 4 ? 0 : 1;
}
